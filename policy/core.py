"""Layered offer policy for PS-03. Each borrower is decided from its own fields only.

Layer 1  hard rules       write-off, or a running loan with any lateness -> decline
Layer 2  capacity anchor  largest repaid loan x growth factor (lateness, loan count, active loan),
                          capped by RBI's 50%-of-income repayment ceiling
Layer 4  safety haircut   estimate x haircut, so the offer sits low in the capacity spread
Layer 5  decision         offer min(request, safe amount); decline if that is too small
Layer 3  risk multiplier  (PD / median PD)^-beta, clipped to [ml_floor, 1]; off by default
"""
import math

DEFAULT = dict(
    g0=2.0,                                    # growth on largest repaid, clean history
    late_mult=[1.0, 0.85, 0.65, 0.50, 0.35],   # by band of recent lateness: 0, 1-7, 8-15, 16-30, 31+
    loans_bonus=0.08,
    active_ontime_mult=0.6,                    # serves 14% of creditworthy on-time active borrowers (0.3 would serve 0.7%)
    use_hard_rules=True,                       # Layer 1 on/off (for the ablation only)
    decline_any_active=False,                  # dropped: on-time running loans are the safest group in Home Credit
                                               # (0.36-0.44% default); they get a smaller offer instead (active_ontime_mult)
    foir=0.5, monthly_rate=0.03,
    income_weight=1.0,                         # 0 switches the income ceiling off
    haircut=0.58,                              # borrowers with 2+ closed loans (their estimate already includes +8% per extra loan)
    haircut_thin=0.60,                         # borrowers with 1 closed loan; effective offer still rises with each repaid loan
    haircut_clean=None,                        # if set: haircut for clean files (no lateness in the last two loans, no running loan)
    min_offer=1000,
    min_instalment=500,                        # shortest sensible instalment; shortens tenure on small offers
    cap_at_request=True,
    ml_beta=0.0,                               # Layer 3 strength; 0 = off (simulation: +0.05 pts, within noise)
    ml_floor=0.7,                              # Layer 3 may only lower an offer, never below 70%
    upsize_max=1.0,                            # multiple of request allowed when cap_at_request is False
)


def band_of(days):
    return 0 if days <= 0 else 1 if days <= 7 else 2 if days <= 15 else 3 if days <= 30 else 4


def annuity_factor(r, n):
    return (1 - (1 + r) ** (-n)) / r if r > 0 else n


def round_down(x, step=500):
    return int(math.floor(max(0.0, x) / step) * step)


def _num(x, default=0.0):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def features(b):
    """Fields used by the policy. Tolerates missing or odd values; raises only if no closed loan exists."""
    hist = [l for l in (b.get('history') or []) if isinstance(l, dict)]
    status = lambda l: str(l.get('status', '')).strip().lower()  # noqa: E731
    closed = [l for l in hist if status(l) == 'closed']
    active = [l for l in hist if status(l) == 'active']
    bad = [l for l in hist if status(l) not in ('closed', 'active')]   # written_off or any unknown status
    if not closed:
        raise ValueError('no closed loan')
    key = lambda l: str(l.get('disbursed_on') or '')  # noqa: E731
    late = lambda l: max(0.0, _num(l.get('max_days_late')))  # noqa: E731
    by_date = sorted(hist, key=key)
    recent = by_date[-2:]
    req = b.get('request') or {}
    prof = b.get('profile') or {}
    return dict(
        n_closed=len(closed),
        largest_repaid=max(_num(l.get('amount')) for l in closed),
        recent_late=max(late(l) for l in recent),
        last_closed_late=late(max(closed, key=key)),
        written_off=bool(bad),
        active=bool(active),
        active_late=any(late(l) > 0 for l in active),
        active_instalment=sum(_num(l.get('amount')) / max(1.0, _num(l.get('tenure_months'), 1)) for l in active),
        income=max(0.0, _num(prof.get('declared_income'))),
        request=max(0.0, _num(req.get('amount'))),
        req_tenure=int(min(60, max(1, round(_num(req.get('tenure_months'), 1))))),
    )


def instalment(amount, months, r):
    """Monthly instalment of an equal-instalment loan at monthly rate r."""
    return amount / annuity_factor(r, months)


def choose_tenure(offer, f, h, P, clean=True):
    """Clean files (no recent lateness, no running loan): the shortest tenure whose instalment stays within
    (a) what the borrower planned to pay for the full request over the tenure they asked for, and (b) the
    same safety margin h of the RBI 50% room that the amount uses. A smaller offer is then repaid faster at
    the same monthly budget: less interest, and an earlier return for the next loan. Files with lateness or
    a running loan keep the tenure they asked for, so their instalments stay as low as they chose.
    Never longer than the tenure asked for. Tenure does not change the amount.
    """
    r, asked = P['monthly_rate'], f['req_tenure']
    if not clean:
        return max(1, min(asked, int(offer // P['min_instalment'])))
    budget = instalment(f['request'], asked, r)
    if P['income_weight'] > 0:
        room = P['foir'] * f['income'] - f['active_instalment']
        if room > 0:
            budget = min(budget, h * room)
    n = asked
    for m in range(1, asked + 1):
        if instalment(offer, m, r) <= budget + 1e-9:
            n = m
            break
    # avoid instalments below Rs 500 on small offers, where the 50% room allows it
    floor_n = max(1, int(offer // P['min_instalment']))
    if n > floor_n and (P['income_weight'] <= 0 or instalment(offer, floor_n, r) <= h * max(0.0, P['foir'] * f['income'] - f['active_instalment']) + 1e-9):
        n = floor_n
    return max(1, n)


def decide(b, P=DEFAULT, ml_mult=None):
    """Return (offer_amount, tenure_months, reason_code, details)."""
    try:
        f = features(b)
    except Exception:  # malformed case: decline safely rather than fail the whole file
        req = b.get('request') if isinstance(b.get('request'), dict) else {}
        ten = int(min(60, max(1, round(_num(req.get('tenure_months'), 1)))))
        return 0, ten, 'DECLINE_REVIEW', dict(request=max(0.0, _num(req.get('amount'))), recent_late=0)
    req, ten = f['request'], f['req_tenure']

    # Layer 1
    if f['request'] <= 0:
        return 0, ten, 'DECLINE_REVIEW', f
    if P['use_hard_rules']:
        if f['written_off']:
            return 0, ten, 'DECLINE_WRITTEN_OFF', f
        if f['active'] and f['active_late']:
            return 0, ten, 'DECLINE_ACTIVE_LATE', f
        if f['active'] and P['decline_any_active']:
            return 0, ten, 'DECLINE_ACTIVE', f

    # Layer 2
    band = band_of(f['recent_late'])
    g = P['g0'] * P['late_mult'][band] * (1 + P['loans_bonus'] * (f['n_closed'] - 1))
    if f['active']:
        g *= P['active_ontime_mult']
    est = f['largest_repaid'] * g
    binding = 'HISTORY'
    if P['income_weight'] > 0:                 # declared income 0 leaves no room under the 50% rule
        monthly = P['foir'] * f['income'] - f['active_instalment']
        afford = max(0.0, monthly) * annuity_factor(P['monthly_rate'], ten)
        if afford < est:
            est, binding = afford, 'INCOME'

    # Layer 3 (optional bounded multiplier)
    if ml_mult is not None:
        est *= ml_mult

    # Layer 4
    h = P['haircut'] if (f['n_closed'] >= 2 or P['haircut_thin'] is None) else P['haircut_thin']
    if P.get('haircut_clean') is not None and band == 0 and not f['active']:
        h = P['haircut_clean']
    safe = est * h

    # Layer 5
    limit = req if P['cap_at_request'] else req * P['upsize_max']
    if safe >= req and P['cap_at_request']:
        offer = int(req) if float(req).is_integer() else round(req, 2)   # full request, never rounded below it
    else:
        offer = round_down(min(limit, safe))
    if offer < min(P['min_offer'], req):
        code = 'DECLINE_ACTIVE' if f['active'] else 'DECLINE_INCOME' if binding == 'INCOME' else 'DECLINE_LIMIT'
        return 0, ten, code, f
    ten = choose_tenure(offer, f, h, P, clean=(band == 0 and not f['active']))
    if offer >= req:
        return offer, ten, 'FULL', f
    if f['active']:
        code = 'PARTIAL_ACTIVE'
    elif binding == 'INCOME':
        code = 'PARTIAL_INCOME'
    elif band >= 2:
        code = 'PARTIAL_LATE'
    else:
        code = 'PARTIAL_HISTORY'
    return offer, ten, code, f
