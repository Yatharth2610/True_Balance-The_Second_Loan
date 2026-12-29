#!/usr/bin/env python3
"""Benchmark: ladder vs static risk tiers vs contextual bandit vs the layered policy (offline tool).

Also runs the layer-by-layer ablation and the borrower-impact comparison with the ladder.

    python tools/benchmark.py      # writes report/benchmark/*.json, *.md, learning_curve.png

Bandit design
  context  band of recent lateness (5) x closed-loan count (1, 2, 3+) x flag (none, active, write-off) = 45
  actions  offer = min(request, m x largest repaid), m in {0 (decline), 0.5, 0.8, 1.1, 1.4, 1.8, 2.2}
  reward   payoff / largest repaid, observed only for the action taken (censored, like real lending:
           no outcome for a declined or rejected offer beyond the zero it earned)
  training 60,000 borrowers streamed from randomised worlds (domain randomisation): each borrower's
           world is drawn from all generator variants, with the organiser-like world at 36/60 weight
           to mirror the scoring. Thompson sampling and a greedy learner are both trained.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
from bfb_checker import ladder_ps03, outcome_ps03  # noqa: E402
from generate import VARIANTS, generate  # noqa: E402
from harness import evaluate, load  # noqa: E402
from policy.core import DEFAULT, band_of, decide, features, round_down  # noqa: E402

OUT = os.path.join(ROOT, 'report', 'benchmark')
os.makedirs(OUT, exist_ok=True)
MULTS = [0.0, 0.5, 0.8, 1.1, 1.4, 1.8, 2.2]


# ---------------------------------------------------------------- static risk tiers
# Static risk-based pricing and sizing: tiers fixed in advance. Monthly rates are illustrative and follow the
# usual build-up (cost of funds ~1% + operating cost ~0.5% + a risk premium that rises by tier). The kit's
# checker pays a flat 5% margin, so price never enters the score; pricing_table() reports what each tier
# would need to charge to cover its losses.
TIERS = {'A': dict(mult=1.5, rate=0.020, label='2+ repaid loans, never late'),
         'B': dict(mult=1.2, rate=0.025, label='one repaid loan, or up to 7 days late'),
         'C': dict(mult=0.8, rate=0.035, label='8-30 days late'),
         'D': dict(mult=0.0, rate=None, label='write-off, running loan or 31+ days late: decline')}
COST_OF_FUNDS, OPEX = 0.010, 0.005          # per month


def tier_of(c):
    f = features(c)
    if f['written_off'] or f['active'] or f['recent_late'] > 30:
        return 'D', f
    if f['recent_late'] == 0 and f['n_closed'] >= 2:
        return 'A', f
    return ('B' if f['recent_late'] <= 7 else 'C'), f


def static_tiers(c):
    t, f = tier_of(c)
    m = TIERS[t]['mult']
    return round_down(min(f['request'], m * f['largest_repaid'])) if m > 0 else 0


def pricing_table(cases):
    """Per tier: share, fixed rate, loss as % of accepted principal (kit convention: a default loses 50%
    of the offer), and the monthly rate that would break even. For an equal-instalment loan the average
    balance is about (n+1)/(2n) of principal, so interest per rupee lent is about r(n+1)/2 and the
    break-even rate is r* = cost of funds + opex + 2 x loss / (n+1)."""
    rows = {}
    for t in TIERS:
        cs = [c for c in cases if tier_of(c)[0] == t]
        lent = loss = ten = 0.0
        for c in cs:
            o, tr = static_tiers(c), c['truth']
            if o > 0 and o >= tr['accepts_from']:
                lent += o
                ten += o * c['request']['tenure_months']
                loss += 0.5 * o if o > tr['repays_up_to'] else 0.0
        lr = loss / lent if lent else 0.0
        n = ten / lent if lent else 0.0
        be = COST_OF_FUNDS + OPEX + 2 * lr / (n + 1) if lent else None
        rows[t] = dict(label=TIERS[t]['label'], share=round(len(cs) / len(cases), 3), rate=TIERS[t]['rate'],
                       loss_rate=round(lr, 4), avg_tenure=round(n, 1), break_even_rate=round(be, 4) if be else None)
    return rows


# ---------------------------------------------------------------- static risk-based policy driven by the risk model
PD_CACHE = {}


def fill_pd(cases):
    """Calibrated Home Credit PD per case (each depends only on its own fields; batched for speed)."""
    from policy.risk import RiskModel
    todo = [c for c in cases if c['case_id'] not in PD_CACHE]
    if todo:
        rm = RiskModel(os.path.join(ROOT, 'models'))
        for c, p in zip(todo, rm.predict(todo)):
            PD_CACHE[c['case_id']] = float(p)


def static_pd_tiers(c):
    """Size by the risk model's relative PD (PD / median PD): tiers fixed in advance, no learning."""
    f = features(c)
    if f['written_off'] or (f['active'] and f['active_late']):
        return 0
    rel = PD_CACHE[c['case_id']] / 0.00862
    m = 1.5 if rel < 0.6 else 1.2 if rel < 1.2 else 0.8 if rel < 2.5 else 0.0
    return round_down(min(f['request'], m * f['largest_repaid'])) if m > 0 else 0


# ---------------------------------------------------------------- contextual bandit
def context(f):
    flag = 2 if f['written_off'] else 1 if f['active'] else 0
    return band_of(f['recent_late']) * 9 + min(f['n_closed'], 3) * 3 - 3 + flag


class Bandit:
    def __init__(self, kind, seed=0, prior_sd=0.3):
        self.kind, self.rng = kind, np.random.default_rng(seed)
        self.n = np.zeros((45, len(MULTS)))
        self.s = np.zeros((45, len(MULTS)))
        self.prior_sd = prior_sd
        if kind == 'greedy':                        # optimistic start so greedy tries each action once
            self.s += 0.05

    def mean(self):
        return self.s / np.maximum(self.n, 1)

    def act(self, ctx, explore=True):
        if not explore:
            m = self.mean()[ctx]
            m[self.n[ctx] == 0] = -1.0 if self.kind == 'ts' else m[self.n[ctx] == 0]
            return int(np.argmax(m))
        if self.kind == 'ts':
            mu = self.s[ctx] / (self.n[ctx] + 1)    # prior mean 0 with one pseudo-observation
            sd = self.prior_sd / np.sqrt(self.n[ctx] + 1)
            return int(np.argmax(self.rng.normal(mu, sd)))
        return int(np.argmax(self.s[ctx] / np.maximum(self.n[ctx], 1)))

    def update(self, ctx, a, r):
        self.n[ctx, a] += 1
        self.s[ctx, a] += r

    def policy(self):
        def fn(c):
            f = features(c)
            a = self.act(context(f), explore=False)
            return round_down(min(f['request'], MULTS[a] * f['largest_repaid'])) if MULTS[a] > 0 else 0
        return fn


def offer_for(c, f, a):
    return round_down(min(f['request'], MULTS[a] * f['largest_repaid'])) if MULTS[a] > 0 else 0


def train_bandits(T=60000, seed=1):
    rng = np.random.default_rng(seed)
    names = list(VARIANTS)
    p = np.array([24 / 60 / (len(names) - 1)] * len(names))
    p[names.index('organiser_like')] = 36 / 60
    pools = {v: generate(v, int(T * p[i]) + 50, seed=seed * 100 + i)[0] for i, v in enumerate(names)}
    stream, ptr = [], {v: 0 for v in names}
    for _ in range(T):
        v = names[rng.choice(len(names), p=p)]
        stream.append(pools[v][ptr[v] % len(pools[v])])
        ptr[v] += 1
    bandits = {'thompson': Bandit('ts', seed), 'greedy': Bandit('greedy', seed)}
    curve = {k: [] for k in list(bandits) + ['layered', 'ladder']}
    acc = {k: 0.0 for k in curve}
    for t, c in enumerate(stream, 1):
        f = features(c)
        ctx, tr, lr = context(f), c['truth'], max(f['largest_repaid'], 1)
        for k, b in bandits.items():
            a = b.act(ctx)
            r = outcome_ps03(offer_for(c, f, a), tr) / lr
            b.update(ctx, a, r)
            acc[k] += r
        acc['layered'] += outcome_ps03(decide(c, DEFAULT)[0], tr) / lr
        acc['ladder'] += outcome_ps03(ladder_ps03(c), tr) / lr
        if t % 2000 == 0:
            for k in curve:
                curve[k].append(acc[k] / 2000)
                acc[k] = 0.0
    return bandits, curve


# ---------------------------------------------------------------- borrower impact
def impact(cases, fn):
    lad = {c['case_id']: ladder_ps03(c) for c in cases}
    out = dict(good=0, served=0, served_ladder=0, credit_good=0, credit_good_ladder=0,
               overextended=0, overextended_ladder=0, approved=0, newly_served=0, lost_vs_ladder=0,
               churn_declined=0, churn_walked=0)
    for c in cases:
        t, o, l = c['truth'], fn(c), lad[c['case_id']]
        good = t['repays_up_to'] >= t['accepts_from']
        ok = t['accepts_from'] <= o <= t['repays_up_to']
        okl = t['accepts_from'] <= l <= t['repays_up_to']
        out['approved'] += o > 0
        out['overextended'] += o >= t['accepts_from'] and o > t['repays_up_to'] and o > 0
        out['overextended_ladder'] += l >= t['accepts_from'] and l > t['repays_up_to'] and l > 0
        if good:
            out['good'] += 1
            out['served'] += ok
            out['served_ladder'] += okl
            out['credit_good'] += o if ok else 0
            out['credit_good_ladder'] += l if okl else 0
            out['newly_served'] += ok and not okl
            out['lost_vs_ladder'] += okl and not ok
            # churn in this simulator: a creditworthy borrower leaves without a loan
            out['churn_declined'] += o <= 0
            out['churn_walked'] += 0 < o < t['accepts_from']
    return out


def main():
    print('training bandits on 60,000 randomised borrowers ...')
    bandits, curve = train_bandits()
    policies = {
        'ladder': ladder_ps03,
        'static_tiers': static_tiers,
        'static_pd_tiers (risk model)': static_pd_tiers,
        'bandit_thompson': bandits['thompson'].policy(),
        'bandit_greedy': bandits['greedy'].policy(),
        'layered (submitted)': lambda c: decide(c, DEFAULT)[0],
        'decline_all': lambda c: 0,
    }
    ablations = {
        'layered (submitted)': DEFAULT,
        '- no hard rules': dict(DEFAULT, use_hard_rules=False),
        '+ decline every running loan (old rule)': dict(DEFAULT, decline_any_active=True),
        '- no lateness shrink': dict(DEFAULT, late_mult=[1.0] * 5),
        '- no income ceiling': dict(DEFAULT, income_weight=0),
        '- no safety haircut': dict(DEFAULT, haircut=1.0, haircut_thin=1.0),
        '- single haircut 0.58': dict(DEFAULT, haircut_thin=0.58),
        '+ upsizing to 1.5x request': dict(DEFAULT, cap_at_request=False, upsize_max=1.5),
    }

    def abl_fn(P):
        return lambda c: decide(c, P)[0]

    worlds = {v: generate(v, 5000, seed=60606 + i)[0] for i, v in enumerate(VARIANTS)}
    worlds['organisers_sample'] = load(os.path.join(ROOT, 'tools', 'fixtures', 'sample.jsonl'))
    worlds['our_adversarial_suite'] = load(os.path.join(ROOT, 'testcases', 'borrowers.jsonl'))
    gen = [v for v in VARIANTS if v != 'organiser_like']
    for cs in worlds.values():
        fill_pd(cs)

    def summarise(fn):
        r = {w: evaluate(cs, fn) for w, cs in worlds.items()}
        wt = (36 * r['organiser_like']['score'] + 24 * np.mean([r[v]['score'] for v in gen])) / 60
        return r, wt

    results, table = {}, []
    for name, fn in policies.items():
        r, wt = summarise(fn)
        imp = impact(worlds['base'], fn)
        imp_o = impact(worlds['organiser_like'], fn)
        results[name] = dict(weighted=round(wt, 1), worlds={w: {k: r[w][k] for k in ('score', 'loss_rate', 'good_served', 'profit_team')} for w in r},
                             impact_base=imp, impact_organiser_like=imp_o)
        table.append((name, wt, r['organiser_like']['score'], np.mean([r[v]['score'] for v in gen]),
                      min(r[v]['score'] for v in gen), r['base']['loss_rate'], r['base']['good_served'],
                      r['organisers_sample']['score']))
    abl = []
    for name, P in ablations.items():
        r, wt = summarise(abl_fn(P))
        abl.append((name, wt, r['organiser_like']['score'], np.mean([r[v]['score'] for v in gen]),
                    r['base']['loss_rate'], r['base']['good_served']))
    results['ablation'] = [dict(variant=a[0], weighted=round(a[1], 1), organiser_like=round(a[2], 1),
                                other_worlds=round(a[3], 1), base_loss_rate=round(a[4], 4), base_good_served=a[5]) for a in abl]
    results['learning_curve_avg_reward_per_2000'] = {k: [round(x, 4) for x in v] for k, v in curve.items()}
    results['bandit_learned_actions'] = {
        k: {int(ctx): MULTS[int(np.argmax(np.where(b.n[ctx] > 0, b.mean()[ctx], -1)))] for ctx in range(45) if b.n[ctx].sum() > 50}
        for k, b in bandits.items()}
    with open(os.path.join(OUT, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=1, default=float)

    # markdown tables
    md = ['# Benchmark results', '',
          'Scores are the kit formula (0 = ladder, 100 = perfect knowledge). Weighted = 36/60 organiser-like world + 24/60 mean of the other 8 worlds, mirroring the screening points. 5,000 held-out borrowers per world.', '',
          '| Policy | Weighted | Organiser-like | Other worlds (mean) | Worst world | Base-world loss % of lent | Good borrowers served (base) | Organisers\' sample |',
          '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for t in table:
        md.append('| %s | %.1f | %.1f | %.1f | %.1f | %.1f%% | %.0f%% | %.1f |' % (t[0], t[1], t[2], t[3], t[4], 100 * t[5], 100 * t[6], t[7]))
    md += ['', '## Ablation (remove one layer at a time)', '',
           '| Variant | Weighted | Organiser-like | Other worlds | Base-world loss % | Good served (base) |', '| --- | --- | --- | --- | --- | --- |']
    for a in abl:
        md.append('| %s | %.1f | %.1f | %.1f | %.1f%% | %.0f%% |' % (a[0], a[1], a[2], a[3], 100 * a[4], 100 * a[5]))
    md += ['', '## Borrower impact vs the ladder (base world, 5,000 borrowers)', '',
           '| Policy | Approved | Over-extended (offer above capacity, accepted) | Creditworthy borrowers served | Credit to creditworthy borrowers (Rs lakh) | Newly served vs ladder | Lost vs ladder |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for name in policies:
        i = results[name]['impact_base']
        md.append('| %s | %d | %d (ladder %d) | %d of %d | %.1f (ladder %.1f) | %d | %d |' % (
            name, i['approved'], i['overextended'], i['overextended_ladder'], i['served'], i['good'],
            i['credit_good'] / 1e5, i['credit_good_ladder'] / 1e5, i['newly_served'], i['lost_vs_ladder']))
    pt = pricing_table(worlds['base'])
    results['static_pricing_base'] = pt
    md += ['', '## Static risk-based pricing (base world, held-out borrowers)', '',
           'Fixed monthly rates per tier, set in advance. Break-even rate = cost of funds 1% + operating cost 0.5% + 2 x loss / (tenure + 1).',
           'The kit\'s checker pays a flat 5% margin, so price does not enter the score.', '',
           '| Tier | Who | Share | Rate charged (per month) | Loss, % of principal | Break-even rate (per month) |',
           '| --- | --- | --- | --- | --- | --- |']
    for t, r in pt.items():
        md.append('| %s | %s | %.0f%% | %s | %s | %s |' % (t, r['label'], 100 * r['share'],
                  '%.1f%%' % (100 * r['rate']) if r['rate'] else 'declined', '%.1f%%' % (100 * r['loss_rate']) if r['rate'] else '-',
                  '%.1f%%' % (100 * r['break_even_rate']) if r['break_even_rate'] else '-'))
    md += ['', '## Churn: creditworthy borrowers who leave without a loan (base world)', '',
           '| Policy | Declined | Offered less than they accept (walk away) | Churn, share of creditworthy |', '| --- | --- | --- | --- |']
    for name in policies:
        i = results[name]['impact_base']
        md.append('| %s | %d | %d | %.0f%% |' % (name, i['churn_declined'], i['churn_walked'],
                                               100 * (i['churn_declined'] + i['churn_walked']) / max(i['good'], 1)))
    md += ['', '## Loss as % of money lent (accepted offers), every world, held-out borrowers', '',
           'The brief\'s constraint is expected loss under 4% of principal lent.', '',
           '| Policy | ' + ' | '.join(VARIANTS) + ' |', '| --- |' + ' --- |' * len(VARIANTS)]
    for name in policies:
        md.append('| %s | ' % name + ' | '.join('%.1f%%' % (100 * results[name]['worlds'][v]['loss_rate']) for v in VARIANTS) + ' |')
    with open(os.path.join(OUT, 'results.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))

    # learning curve
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    x = np.arange(1, len(curve['ladder']) + 1) * 2
    style = {'layered': ('Layered policy (submitted)', '#D9542B', '-'), 'thompson': ('Bandit, Thompson sampling', '#2E2E33', '-'),
             'greedy': ('Bandit, greedy', '#F4B49B', '--')}
    for k, (lab, col, ls) in style.items():
        ax.plot(x, np.array(curve[k]) * 100, label=lab, color=col, ls=ls, lw=1.8)
    ax.axhline(0, color='#9a9a9a', lw=0.8)
    ax.text(59.5, -0.8, 'grey line: decline everyone = 0', ha='right', fontsize=8, color='#6a6a6a')
    ax.text(0.01, 0.03, 'Ladder averages %.1f (off scale)' % (100 * np.mean(curve['ladder'])),
            transform=ax.transAxes, fontsize=8, color='#55555C')
    ax.set_xlabel('Borrowers seen while learning (thousands)')
    ax.set_ylabel('Average payoff per borrower\n(% of largest repaid loan)')
    ax.set_title('Learning from censored outcomes across randomised worlds', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'learning_curve.png'))


if __name__ == '__main__':
    main()
