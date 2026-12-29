"""Three-sentence reasons in English and Hindi, chosen by the layer that made the decision.

Sentence 1 says what we decided, with the monthly instalment, sentence 2 the main reason in plain words,
sentence 3 one step the borrower controls. No threats, no promises ("can help", never "will").
"""


def inr(x):
    """Indian digit grouping: 1,20,000."""
    s = str(int(x))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ','.join(parts) + ',' + tail


EN = {
    'FULL': ('You can borrow the full Rs {x} you asked for, over {n} {mon} ({per}). '
             'Your repayment record so far supports this amount. '
             'Repaying this loan on time can help you qualify for a higher amount next time.'),
    'PARTIAL_HISTORY': ('We can offer Rs {x} over {n} {mon} ({per}), less than the Rs {r} you asked for. '
                        'Your limit grows step by step with each loan you repay. '
                        'Repaying this loan on time can help you qualify for more next time.'),
    'PARTIAL_LATE': ('We can offer Rs {x} over {n} {mon} ({per}), less than the Rs {r} you asked for. '
                     'A recent repayment of yours came in {d} days late. '
                     'Paying every instalment by its due date can help you qualify for more next time.'),
    'PARTIAL_INCOME': ('We can offer Rs {x} over {n} {mon} ({per}), less than the Rs {r} you asked for. '
                       'The monthly instalment on the full amount would be high for the income you shared. '
                       'Repaying this loan on time and keeping your income details up to date can help you qualify for more next time.'),
    'PARTIAL_ACTIVE': ('We can offer Rs {x} over {n} {mon} ({per}), less than the Rs {r} you asked for. '
                       'This is because you already have a loan running with us. '
                       'Finishing your current loan on time can help you qualify for more next time.'),
    'DECLINE_ACTIVE_LATE': ('We cannot offer a new loan right now. '
                            'A payment on your current loan came in late. '
                            'Clearing your current loan on time and then applying again can help you qualify for a new loan.'),
    'DECLINE_ACTIVE': ('We cannot offer a new loan while your current loan is still running. '
                       'The amount we could add on top of your current loan is too small to be useful. '
                       'Finishing your current loan on time and then applying again can help you qualify for a new loan.'),
    'DECLINE_INCOME': ('We cannot offer a new loan right now. '
                       'The monthly instalment would be too high for the income you shared. '
                       'Keeping your income details up to date and repaying any loans on time can help you qualify next time.'),
    'DECLINE_WRITTEN_OFF': ('We cannot offer a new loan right now. '
                            'An earlier loan was not fully repaid. '
                            'Paying any amount still due and then repaying on time can help you qualify again.'),
    'DECLINE_REVIEW': ('We cannot make an offer automatically right now. '
                       'Some details in your application need a manual check. '
                       'Completing your loan history and request details and applying again can help you qualify for an offer.'),
    'DECLINE_LIMIT': ('We cannot offer a new loan right now. '
                      'Based on your repayment record so far, the amount we could offer is too small to be useful. '
                      'Paying all your instalments on time and applying again later can help you qualify for a loan.'),
}

HI = {
    'FULL': ('आप माँगी गई पूरी राशि ₹{x}, {n} महीने के लिए ले सकते हैं ({per_hi})। '
             'आपके अब तक के भुगतान रिकॉर्ड के आधार पर यह राशि दी जा सकती है। '
             'इस लोन को भी समय पर चुकाने से अगली बार ज़्यादा राशि मिलने में मदद मिल सकती है।'),
    'PARTIAL_HISTORY': ('हम आपको {n} महीने के लिए ₹{x} दे सकते हैं ({per_hi}), जो आपके माँगे ₹{r} से कम है। '
                        'हर चुकाए गए लोन के साथ आपकी सीमा धीरे-धीरे बढ़ती है। '
                        'इस लोन को समय पर चुकाने से अगली बार ज़्यादा राशि मिलने में मदद मिल सकती है।'),
    'PARTIAL_LATE': ('हम आपको {n} महीने के लिए ₹{x} दे सकते हैं ({per_hi}), जो आपके माँगे ₹{r} से कम है। '
                     'आपकी हाल की एक किस्त {d} दिन देर से भरी गई थी। '
                     'हर किस्त तय तारीख तक भरने से अगली बार ज़्यादा राशि मिलने में मदद मिल सकती है।'),
    'PARTIAL_INCOME': ('हम आपको {n} महीने के लिए ₹{x} दे सकते हैं ({per_hi}), जो आपके माँगे ₹{r} से कम है। '
                       'पूरी राशि की महीने की किस्त आपकी बताई गई आमदनी के हिसाब से ज़्यादा होती। '
                       'इस लोन को समय पर चुकाने और अपनी आमदनी की जानकारी सही रखने से अगली बार ज़्यादा राशि मिलने में मदद मिल सकती है।'),
    'PARTIAL_ACTIVE': ('हम आपको {n} महीने के लिए ₹{x} दे सकते हैं ({per_hi}), जो आपके माँगे ₹{r} से कम है। '
                       'ऐसा इसलिए क्योंकि आपका एक लोन अभी चल रहा है। '
                       'चल रहे लोन को समय पर पूरा करने से अगली बार ज़्यादा राशि मिलने में मदद मिल सकती है।'),
    'DECLINE_ACTIVE_LATE': ('अभी हम आपको नया लोन नहीं दे सकते। '
                            'आपके चल रहे लोन की एक किस्त देर से भरी गई है। '
                            'चल रहा लोन समय पर पूरा करके दोबारा आवेदन करने से नया लोन मिलने में मदद मिल सकती है।'),
    'DECLINE_ACTIVE': ('आपका मौजूदा लोन चलते रहने तक हम नया लोन नहीं दे सकते। '
                       'चल रहे लोन के साथ हम जितनी अतिरिक्त राशि दे सकते हैं, वह बहुत कम है। '
                       'मौजूदा लोन समय पर पूरा करके दोबारा आवेदन करने से नया लोन मिलने में मदद मिल सकती है।'),
    'DECLINE_INCOME': ('अभी हम आपको नया लोन नहीं दे सकते। '
                       'इसकी महीने की किस्त आपकी बताई गई आमदनी के हिसाब से बहुत ज़्यादा होती। '
                       'अपनी आमदनी की जानकारी सही रखने और लोन समय पर चुकाने से अगली बार लोन मिलने में मदद मिल सकती है।'),
    'DECLINE_WRITTEN_OFF': ('अभी हम आपको नया लोन नहीं दे सकते। '
                            'आपका एक पुराना लोन पूरा नहीं चुकाया गया था। '
                            'बाकी रकम चुकाने और फिर समय पर भुगतान करने से आगे लोन मिलने में मदद मिल सकती है।'),
    'DECLINE_REVIEW': ('अभी हम अपने आप ऑफ़र नहीं दे सकते। '
                       'आपके आवेदन की कुछ जानकारी की जाँच हाथ से करनी होगी। '
                       'अपने लोन और आवेदन की जानकारी पूरी करके दोबारा आवेदन करने से ऑफ़र मिलने में मदद मिल सकती है।'),
    'DECLINE_LIMIT': ('अभी हम आपको नया लोन नहीं दे सकते। '
                      'आपके अब तक के भुगतान रिकॉर्ड के हिसाब से हम जो राशि दे सकते हैं, वह बहुत कम है। '
                      'अपनी सभी किस्तें समय पर भरकर कुछ समय बाद दोबारा आवेदन करने से लोन मिलने में मदद मिल सकती है।'),
}


def reasons(code, offer, tenure, f):
    from policy.core import DEFAULT, instalment     # monthly instalment at the assumed 3% monthly rate
    e = int(round(instalment(offer, max(1, int(tenure)), DEFAULT['monthly_rate']), -1)) if offer > 0 else 0
    v = dict(x=inr(offer) if float(offer).is_integer() else '%.2f' % offer, n=tenure, r=inr(f.get('request', 0)),
             d=int(f.get('recent_late', 0)), e=inr(e), mon='month' if int(tenure) == 1 else 'months',
             per=('one payment of about Rs %s' if int(tenure) == 1 else 'about Rs %s a month') % inr(e),
             per_hi=('एक बार में लगभग ₹%s' if int(tenure) == 1 else 'हर महीने लगभग ₹%s') % inr(e))
    return EN[code].format(**v), HI[code].format(**v)
