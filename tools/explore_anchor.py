import sys, itertools, numpy as np, math
sys.path[:0]=['tools','.']
from generate import VARIANTS, generate
from harness import evaluate, load
from bfb_checker import ladder_ps03
from policy.core import features, band_of, annuity_factor
W={v:generate(v,2500,seed=4242+i)[0] for i,v in enumerate(VARIANTS)}
W['sample']=load('tools/fixtures/sample.jsonl'); W['our_suite']=load('testcases/borrowers.jsonl')
F={w:[features(c) for c in cs] for w,cs in W.items()}
def last_closed(c):
    cl=[l for l in c['history'] if l['status']=='closed']; return max(cl,key=lambda l:l['disbursed_on'])
def make(k, late, late_decline, income, foir=0.5):
    def fn(c, f):
        if f['written_off'] or f['active']: return 0
        if f['recent_late']>late_decline: return 0
        base=last_closed(c)['amount']*k*late[band_of(f['recent_late'])]
        if income and f['income']>0:
            base=min(base,foir*f['income']*annuity_factor(0.03,f['req_tenure']))
        o=int(math.floor(min(f['request'],base)/500)*500)
        return o if o>=1000 else 0
    return fn
res=[]
lates={'mild':[1,.9,.75,.6,.45],'mid':[1,.8,.6,.45,.3],'steep':[1,.7,.45,.3,.15]}
for k,ln,ld,inc in itertools.product([1.2,1.4,1.6,1.8,2.0],lates,[15,30,999],[0,1]):
    fn=make(k,lates[ln],ld,inc)
    r={}
    for w,cs in W.items():
        fs=F[w]; idx={c['case_id']:i for i,c in enumerate(cs)}
        r[w]=evaluate(cs,lambda c:fn(c,fs[idx[c['case_id']]]))
    oth=[r[v]['score'] for v in VARIANTS if v!='organiser_like']
    wt=(36*r['organiser_like']['score']+24*np.mean(oth))/60
    res.append((wt,r['organiser_like']['score'],np.mean(oth),min(oth),r['sample']['score'],r['our_suite']['score'],max(r[v]['loss_rate'] for v in VARIANTS),k,ln,ld,inc))
res.sort(key=lambda x:-x[0])
print('weighted org others worst sample suite maxloss | k late decline>days income')
for x in res[:12]: print('%.1f %.1f %.1f %.1f %.1f %.1f %.3f | %s %s %s %s'%x)
print('best with maxloss<=0.04:')
for x in [x for x in res if x[6]<=0.04][:5]: print('%.1f %.1f %.1f %.1f %.1f %.1f %.3f | %s %s %s %s'%x)
