import json, csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import survival,bessel_survival,eventual,escape,exact_one
from simulate import simulate
from scipy.optimize import brentq
from timing import timing_analysis
R=Path(__file__).parent/'results'; R.mkdir(exist_ok=True)

def write_csv(name,rows):
    with (R/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    t=np.r_[0,np.geomspace(1e-3,1e6,400)]; s=survival(5,t)
    err=float(np.max(abs(survival(2,t)[0]-bessel_survival(t))))
    print('Bessel max abs',err,flush=True)
    fig,ax=plt.subplots(figsize=(7,4.3))
    for n in range(1,6):
        z=survival(n,t)[0]; chi=2**(1-n)
        ax.loglog(1+t,z,label=f'n={n}')
        ax.loglog(1+t,(1+t)**(-chi),'--',alpha=.35,color=ax.lines[-1].get_color())
    ax.set(xlabel='1 + dimensionless time',ylabel='Survival probability',title='Critical branching process: baseline reproduction');ax.legend();fig.tight_layout();fig.savefig(R/'baseline.png',dpi=170);plt.close(fig)
    # finite-time observations versus eventual probabilities, with independent simulation
    rows=[]
    for n,mu,T in [(1,0,20),(2,0,10),(1,.01,20),(2,.01,20),(3,.01,20),(4,.01,20),(1,.001,100),(2,.001,100),(3,.001,100),(4,.001,100)]:
        ps=.5; N=15000; status,_,found=simulate(n,mu,ps,T,N,1729+len(rows))
        count=int(np.sum(status==(1 if mu==0 else 2))); cens=int(np.sum(status==3)); p=float(survival(n,[T])[0,0] if mu==0 else escape(n,mu,ps,[T])[0,0]); se=np.sqrt(p*(1-p)/N)
        obs=count/N; z=(obs-p)/se
        rows.append(dict(n=n,mu=mu,ps=ps,T=T,trials=N,successes=count,censored=cens,analytic=p,estimate=obs,se=float(se),z=float(z),last_type_share=float(np.mean(found[status==2]==n)) if mu else ''))
        print(rows[-1],flush=True)
    write_csv('monte_carlo.csv',rows)
    # finite-time CDF vs the proved limit; grid reaches below the initial layer (see timing.py)
    timing=timing_analysis(save=False)
    write_csv('timing.csv',timing)
    example=float(eventual(5,1e-6,.5)[0]); med5=brentq(lambda t:survival(5,[t])[0,0]-.5,1,1e6); t2=brentq(lambda t:bessel_survival(t)-.1,1,1000)
    oneerr=float(np.max(abs(escape(1,.001,.5,t)[0]-exact_one(.001,.5,t))))
    summary=dict(bessel_max_abs_error=err,one_type_cdf_max_abs_error=oneerr,n5_baseline_median=float(med5),n2_survival_10_percent_time=float(t2),illustrative_n5_eventual=example,mc_max_abs_z=max(abs(r['z']) for r in rows),mc_censored=sum(r['censored'] for r in rows),mc_trials=sum(r['trials'] for r in rows),timing=timing)
    (R/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2),flush=True)
    timing_analysis(save=True)  # writes timing.png (and re-writes timing.csv / summary timing)
if __name__=='__main__':main()
