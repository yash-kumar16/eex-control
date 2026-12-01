from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from control import endpoint,optimise,front_fill
from control_sim import controlled_sim
R=Path(__file__).parent/'results'

def main():
    n,mu,ps,T,B,umax=3,.001,.5,40.,4.,.2
    # continuous-time optimum (theorem): umax on [0, B/umax], represented exactly on a 2-piece mesh
    sw=B/umax; assert abs(sw-T/2)<1e-12
    Jstar=endpoint([umax,0.],n,mu,ps,T,rtol=2e-12,atol=1e-14)
    rows=[]; mesh=[]; schedules={}
    # 4, 8, 16, 32: switch time is a mesh node. 7, 13: switch falls inside a segment, so the
    # discrete optimum has one fractional segment and is not representable by bang-bang.
    for m in [4,7,8,13,16,32]:
        u,objs,base=optimise(m,n,mu,ps,T,B,umax)
        p=endpoint(u,n,mu,ps,T,rtol=2e-12,atol=1e-14)
        ff=front_fill(m,T,B,umax); pff=endpoint(ff,n,mu,ps,T,rtol=2e-12,atol=1e-14)
        mesh.append(dict(segments=m,switch_on_node=bool(abs(sw/(T/m)-round(sw/(T/m)))<1e-12),p=p,
            p_front_fill=pff,max_abs_u_minus_front_fill=float(np.max(np.abs(u-ff))),
            p_minus_continuous_optimum=p-Jstar,multistart_spread=max(objs)-min(objs),budget=float(T/m*u.sum())))
        print(mesh[-1],flush=True)
        if m==16: schedules={**base}; u16=u
    if np.max(np.abs(u16-schedules['early']))>1e-9:
        schedules['optimised']=u16   # only simulate separately if it differs from the analytic schedule
    for j,(name,u) in enumerate(schedules.items()):
        p=endpoint(u,n,mu,ps,T,rtol=2e-12,atol=1e-14); N=100000
        st=controlled_sim(n,mu,ps,T,u,N,8900+j); obs=(st==2).mean(); se=np.sqrt(p*(1-p)/N)
        row=dict(policy=name if name!='early' else 'early (= optimised)',p=p,mc=float(obs),trials=N,censored=int((st==3).sum()),z=float((obs-p)/se),effort=float(T/len(u)*u.sum()))
        rows.append(row);print(row,flush=True)
    res=dict(parameters=dict(n=n,mu=mu,ps=ps,T=T,budget=B,umax=umax),continuous_optimum=Jstar,
             optimised_equals_early=bool('optimised' not in schedules),mesh=mesh,comparisons=rows,
             schedules={k:v.tolist() for k,v in schedules.items()})
    (R/'control_summary.json').write_text(json.dumps(res,indent=2))
    with (R/'control_comparisons.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(figsize=(7,4))
    styles={'constant':dict(lw=1.5),'early':dict(lw=3,label='early = optimised'),'late':dict(lw=1.5),'optimised':dict(lw=1.5,ls='--')}
    for name,u in schedules.items():
        if name!='none':ax.stairs(u,np.linspace(0,T,len(u)+1),**{'label':name,**styles.get(name,{})})
    ax.set(xlabel='Dimensionless calendar time',ylabel='Additional removal rate',title='Equal-budget open-loop controls');ax.legend();fig.tight_layout();fig.savefig(R/'control_schedules.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4)); x=np.arange(len(rows));p=np.array([r['p'] for r in rows]);mc=np.array([r['mc'] for r in rows]);se=np.sqrt(p*(1-p)/100000)
    labels=[r['policy'].replace(' (= optimised)','\n(= optimised)') for r in rows]
    axs[0].bar(x,p,alpha=.6,label='Backward ODE');axs[0].plot(x,mc,'ko',label='Simulation');axs[0].set_xticks(x,labels);axs[0].set(ylabel='Probability of a marked event by T',title='Finite-horizon controlled branching process');axs[0].legend()
    axs[1].axhline(0,color='grey',lw=1);axs[1].errorbar(x,mc-p,yerr=1.96*se,fmt='ko',capsize=4);axs[1].set_xticks(x,labels);axs[1].set(ylabel='Simulation minus ODE',title='Residuals with 95% binomial intervals')
    fig.tight_layout();fig.savefig(R/'control_comparison.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
