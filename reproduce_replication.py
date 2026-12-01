"""Independent larger sample for the original outlying MC case; retain both."""
import json
from pathlib import Path
import numpy as np
from simulate import simulate
from model import escape
n,mu,ps,T,N=3,.001,.5,100,100000
status,*_=simulate(n,mu,ps,T,N,987654)
p=escape(n,mu,ps,[T])[0,0]; obs=np.mean(status==2); se=np.sqrt(p*(1-p)/N)
r=dict(n=n,mu=mu,ps=ps,T=T,trials=N,successes=int(sum(status==2)),censored=int(sum(status==3)),analytic=float(p),estimate=float(obs),z=float((obs-p)/se),seed=987654)
(Path(__file__).parent/'results'/'replication.json').write_text(json.dumps(r,indent=2))
print(r)
