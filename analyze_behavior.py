"""Supplementary evaluation trajectories and action distributions from archived traces."""
from pathlib import Path
import sys,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1] if len(sys.argv)>1 else 'multiseed_results')
versions=['V2_style','V3_style']; labels=['Penalty 2','Penalty 10']; data={}; actions=[]
for v in versions:
    runs=[]
    for p in sorted((root/v).glob('seed_*/traces.csv')):
        with p.open(newline='') as f: rows=[r for r in csv.DictReader(f) if r['method']=='DQN']
        assert len(rows)==301 and [int(r['iteration']) for r in rows]==list(range(301)),p
        a=np.array([int(r['action_for_next_update']) for r in rows if r['action_for_next_update']!='']); assert len(a)==300,p
        runs.append(np.array([[float(r['energy']),float(r['volume_error'])] for r in rows]))
        counts=np.bincount(a,minlength=3); actions.append([v,p.parent.name,*counts])
    assert len(runs)==5,v
    data[v]=np.stack(runs)
with (root/'action_counts.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['version','seed','conservative','normal','aggressive']); w.writerows(actions)
fig,axes=plt.subplots(1,2,figsize=(10,4))
for v,label in zip(versions,labels):
    x=data[v]; m=x.mean(axis=0); sd=x.std(axis=0,ddof=1)
    for i,ax in enumerate(axes):
        line,=ax.plot(np.arange(301),m[:,i],label=label); ax.fill_between(np.arange(301),m[:,i]-sd[:,i],m[:,i]+sd[:,i],alpha=.18,color=line.get_color()); ax.set_xlabel('Optimization iteration'); ax.legend()
axes[0].set_ylabel('Strain energy'); axes[1].set_ylabel('L2 volume error'); axes[1].axhline(.01,ls='--',color='gray'); fig.tight_layout(); fig.savefig(root/'convergence.png',dpi=220); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,3)); bottom=np.zeros(2)
for i,name in enumerate(['Conservative','Normal','Aggressive']):
    values=np.array([sum(r[i+2] for r in actions if r[0]==v)/1500*100 for v in versions]); ax.barh(labels,values,left=bottom,label=name); bottom+=values
ax.set_xlabel('Share of optimization updates (%)'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3,fontsize=8); fig.tight_layout(); fig.savefig(root/'action_distribution.png',dpi=220,bbox_inches='tight'); plt.close(fig)
print('Wrote action_counts.csv, convergence.png, action_distribution.png')
