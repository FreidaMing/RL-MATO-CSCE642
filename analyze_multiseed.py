import sys,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
root=Path(sys.argv[1] if len(sys.argv)>1 else 'multiseed_results')
rows=[]
for p in sorted(root.glob('V*_style/seed_*/completed.json')):
    d=p.parent; version=d.parent.name; seed=int(d.name.split('_')[-1]); manifest=json.loads(p.read_text()); cmd=manifest['command']; settings={k:cmd[cmd.index(k)+1] for k in ['--episodes','--iterations','--els','--samples','--block','--eval-contrast']}
    for r in csv.DictReader((d/'summary.csv').open()):
        rows.append(dict(version=version,seed=seed,**settings,**r,training_seconds=(d/'training_seconds.txt').read_text().strip(),final_error_le_0_01=int(float(r['final_volume_error'])<=.01)))
if not rows: raise SystemExit('No completed runs')
if len({tuple(r[k] for k in ['--episodes','--iterations','--els','--samples','--block','--eval-contrast']) for r in rows})!=1: raise SystemExit('Mixed experiment settings; use separate output directories')
def write(name, data):
    if data:
        with (root/name).open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
write('all_seeds.csv',rows)
metrics=['final_energy','final_volume_error']; versions=['V2_style','V3_style']; stats=[]; pairs=[]
for metric in metrics:
    groups={v:{r['seed']:float(r[metric]) for r in rows if r['version']==v and r['method']=='DQN'} for v in versions}
    for v,g in groups.items():
        x=np.array(list(g.values())); n=len(x)
        if n: stats.append(dict(metric=metric,version=v,n=n,mean=x.mean(),sd=x.std(ddof=1) if n>1 else ''))
    common=sorted(groups[versions[0]].keys() & groups[versions[1]].keys()); diff=np.array([groups[versions[1]][s]-groups[versions[0]][s] for s in common]); n=len(diff)
    if n:
        sd=diff.std(ddof=1) if n>1 else np.nan; half=t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan
        pairs.append(dict(metric=metric,n=n,mean_V3_minus_V2=diff.mean(),sd=sd,ci95_low=diff.mean()-half,ci95_high=diff.mean()+half))
    fig,ax=plt.subplots(figsize=(5,4));
    for i,v in enumerate(versions):
        g=groups[v]; x=np.array(list(g.values()));
        if len(x): ax.errorbar(i,x.mean(),yerr=x.std(ddof=1) if len(x)>1 else None,fmt='o',capsize=5,color='black');ax.scatter(np.full(len(x),i),x,alpha=.7)
    for s in common: ax.plot([0,1],[groups[v][s] for v in versions],alpha=.35,color='gray')
    for r in rows:
        if r['method']!='DQN': ax.axhline(float(r[metric]),linestyle=':',alpha=.45,label=r['method'])
    ax.set_xticks([0,1],['Penalty 2','Penalty 10']);ax.set_ylabel('Strain energy (solver compliance)' if metric=='final_energy' else 'L2 volume error');ax.set_title('Contrast = 1.0 | paired seeds');ax.legend(fontsize=7) if any(r['method']!='DQN' for r in rows) else None;fig.tight_layout();fig.savefig(root/(metric+'.png'),dpi=220);plt.close(fig)
write('statistical_summary.csv',stats);write('paired_differences.csv',pairs)
print('Completed DQN runs:',sum(r['method']=='DQN' for r in rows))
