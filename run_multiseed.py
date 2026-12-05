"""Run paired penalty ablation, preserving the uploaded training distribution."""
import argparse, subprocess, sys, os, json, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='multiseed_results'); p.add_argument('--jobs',type=int,default=1); p.add_argument('--seeds',type=int,nargs='+',default=[1,2,3,4,5]); p.add_argument('--episodes',type=int,default=100); p.add_argument('--iterations',type=int,default=300); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    if a.smoke: a.episodes=1; a.iterations=5; a.seeds=[1]
    out=Path(a.out).resolve(); out=out/'smoke' if a.smoke else out; out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['run_penalty.py','mato_env.py']}
    def run(task):
        name,penalty,seed=task; d=out/name/f'seed_{seed}'; d.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,str(ROOT/'run_penalty.py'),'--els','2','--samples','4','--block','5','--iterations',str(a.iterations),'--episodes',str(a.episodes),'--seed',str(seed),'--volume-penalty',str(penalty),'--eval-contrast','1.0','--out',str(d)]
        if not (name=='V2_style' and seed==a.seeds[0]): cmd+=['--dqn-only']
        manifest={'command':cmd,'source_sha256':hashes}; done=d/'completed.json'
        if done.exists() and json.loads(done.read_text())==manifest and all((d/f).exists() for f in ['summary.csv','traces.csv','training.csv','dqn.pt','training_seconds.txt']): print('SKIP',d,flush=True); return
        done.unlink(missing_ok=True)
        print('START',d,flush=True)
        with (d/'run.log').open('w') as log: subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        done.write_text(json.dumps(manifest,indent=2)); print('DONE',d,flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool: list(pool.map(run,[(v,p,s) for s in a.seeds for v,p in [('V2_style',2),('V3_style',10)]]))
    subprocess.run([sys.executable,str(ROOT/'analyze_multiseed.py'),str(out)],check=True,env=env)
if __name__=='__main__':main()
