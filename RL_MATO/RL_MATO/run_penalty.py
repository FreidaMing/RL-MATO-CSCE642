import argparse, csv, time, random
from pathlib import Path
from collections import deque
import numpy as np
import torch
from torch import nn
from mato_env import trajectory

class Env:
    def __init__(self, args, contrast):
        self.a=args; self.contrast=contrast
    def reset(self):
        self.start=time.perf_counter(); self.gen=trajectory(self.a.els,self.a.iterations+1,self.a.samples,self.contrast)
        self.d=next(self.gen); self.c0=self.d['compliance']; self.history=[self.d]; self.actions=[]
        return self.state()
    def state(self):
        d=self.d; prev=self.history[max(0,len(self.history)-2)]; c=d['compliance']; dc=(prev['compliance']-c)/max(abs(prev['compliance']),1e-12)
        e=d['volumes']-d['target']; oscill=np.mean(np.abs(np.diff([x['volumes'] for x in self.history[-6:]],axis=0))) if len(self.history)>1 else 0.
        return np.array([np.log(max(c/self.c0,1e-12)),dc,*e,oscill,d['iteration']/self.a.iterations],np.float32)
    def step(self, action):
        old=self.d; n=0; done=False
        for _ in range(self.a.block):
            self.d=self.gen.send(action); self.history.append(self.d); self.actions.append(action); n+=1
            if self.d['iteration']>=self.a.iterations: done=True; break
        c=self.d['compliance']; e=np.linalg.norm(self.d['volumes']-self.d['target']); osc=self.state()[-2]
        reward=(old['compliance']-c)/max(abs(old['compliance']),1e-12)-self.a.volume_penalty*e-osc-0.01*n/self.a.block
        if done:self.gen.close()
        return self.state(),float(reward),done

def net():return nn.Sequential(nn.Linear(9,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,3))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--els',type=float,default=2);p.add_argument('--samples',type=int,default=8);p.add_argument('--iterations',type=int,default=100);p.add_argument('--block',type=int,default=5);p.add_argument('--episodes',type=int,default=20);p.add_argument('--seed',type=int,default=1);p.add_argument('--out',default='results');p.add_argument('--checkpoint'); p.add_argument('--volume-penalty',type=float,default=2); p.add_argument('--eval-contrast',type=float,default=1.0); p.add_argument('--dqn-only',action='store_true'); a=p.parse_args(); random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(1)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True); q=net(); target=net();target.load_state_dict(q.state_dict());opt=torch.optim.Adam(q.parameters(),lr=1e-3); replay=deque(maxlen=10000); updates=0; train_start=time.perf_counter(); logs=[]
    for ep in range(0 if a.checkpoint else a.episodes):
        env=Env(a,float(np.random.uniform(.8,1.2)));s=env.reset();done=False;ret=0
        while not done:
            action=random.randrange(3) if random.random()<max(.1,1-ep/max(1,a.episodes*.8)) else int(q(torch.tensor(s)).argmax())
            ns,r,done=env.step(action); replay.append((s,action,r,ns,done));s=ns;ret+=r
            if len(replay)>=32:
                b=random.sample(replay,32); x,ac,re,y,d=map(np.array,zip(*b)); pred=q(torch.tensor(x)).gather(1,torch.tensor(ac).long()[:,None]).squeeze(1)
                with torch.no_grad(): v=torch.tensor(re,dtype=torch.float32)+.99*(1-torch.tensor(d,dtype=torch.float32))*target(torch.tensor(y)).max(1).values
                loss=nn.functional.smooth_l1_loss(pred,v);opt.zero_grad();loss.backward();opt.step();updates+=1
                if updates%50==0:target.load_state_dict(q.state_dict())
        logs.append([ep,ret]);print('train',ep,ret,flush=True)
    if a.checkpoint: q.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True))
    else:
        np.savetxt(out/'training.csv',logs,delimiter=',',header='episode,return',comments='');torch.save(q.state_dict(),out/'dqn.pt');(out/'training_seconds.txt').write_text(str(time.perf_counter()-train_start))
    rows=[]; traces=[]
    for contrast in [a.eval_contrast]:
        for mode in (['DQN'] if a.dqn_only else ['conservative','normal','aggressive','schedule','DQN']):
            e=Env(a,contrast);s=e.reset();done=False
            while not done:
                action={'conservative':0,'normal':1,'aggressive':2,'schedule':2 if e.d['iteration']<a.iterations*.4 else 1 if e.d['iteration']<a.iterations*.7 else 0}.get(mode)
                if mode=='DQN':action=int(q(torch.tensor(s)).argmax())
                s,r,done=e.step(action)
            h=e.history; final=h[-1]; err=lambda x:float(np.linalg.norm(x['volumes']-x['target'])); conv=None
            for i in range(45,len(h)):
                win=h[i-4:i+1]; cc=np.array([x['compliance'] for x in win]); vv=max(err(x) for x in win)
                if vv<=.01 and np.max(np.abs(np.diff(cc))/np.maximum(abs(cc[:-1]),1e-12))<=.005:conv=i;break
            rows.append([contrast,mode,final['compliance'],err(final),conv if conv is not None else '',time.perf_counter()-e.start]);print(rows[-1],flush=True)
            for i,x in enumerate(h):traces.append([contrast,mode,i,x['compliance'],err(x),e.actions[i] if i<len(e.actions) else '',*x['volumes']])
    for name,header,data in [('summary',['contrast','method','final_energy','final_volume_error','first_convergence_iteration','seconds'],rows),('traces',['contrast','method','iteration','energy','volume_error','action_for_next_update',*[f'V{i}' for i in range(5)]],traces)]:
        with (out/(name+'.csv')).open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(data)
if __name__=='__main__':main()
