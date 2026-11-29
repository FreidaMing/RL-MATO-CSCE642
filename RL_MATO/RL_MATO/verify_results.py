"""Validate archived five-seed experiments against recorded source hashes and traces."""
import csv, hashlib, json, math, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'multiseed_results'
def read(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
for version,penalty in [('V2_style',2),('V3_style',10)]:
    for seed in range(1,6):
        d=root/version/f'seed_{seed}'
        manifest=json.loads((d/'completed.json').read_text()); cmd=manifest['command']
        for name,digest in manifest['source_sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
        for key,val in {'--seed':seed,'--volume-penalty':penalty,'--episodes':100,'--iterations':300,'--els':2,'--samples':4,'--block':5,'--eval-contrast':1}.items():
            assert float(cmd[cmd.index(key)+1])==val,(d,key)
        training=read(d/'training.csv'); assert [int(float(r['episode'])) for r in training]==list(range(100)),d
        summaries=read(d/'summary.csv'); traces=read(d/'traces.csv')
        expected={'DQN','conservative','normal','aggressive','schedule'} if version=='V2_style' and seed==1 else {'DQN'}
        assert len(summaries)==len(expected) and {r['method'] for r in summaries}==expected,d
        for s in summaries:
            h=[r for r in traces if r['method']==s['method']]
            assert [int(r['iteration']) for r in h]==list(range(301)),d
            for key,trace_key in [('final_energy','energy'),('final_volume_error','volume_error')]:
                assert math.isclose(float(s[key]),float(h[-1][trace_key]),rel_tol=1e-10),d
            assert all(float(r['contrast'])==1 for r in h),d
        assert (d/'dqn.pt').stat().st_size>0 and float((d/'training_seconds.txt').read_text())>0,d
        print('PASS',version,seed)
print('Verified all 10 archived training runs and source hashes.')
