# RL-MATO course project prototype
Original solver: `mato_original.py`, supplied by the project team as pre-existing research code. `mato_env.py` adapts that solver into a generator yielding the evaluated design before the next update; the original mechanics, ALM and geometry projections are retained. `run.py` adds a DQN, fixed policies and a scheduled baseline. Review and attribute AI-assisted changes in accordance with course policy.

Install Python dependencies: `pip install numpy scipy matplotlib torch`. Run from this folder:

```
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python run.py --els 2 --samples 4 --iterations 60 --episodes 12 --seed 1 --out pilot_reproduce
```

For a longer experiment: `python run.py --els 1 --samples 8 --iterations 300 --episodes 50 --out extended`. Original spatial resolution is 0.5, with 20x20 sampling; refinement disabled in all RL comparisons. Full-resolution training is expensive. On Windows PowerShell omit the shell environment prefixes or set them with `$env:OPENBLAS_NUM_THREADS='1'` and `$env:MPLBACKEND='Agg'`.

Pilot: 12 training episodes, one seed, 60 update budget, action held for five iterations, 2-unit fixed mesh, 4x4 samples. Training contrast uniform [0.8,1.2]; tests 0.7, 1.0, 1.3. 1.0 is in-range, not out-of-distribution. No early stopping; first five-point window after iteration 45 with L2 volume error <=0.01 and relative energy changes <=0.005 is recorded retrospectively. Blank means no qualifying window. Original solver calls half of F^T u 'compliance'; CSV names use energy. Lower energy alone is not sufficient when volume constraints differ. Cost parameters are defined in original solver but not used in its active update. DQN controls only time step and diffusion, not ALM. Reward oscillation proxy is mean absolute recent phase-volume change (not sign reversal). All hyperparameters are initial engineering choices, not tuned. Runtime is environment evaluation only; training overhead separately saved. Results are preliminary, not statistical evidence. No claims of generalization or convergence acceleration are warranted from one seed and coarse mesh.

`pilot/summary.csv`, `traces.csv`, `training.csv`, `dqn.pt` and `training_seconds.txt` are actual results. Smoke results are not trained-policy results. `--checkpoint pilot/dqn.pt` evaluates without retraining. No GitHub repository or video created.
