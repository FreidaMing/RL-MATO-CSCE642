# RL-MATO: paired five-seed penalty experiment

The uploaded original `run.py`, `mato_env.py`, and `mato_original.py` are unchanged. `run_penalty.py` is an AI-assisted adaptation of `run.py`; it parameterizes the volume penalty and restricts evaluation to a chosen contrast. The coefficient-10 variant is reconstructed, not a verified copy of historical V3. Verify historical versions before combining data. A fresh comparison holds all other settings fixed. Training contrast remains Uniform(0.8,1.2); evaluation is 1.0. No checkpoint reuse. Each seed trains both variants from scratch. Four deterministic baselines are evaluated once in the first coefficient-2 run.

Install dependencies: `python -m pip install numpy scipy matplotlib torch`

From this folder:

```
python run_multiseed.py --smoke
python run_multiseed.py --jobs 2
```

Smoke uses one episode, five iterations, one seed and a separate output folder; it is not research evidence. Full defaults: five seeds 1–5, 100 episodes, 300 iterations, mesh size 2, 4x4 samples, action block 5. Use `--jobs 1` on resource-limited machines. Re-run the same command to skip successfully completed runs with matching manifest; incomplete runs restart. Do not change source/configuration mid-experiment or mix results from different configurations; use a separate `--out` directory for each experiment. Logs are in each seed folder (`run.log`). Each run writes summary, traces, training returns, checkpoint, timing, and a completion manifest. Run `python analyze_multiseed.py multiseed_results` to regenerate summaries from completed runs, including partial datasets.

Outputs: all_seeds.csv, statistical_summary.csv (sample SD), paired_differences.csv (V3 minus V2, exploratory paired t confidence interval), final_energy.png, final_volume_error.png. Baselines are horizontal references. The solver's compliance variable is strain energy (half F^T u). The final-error flag uses L2 error <=0.01, not a proof of all geometric constraints or convergence; the original five-iteration convergence test remains unchanged. Report the number of completed pairs and avoid claiming statistical significance from a single seed. Training rewards differ in scale between penalty variants, so raw returns should not be interpreted as a common performance measure. Review and attribute AI-assisted code under the course policy.

## Archived final experiment (November 29, 2026)

This release includes the ten actual completed Colab runs in `multiseed_results/`, including checkpoints, raw traces, logs, and completion manifests. The source hashes for `run_penalty.py` and `mato_env.py` match every archived run. The four baselines are in V2_style/seed_1. No smoke-test data are included. Historical pilot results are not combined with this controlled comparison.

| Metric | Penalty 2 (mean ± sample SD) | Penalty 10 (mean ± sample SD) |
|---|---:|---:|
| Final strain energy | 58107.86 ± 6319.28 | 61567.70 ± 5946.70 |
| Final L2 volume error | 0.032876 ± 0.020262 | 0.021316 ± 0.010094 |

Mean volume error fell 35.16%, while mean strain energy increased 5.95%. Both paired 95% t intervals include zero. None of the ten runs met the final L2 tolerance of 0.01. These results support a descriptive trade-off, not a statistically established advantage. Evaluation at contrast 1.0 is in the training range.

### Reproduce analysis without training

```bash
python verify_results.py
python analyze_multiseed.py multiseed_results
python analyze_behavior.py multiseed_results
```

The verification script checks recorded source hashes, configuration, episode and iteration counts, and agreement of final trace and summary metrics. The additional behavior script reproduces convergence and action-count plots from evaluation traces. These scripts were added after the Colab experiment; the solver and training scripts are unchanged. Historical manifests contain original Colab paths; do not edit them. To retrain locally use a **new** output directory because the batch runner compares absolute command paths as part of resume validation:

```bash
python run_multiseed.py --jobs 2 --seeds 1 2 3 4 5 --episodes 100 --iterations 300 --out reproduced_results
```

Exact Python/package versions from the original Colab session were not recorded. Numerical and timing differences are possible across environments. The original research solver requires the team's appropriate bibliographic attribution before final submission. Review and disclose AI-assisted scripting per course policy.


