
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(".")

# Change these paths to match your actual folders.
EXPERIMENTS = {
    ("DQN", 2): "multiseed_results/V2_style",
    ("DQN", 10): "multiseed_results/V3_style",

    ("PPO", 2): "ppo_results/lambda2",
    ("PPO", 10): "ppo_results/lambda10",

    ("A2C", 2): "a2c_results/lambda2",
    ("A2C", 10): "a2c_results/lambda10",
}

SEEDS = [1, 2, 3, 4, 5]
TOLERANCE = 0.01


def find_trajectory_csv(seed_dir):
    """Find a CSV containing iteration, energy and volume_error."""
    for path in seed_dir.rglob("*.csv"):
        try:
            df = pd.read_csv(path, nrows=5)
        except Exception:
            continue

        cols = set(df.columns.str.lower())

        required = {"iteration", "energy", "volume_error"}
        if required.issubset(cols):
            return path

    return None


def load_seed(seed_dir, algorithm):
    path = find_trajectory_csv(seed_dir)

    if path is None:
        print(f"Missing trajectory CSV: {seed_dir}")
        return None

    df = pd.read_csv(path)

    # Keep nominal evaluation contrast.
    if "contrast" in df.columns:
        df = df[np.isclose(df["contrast"], 1.0)]

    # Keep the learned algorithm's evaluation, if method exists.
    if "method" in df.columns:
        methods = df["method"].astype(str).str.lower()
        matching = methods.str.contains(algorithm.lower(), regex=False)

        if matching.any():
            df = df[matching]

    # Normalize column names.
    df.columns = df.columns.str.lower()

    result = df[["iteration", "energy", "volume_error"]].copy()

    for col in ["iteration", "energy", "volume_error"]:
        result[col] = pd.to_numeric(result[col], errors="coerce")

    result = result.dropna()
    result["seed"] = seed_dir.name

    return result


def load_experiment(directory, algorithm):
    directory = ROOT / directory
    trajectories = []

    for seed in SEEDS:
        seed_dir = directory / f"seed_{seed}"

        if not seed_dir.exists():
            print(f"Missing folder: {seed_dir}")
            continue

        df = load_seed(seed_dir, algorithm)

        if df is not None and not df.empty:
            trajectories.append(df)
            print(f"Loaded {algorithm}: {seed_dir}")

    return trajectories


def calculate_statistics(trajectories):
    combined = pd.concat(trajectories, ignore_index=True)

    stats = combined.groupby("iteration").agg(
        energy_mean=("energy", "mean"),
        energy_sd=("energy", "std"),
        volume_mean=("volume_error", "mean"),
        volume_sd=("volume_error", "std"),
        n=("seed", "nunique"),
    ).reset_index()

    stats[["energy_sd", "volume_sd"]] = (
        stats[["energy_sd", "volume_sd"]].fillna(0)
    )

    return stats


def make_plot(algorithm, results, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    for penalty in [2, 10]:
        if penalty not in results:
            continue

        stats = results[penalty]
        x = stats["iteration"]

        # Energy
        y = stats["energy_mean"]
        sd = stats["energy_sd"]

        line, = axes[0].plot(
            x, y, linewidth=2,
            label=f"λ = {penalty}"
        )

        axes[0].fill_between(
            x, y - sd, y + sd,
            color=line.get_color(), alpha=0.18
        )

        # Volume error
        y = stats["volume_mean"]
        sd = stats["volume_sd"]

        line, = axes[1].plot(
            x, y, linewidth=2,
            label=f"λ = {penalty}"
        )

        axes[1].fill_between(
            x,
            np.maximum(0, y - sd),
            y + sd,
            color=line.get_color(), alpha=0.18
        )

    axes[0].set_xlabel("Optimization iteration")
    axes[0].set_ylabel("Strain energy")
    axes[0].set_title(f"{algorithm}: strain energy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].axhline(
        TOLERANCE,
        linestyle="--",
        color="black",
        label="Tolerance"
    )
    axes[1].set_xlabel("Optimization iteration")
    axes[1].set_ylabel("L2 volume error")
    axes[1].set_title(f"{algorithm}: volume error")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_dir / f"{algorithm.lower()}_mean_eval_trajectory.png",
        dpi=250
    )
    plt.close(fig)


def main():
    output_dir = ROOT / "trajectory_analysis"
    output_dir.mkdir(exist_ok=True)

    all_summaries = []

    for (algorithm, penalty), directory in EXPERIMENTS.items():
        trajectories = load_experiment(directory, algorithm)

        if not trajectories:
            print(f"No data for {algorithm}, λ={penalty}")
            continue

        stats = calculate_statistics(trajectories)

        stats.insert(0, "algorithm", algorithm)
        stats.insert(1, "penalty", penalty)

        stats.to_csv(
            output_dir /
            f"{algorithm.lower()}_lambda{penalty}_trajectory.csv",
            index=False
        )

        all_summaries.append(stats)

        # Store for plotting.
        if algorithm not in plot_data:
            plot_data[algorithm] = {}

        plot_data[algorithm][penalty] = stats

    if all_summaries:
        pd.concat(all_summaries).to_csv(
            output_dir / "all_trajectory_statistics.csv",
            index=False
        )

    for algorithm, results in plot_data.items():
        make_plot(algorithm, results, output_dir)

    print(f"\nFinished. Results saved in {output_dir}")


plot_data = {}

if __name__ == "__main__":
    main()
