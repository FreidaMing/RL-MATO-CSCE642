
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()
parser.add_argument("--input", default="results_ppo")
args = parser.parse_args()

folder = Path(args.input)
df = pd.read_csv(folder / "training.csv")

# 1. Episode reward
plt.figure(figsize=(9, 5))
plt.plot(
    df["episode"],
    df["episode_return"],
    marker="o",
    label="Episode return"
)
plt.xlabel("Episode")
plt.ylabel("Cumulative reward")
plt.title("Training Reward")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(folder / "training_reward.png", dpi=200)
plt.close()

# 2. Moving average reward
window = min(5, len(df))

plt.figure(figsize=(9, 5))
plt.plot(
    df["episode"],
    df["episode_return"],
    alpha=0.3,
    label="Raw reward"
)
plt.plot(
    df["episode"],
    df["episode_return"].rolling(
        window, min_periods=1
    ).mean(),
    label=f"{window}-episode moving average"
)
plt.xlabel("Episode")
plt.ylabel("Cumulative reward")
plt.title("Reward Progress")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(folder / "reward_moving_average.png", dpi=200)
plt.close()

# 3. Loss components
plt.figure(figsize=(9, 5))

for column in [
    "total_loss",
    "policy_loss",
    "value_loss"
]:
    plt.plot(df["episode"], df[column], label=column)

plt.xlabel("Episode")
plt.ylabel("Loss")
plt.title("Actor-Critic Training Loss")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(folder / "training_loss.png", dpi=200)
plt.close()

# 4. Policy entropy
plt.figure(figsize=(9, 5))
plt.plot(df["episode"], df["entropy"])
plt.xlabel("Episode")
plt.ylabel("Entropy")
plt.title("Policy Entropy During Training")
plt.grid(True)
plt.tight_layout()
plt.savefig(folder / "training_entropy.png", dpi=200)
plt.close()

print(f"Graphs saved in {folder.resolve()}")
