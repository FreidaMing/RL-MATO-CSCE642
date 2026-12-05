"""PPO / A2C controllers for the RL-MATO solver.
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from run_penalty import Env


class ActorCritic(nn.Module):
    """Categorical actor for 3 solver actions + scalar state-value critic."""
    def __init__(self, state_dim=9, action_dim=3):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        self.policy = nn.Linear(64, action_dim)
        self.value = nn.Linear(64, 1)

    def forward(self, state):
        z = self.shared(state)
        return self.policy(z), self.value(z).squeeze(-1)

    def act(self, state, deterministic=False):
        state_t = torch.as_tensor(state, dtype=torch.float32)
        logits, value = self(state_t)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits) if deterministic else dist.sample()
        return int(action.item()), dist.log_prob(action), value


def discounted_gae(rewards, dones, values, gamma, gae_lambda):
    """Compute GAE advantages and lambda-return critic targets."""
    advantages = torch.zeros_like(rewards)
    gae = 0.0
    next_value = 0.0  # each collected trajectory is a complete episode
    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        gae = delta + gamma * gae_lambda * nonterminal * gae
        advantages[t] = gae
        next_value = values[t]
    returns = advantages + values
    return advantages, returns



def train_update(model, optimizer, batch, algo, args):
    states, actions, old_logp, rewards, dones, values = batch

    advantages, returns = discounted_gae(
        rewards, dones, values,
        args.gamma, args.gae_lambda
    )

    if algo == "ppo" and len(advantages) > 1:
        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std(unbiased=False) + 1e-8)

    n = len(states)
    epochs = args.ppo_epochs if algo == "ppo" else 1

    metrics = {
        "total_loss": [],
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
        "approx_kl": [],
        "clip_fraction": [],
    }

    for _ in range(epochs):
        if algo == "ppo":
            indices = torch.randperm(n)
            minibatches = [
                indices[i:i + args.minibatch_size]
                for i in range(0, n, args.minibatch_size)
            ]
        else:
            minibatches = [torch.arange(n)]

        for idx in minibatches:
            logits, predicted_values = model(states[idx])
            dist = Categorical(logits=logits)

            new_logp = dist.log_prob(actions[idx])
            entropy = dist.entropy().mean()

            log_ratio = new_logp - old_logp[idx]
            ratio = torch.exp(log_ratio)

            if algo == "ppo":
                unclipped = ratio * advantages[idx]
                clipped = torch.clamp(
                    ratio,
                    1.0 - args.clip_eps,
                    1.0 + args.clip_eps
                ) * advantages[idx]

                policy_loss = -torch.minimum(
                    unclipped, clipped
                ).mean()

                clip_fraction = (
                    (torch.abs(ratio - 1.0) > args.clip_eps)
                    .float().mean()
                )

            else:
                policy_loss = -(
                    new_logp * advantages[idx].detach()
                ).mean()

                clip_fraction = torch.tensor(0.0)

            value_loss = nn.functional.mse_loss(
                predicted_values, returns[idx]
            )

            loss = (
                policy_loss
                + args.value_coef * value_loss
                - args.entropy_coef * entropy
            )

            optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm
            )

            optimizer.step()

            with torch.no_grad():
                approx_kl = (
                    (ratio - 1.0) - log_ratio
                ).mean()

            metrics["total_loss"].append(loss.item())
            metrics["policy_loss"].append(policy_loss.item())
            metrics["value_loss"].append(value_loss.item())
            metrics["entropy"].append(entropy.item())
            metrics["approx_kl"].append(approx_kl.item())
            metrics["clip_fraction"].append(
                clip_fraction.item()
            )

    return {
        key: float(np.mean(value))
        for key, value in metrics.items()
    }


def evaluate(model, args, out_dir):
    rows, traces = [], []
    model.eval()
    for contrast in [1.0]:
        for mode in [
    "conservative",
    "normal",
    "aggressive",
    "schedule",
    args.algo.upper()
]:
            env = Env(args, contrast)
            state = env.reset()
            done = False
            while not done:
                if mode == "conservative":
                    action = 0
                elif mode == "normal":
                    action = 1
                elif mode == "aggressive":
                    action = 2
                elif mode == "schedule":
                    it = env.d["iteration"]
                    action = 2 if it < args.iterations * 0.4 else (
                        1 if it < args.iterations * 0.7 else 0
                    )
                else:
                    with torch.no_grad():
                        action, _, _ = model.act(state, deterministic=True)
                state, _, done = env.step(action)

            history = env.history
            final = history[-1]
            volume_error = lambda x: float(np.linalg.norm(x["volumes"] - x["target"]))
            convergence = None
            for i in range(45, len(history)):
                window = history[i - 4:i + 1]
                compliance = np.array([x["compliance"] for x in window])
                max_vol_error = max(volume_error(x) for x in window)
                rel_change = np.abs(np.diff(compliance)) / np.maximum(
                    np.abs(compliance[:-1]), 1e-12
                )
                if max_vol_error <= 0.01 and np.max(rel_change) <= 0.005:
                    convergence = i
                    break

            rows.append([
                args.seed,
                args.volume_penalty,
                contrast,
                mode,
                final["compliance"],
                volume_error(final),
                "" if convergence is None else convergence,
                time.perf_counter() - env.start,
            ])
            print("EVAL", rows[-1], flush=True)

            for i, item in enumerate(history):
                traces.append([
                        args.seed,
                        args.volume_penalty,
                        contrast,
                        mode,
                        i,
                        item["compliance"],
                        volume_error(item),
                        env.actions[i - 1] if 0 < i <= len(env.actions) else "",
                        *item["volumes"],
                    ])
    with (out_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
                "seed",
                "penalty",
                "contrast",
                "method",
                "final_energy",
                "final_volume_error",
                "first_convergence_iteration",
                "seconds",
            ])
        writer.writerows(rows)

    with (out_dir / "traces.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "seed",
            "penalty",
            "contrast",
            "method",
            "iteration",
            "compliance",
            "volume_error",
            "action",
            *[f"V{i}" for i in range(5)],
        ])
        writer.writerows(traces)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ppo", "a2c"], default="ppo")
    p.add_argument(
    "--volume-penalty",
    dest="volume_penalty",
    type=float,
    choices=[2.0, 10.0],
    default=2.0
)
    p.add_argument("--els", type=float, default=2.0)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=None)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=8)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    out_dir = Path(args.out or f"results_{args.algo}")
    out_dir.mkdir(parents=True, exist_ok=True)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    training_log = []
    start_time = time.perf_counter()

    for episode in range(args.episodes):
        contrast = float(np.random.uniform(0.8, 1.2))
        env = Env(args, contrast)

        state = env.reset()
        done = False
        episode_return = 0.0

        states, actions, logps = [], [], []
        rewards, dones, values = [], [], []

        model.train()

        while not done:
            action, logp, value = model.act(state)

            next_state, reward, done = env.step(action)

            states.append(state)
            actions.append(action)
            logps.append(float(logp.detach()))
            rewards.append(reward)
            dones.append(float(done))
            values.append(float(value.detach()))

            state = next_state
            episode_return += reward

        batch = (
            torch.tensor(np.asarray(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(logps, dtype=torch.float32),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
            torch.tensor(values, dtype=torch.float32),
        )

        metrics = train_update(
            model, optimizer, batch, args.algo, args
        )

        training_log.append([
            episode + 1,
            contrast,
            episode_return,
            np.mean(rewards),
            len(rewards),
            metrics["total_loss"],
            metrics["policy_loss"],
            metrics["value_loss"],
            metrics["entropy"],
            metrics["approx_kl"],
            metrics["clip_fraction"],
        ])

        print(
            f"{args.algo.upper()} "
            f"Episode {episode + 1}/{args.episodes} | "
            f"Return: {episode_return:.4f} | "
            f"Mean reward: {np.mean(rewards):.4f} | "
            f"Total loss: {metrics['total_loss']:.4f} | "
            f"Policy loss: {metrics['policy_loss']:.4f} | "
            f"Value loss: {metrics['value_loss']:.4f} | "
            f"Entropy: {metrics['entropy']:.4f}",
            flush=True,
        )

        if args.algo == "ppo":
            print(
                f"    KL: {metrics['approx_kl']:.5f} | "
                f"Clip fraction: {metrics['clip_fraction']:.3f}",
                flush=True,
            )

    with (out_dir / "training.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode",
            "contrast",
            "episode_return",
            "mean_step_reward",
            "episode_length",
            "total_loss",
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_fraction",
        ])
        writer.writerows(training_log)

    # Save trained model and experiment configuration.
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "algo": args.algo,
            "seed": args.seed,
            "penalty": args.volume_penalty,
            "episodes": args.episodes,
            "iterations": args.iterations,
            "block": args.block,
            "els": args.els,
            "samples": args.samples,
        },
        out_dir / "model.pt",
    )

    # Evaluate learned policy and four deterministic baselines.
    evaluate(model, args, out_dir)

if __name__ == "__main__":
    main()
