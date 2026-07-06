"""
This algorithm imports the training functions from the algorithms we implemented in the previous assignments

I am submitting this file as well because it is the one that produced the comparison plot in the report (§3.3/Figure 2)

It needs the previous algorithms I implemented (Assignments 2 & 3) in order to run because it imports it one by one
You can run it if you want to using my implementations from the previous 2 projects but it takes a significant amount of time to run and plot the results
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import gymnasium as gym

#algorithm imports
from train_ppo   import train as ppo_train
from Reinforce  import train as reinforce_train
from a2c  import train   as a2c_train
from Qlearning_TNER import train_qlearn
from Qnet import Qnet

#configure the seeds and steps for the comparison
SEEDS = [42, 123, 456, 789, 1337]
N_STEPS = 100_000


#ppo training
def run_ppo(seed):
    return ppo_train(n_steps=N_STEPS, seed=seed)


#the reinforce from our previous assignment
#we trim to N steps so as for all our methods to share the same x-axis 
def run_reinforce(seed):
    records, _ = reinforce_train(
        n_episodes=5000,
        gamma=0.99,
        lr=1e-3,
        seed=seed,
    )
    return [(s, r) for s, r in records if s <= N_STEPS]


#run a2c from our previous assignment
def run_a2c(seed):

    episode_returns = a2c_train(
        n_episodes=50_000,
        gamma=0.99,
        lr_policy=3e-3,
        lr_value=1e-2,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        seed=seed,
    )
    records, total_steps = [], 0
    for ep_return in episode_returns:
        total_steps += int(ep_return)
        if total_steps > N_STEPS:
            break
        records.append((total_steps, ep_return))
    return records


#run dqn imported from our previous assignment implementation 
def run_dqn(seed):
    import random, torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    q_net  = Qnet(4, 2)
    episode_rewards = train_qlearn(
        environment=env,
        q_net=q_net,
        alpha=0.001,
        gamma=0.99,
        epsilon=0.05,
        num_episodes=50_000,
        batch_size=64,
        buffer_capacity=10_000,
        target_update_freq=100,
    )
    env.close()

    records, total_steps = [], 0
    for ep_return in episode_rewards:
        total_steps += int(ep_return)
        if total_steps > N_STEPS:
            break
        records.append((total_steps, ep_return))
    return records

#smoothing of the curves
def to_smooth_curve(records_list, n_points=500, smooth_window=30):
    xs  = np.linspace(0, N_STEPS, n_points)
    kernel = np.ones(smooth_window) / smooth_window
    half = smooth_window // 2
    ys= []
    for records in records_list:
        steps  = np.array([r[0] for r in records], dtype=float)
        returns = np.array([r[1] for r in records], dtype=float)
        interped = np.interp(xs, steps, returns)
        padded   = np.pad(interped, half, mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")[:n_points]
        # smoothed= np.convolve(interped, kernel, mode="same")
        ys.append(smoothed)
    return xs, np.array(ys)


def plot_band(ax, xs, ys, label, color, linestyle):
    mean = ys.mean(axis=0)
    std  = ys.std(axis=0)
    ax.plot(xs, mean, label=label, color=color,
            linestyle=linestyle, linewidth=2.0)
    ax.fill_between(xs, mean - std, mean + std, alpha=0.15, color=color)


def main():
    METHODS = [
        (run_ppo, "PPO (ours)",  "tab:green",  "-"),
        (run_a2c,  "A2C",  "tab:orange", "--"),
        (run_reinforce, "REINFORCE",  "tab:blue", "--"),
        (run_dqn,"DQN (TN+ER)", "tab:red",  "--"),
    ]

    all_results = {}
    for train_fn, label, color, ls in METHODS:
        print(f"\n{'─'*52}\n  Training: {label}\n{'─'*52}")
        seed_records = []
        for seed in SEEDS:
            print(f"    seed {seed} ...", end=" ", flush=True)
            try:
                records = train_fn(seed)
                seed_records.append(records)
                last = records[-1][1] if records else float("nan")
                print(f"done  (last return: {last:.0f})")
            except Exception as e:
                print(f"ERROR: {e}", file=sys.stderr)
        all_results[label] = (seed_records, color, ls)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for label, (seed_records, color, ls) in all_results.items():
        if not seed_records:
            continue
        xs, ys = to_smooth_curve(seed_records)
        plot_band(ax, xs, ys, label=label, color=color, linestyle=ls)

    ax.axhline(500, color="gray", linestyle=":", linewidth=1.2,
               label="Max return (500)")
    ax.set_xlabel("Environment Steps", fontsize=11)
    ax.set_ylabel("Episode Return",    fontsize=11)
    ax.set_title(
        "CartPole-v1: PPO vs. Prior Methods\n"
        f"(mean ± std over {len(SEEDS)} seeds)",
        fontsize=12,
    )
    ax.set_xlim(0, N_STEPS)
    ax.set_ylim(0, 520)
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{int(x / 1000)}k")
    )
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig("results_comparison.png", dpi=150, bbox_inches="tight")
    print("\nSaved as results_comparison.png")


if __name__ == "__main__":
    main()
