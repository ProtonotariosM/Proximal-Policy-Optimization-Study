import gymnasium as gym
import numpy as np
from ppo import PPO
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def train(
    n_steps: int   = 100_000,  #total environment step budget
    rollout_len:int = 2048,     #T are the steps collected per iteration 
    seed: int   = 42,
    #the PPO hyper-parameters
    lr:float = 3e-4,
    gamma:float = 0.99,
    lam:float = 0.95,
    clip_eps: float = 0.2,   #ε in L^CLIP 
    n_epochs: int   = 10,   #K epochs per iteration 
    batch_size: int   = 64,    #M minibatch size 
    vf_coef:  float = 0.5,  #c1 for L^VF
    ent_coef:float = 0.01,   #c2 for entropy bonus
    max_grad_norm: float = 0.5,
):
    """
    train PPO and return episode records for plotting
    """
    env = gym.make("CartPole-v1")

    #initialise πθ (actor) and Vφ (critic)
    agent = PPO(
        state_dim=4, action_dim=2,
        lr=lr, gamma=gamma, lam=lam,
        clip_eps=clip_eps, n_epochs=n_epochs, batch_size=batch_size,
        vf_coef=vf_coef, ent_coef=ent_coef, max_grad_norm=max_grad_norm,
    )

    records = []  
    total_steps = 0
    ep_rewards  = []   #accumulates rewards for the current episode

    state, _ = env.reset(seed=seed)

    # Algorithm 1: outer loop (iterations)
    while total_steps < n_steps:

        #run policy πθ_old in environment for T timesteps
        states, actions, log_probs, rewards, values, dones =[], [], [], [], [], []

        for _ in range(rollout_len):
            action, log_prob, value = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            states.append(state)
            actions.append(action)
            log_probs.append(log_prob)    #log πθ_old(a_t|s_t) is fixed for K epochs
            rewards.append(float(reward))
            values.append(value)     #Vφ(s_t) for GAE
            dones.append(float(done))
            ep_rewards.append(reward)

            state = next_state
            total_steps += 1

            if done:
                records.append((total_steps, float(sum(ep_rewards))))
                ep_rewards = []
                state, _ = env.reset()

            if total_steps >= n_steps:
                break

        _, _, next_value = agent.select_action(state)

        #compute advantage estimates  A_1, ..., A_T
        advantages, returns = agent.compute_gae(rewards, values, dones, next_value)

        #optimise L^PPO with respec to θ, K epochs, minibatch size M
        agent.update(states, actions, log_probs, advantages, returns)

    env.close()
    return records


#plot the learning curve 
def plot_learning_curve(
    all_records: list,
    n_points: int = 500,
    max_steps:int = 100_000,
    save_path:  str = "ppo_learning_curve.png",
):
    xs = np.linspace(0, max_steps, n_points)
 
    ys_per_seed = []
    for records in all_records:
        steps   = np.array([r[0] for r in records], dtype=float)
        returns = np.array([r[1] for r in records], dtype=float)
        ys_per_seed.append(np.interp(xs, steps, returns))
 
    ys  = np.array(ys_per_seed)   
    mean = ys.mean(axis=0)
    std  = ys.std(axis=0)
 
    fig, ax = plt.subplots(figsize=(7, 4))
 
    ax.plot(xs, mean, color="tab:green", linewidth=2.0, label="PPO (mean)")
    ax.fill_between(xs, mean - std, mean + std,
                    alpha=0.2, color="tab:green", label="± 1 std")
    ax.axhline(500, color="gray", linestyle=":", linewidth=1.2, label="Max return (500)")
 
    ax.set_xlabel("Environment Steps", fontsize=11)
    ax.set_ylabel("Episode Return", fontsize=11)
    ax.set_title(
        f"PPO on CartPole-v1 — Learning Curve\n"
        f"(mean ± std over {len(all_records)} seeds)",
        fontsize=12,
    )
    ax.set_xlim(0, max_steps)
    ax.set_ylim(0, 520)
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{int(x / 1000)}k")
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.25, linestyle="--")
 
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()
 
#run the main to create the learning curve plot
if __name__ == "__main__":
    SEEDS = [42, 123, 456, 789, 1337]
    N_STEPS = 150_000
 
    print(f"Training PPO on CartPole-v1 ({N_STEPS} steps, {len(SEEDS)} seeds)\n")
    all_records = []
    for seed in SEEDS:
        print(f"  seed {seed} ...", end=" ", flush=True)
        records = train(n_steps=N_STEPS, seed=seed)
        all_records.append(records)
        print(f"done  (last return: {records[-1][1]:.0f})")
 
    plot_learning_curve(all_records, max_steps=N_STEPS)

