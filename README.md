# Assignment 4 — Proximal Policy Optimization (PPO) on CartPole-v1

## Files

| File | Description |
|---|---|
| `ppo.py` | PPO agent: actor/critic networks, GAE, clipped update |
| `train_ppo.py` | PPO training loop + learning curve plot (Figure 1) |
| `for_comparison_plot.py` | Comparison plot of all methods (Figure 2) |
| `requirements.txt` | Python dependencies |

The comparison script (`for_comparison_plot.py`) imports the
REINFORCE, A2C and DQN implementations from Assignments 2 & 3. It is not important to run for our assignment,
as it was only used to create the plot for the comparison of the algorithms. (Submitted just to show how the Figure 2 was created)
In case you need to run it, place the following files from those assignments in the same directory:
`Reinforce.py`, `Policy_Network.py`, `a2c.py`, `Value_Network.py`,
`Qlearning_TNER.py`, `Qnet.py`, `Replay_buffer.py`

---

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

### Experiment — PPO learning curve (Figure 1)

Trains PPO across 5 seeds for 150,000 steps and saves `ppo_learning_curve.png`.

```bash
python train_ppo.py
```

### Extra python file — Comparison of all methods implemented in the previous assignments so the previous codes are needed. 
As it is mentioned above this is only used to create the Figure 2 for the comparison of the algorithms so I just submitted this code in order for you 
to know how the plot was created.  

Trains PPO, A2C, REINFORCE, and DQN TN+ER across 5 seeds for 100,000 steps
and saves `results_comparison.png`.

```bash
python for_comparison_plot.py
```

> **Note:** The for_comparison_plot takes significant time to run,
> as it trains four algorithms across five seeds with 100.000 steps each 
