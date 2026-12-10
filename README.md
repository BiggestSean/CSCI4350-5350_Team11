# Flexible Pricing to Optimize Customer Satisfaction

**Group 11** · CSCI 4350/5350 Introduction to Artificial Intelligence
Bijay Khanal, Sean Reyes, Brandon Smith

A reinforcement learning agent learns when a restaurant should discount its quick-to-prepare
dishes during busy hours, trading a little profit for shorter waits and fewer walkouts. We
compare three tabular methods (Q-learning, SARSA and Q(λ)) against three fixed pricing rules
in a simulated restaurant.

## Files

| File | What it does |
| --- | --- |
| `restaurant_sim_V4.py` | The restaurant simulator and the environment the agent talks to |
| `q_agent(1).py` | The Q-learning, SARSA and Q(λ) agents, training, testing and baselines |
| `experiments.py` | The full experiments behind the final report (many seeds, 500 test days, weight test) |
| `results.txt` | Output of `experiments.py`, the source of every number in the report |

## Requirements

- Python **3.10 or newer** (
- No packages to install: everything uses Python's standard library.
- Any normal laptop works. No GPU is needed.

Check your version with:

```
python3 --version
```

## How to run

Put all three `.py` files in the same folder, open a terminal in that folder, then run one
of the commands below. On Windows, use `python` instead of `python3` if needed.

### 1. One simulated day (simulator only)

```
python3 restaurant_sim_V4.py
```

Prints the restaurant every 5 minutes (arrivals, seated, waiting, kitchen queue, profit) and
a summary at the end. No agent is involved; prices stay at full price.

### 2. Quick agent run (a few minutes)

```
python3 q_agent.py
python3 q_agent.py --days 1000
```

Trains one Q-learning, one SARSA and one Q(λ) agent (3,000 simulated days each by default,
or the number given with `--days`), then tests them and the three baselines on 50 unseen
days. Prints each agent's training progress and a results table.

### 3. Full experiments for the report (about 12 minutes on 2 CPU cores)

```
python3 experiments.py
python3 experiments.py --quick
```

- Trains each method with **5 random seeds × 3,000 days**.
- Tests every policy on the **same 500 unseen days**.
- Compares each agent with *Always 20%* and *Never discount* day by day, with 95% confidence
  intervals.
- Retrains Q-learning with satisfaction weights w = 0, 4, 8, 16 and 32.
- Prints everything and saves it to `results.txt`.
- results go to results.txt and printed tables go to terminal. We have no plots.

The runs use fixed seeds, so `python3 experiments.py` reproduces `results.txt`.

## How it works

**Simulator.** One episode is a restaurant day from 2 PM to 11 PM in 5-minute steps, busiest
from 6 to 8 PM. The restaurant has 100 tables, 20 cooks (one order each at a time) and
27 dishes. The 12 dishes that cook in 15 minutes or less get the discount. Customers have a
favorite food and lean toward cheaper dishes, so a discount shifts some orders to quick
dishes. They give up after waiting 10–40 minutes for a table, and become more likely to leave
the longer their food takes. 15% are vegetarian.

**Agent.** Every 15 simulated minutes the agent sees four things, grouped into levels:
time of day (5), orders waiting for a cook (3), recent customer wait (3) and the current
discount (4). That gives 180 states. It picks a discount of 0, 10, 20 or 25%.

**Reward** for each 15-minute decision:

```
reward = profit − 8 × Σ max(0, 4 − rating) − 25 × walkouts − 5 × discount levels removed
rating = 5 − 3 × (minutes from arrival to food) ÷ 60, kept between 1 and 5 (walkouts = 1)
```

**Learning settings** (top of `q_agent.py`):

| Setting | Value | Meaning |
| --- | --- | --- |
| `ALPHA` | 0.1 | Learning rate: how far each update moves a score |
| `GAMMA` | 0.95 | How much future reward counts (about 5 hours ahead) |
| `LAMBDA` | 0.8 | Q(λ) only: how far credit passes back to earlier decisions |
| `EPS_START`, `EPS_END` | 1.0, 0.05 | Exploration: chance of a random discount, falling during training |
| `HOLD_STEPS` | 3 | One decision every 3 simulator steps (15 minutes) |


## Results

From `results.txt` (500 test days; ± is a 95% confidence interval):

| Policy | Reward per day | Profit per day ($) | Walkout rate (%) |
| --- | --- | --- | --- |
| Never discount | −1,813 ± 46 | 5,972 | 14.2 |
| Always 20% | −2,189 ± 42 | 4,987 | 13.2 |
| Rule: 25% when 8+ orders wait | −1,958 ± 46 | 5,538 | 13.6 |
| Q-learning | −2,021 ± 20 | 5,461 | 13.5 |
| SARSA | −2,031 ± 20 | 5,504 | 13.6 |
| Q(λ) | −1,969 ± 20 | 5,521 | 13.6 |

Every agent beat *Always 20%* in 5 of 5 seeds, and Q(λ) did best. No agent beat
*Never discount*: in this restaurant, 12 of the 27 dishes are already quick, so a discount
cuts walkouts by only about 1 percentage point while costing more than it saves.
