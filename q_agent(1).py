"""Tabular Q-learning, SARSA and Q(lambda) agents for the restaurant simulator (V4, 2-11 PM). """

import argparse
import random
import statistics
from collections import defaultdict

from restaurant_sim_V4 import RestaurantEnv, DISCOUNTS

# SETTINGS

HOLD_STEPS = 3          # one decision every 3 sim steps = 15 minutes
ALPHA = 0.1             # learning rate: how far each update moves a score (when ALPHA_MODE = "fixed")
ALPHA_MODE = "fixed"    # "fixed" (used for the report) or "visits": rate = 1/n for the n-th visit to a (state, action), floor ALPHA_MIN,
ALPHA_MIN = 0.01        #  as in Rana & Oliveira; averages out noisy rewards instead of chasing them
GAMMA = 0.95            # how much future reward counts
LAMBDA = 0.8            # Q(lambda): how far credit flows back to earlier decisions
EPS_START, EPS_END = 1.0, 0.05

N_ACTIONS = len(DISCOUNTS)
LABELS = RestaurantEnv.OBSERVATION_LABELS
I_TIME = LABELS.index("time")
I_WAIT = LABELS.index("recent_wait")
I_QUEUE = LABELS.index("kitchen_queue")
I_DISC = LABELS.index("discount_level")


# STATE: turn 25 continuous values into a few buckets

def bucket(value, cutoffs):
    """Return how many cutoffs the value has passed (0, 1, 2, ...)."""
    return sum(value >= c for c in cutoffs)


def discretize(obs):
    # 2-4 PM quiet, 4-6 PM build-up, 6-8 PM peak, 8-9:30 PM taper, 9:30-11 PM late
    time_of_day = bucket(obs[I_TIME], (0.222, 0.444, 0.667, 0.833))
    queue = bucket(obs[I_QUEUE] * 180, (1, 8))                        # orders waiting for a cook: none, some, many
    wait = bucket(obs[I_WAIT] * 120, (24, 30))                        # recent customer wait in minutes: short, medium, long
    discount = round(obs[I_DISC] * (N_ACTIONS - 1))                   # current discount level 0-3
    return (time_of_day, queue, wait, discount)                       # 5 x 3 x 3 x 4 = 180 states


# ONE DECISION = HOLD THE DISCOUNT FOR HOLD_STEPS SIM STEPS
def decide(env, action):
    total, done, obs = 0.0, False, None
    for _ in range(HOLD_STEPS):
        obs, reward, done, _, _ = env.step(action)
        total += reward
        if done:
            break
    return obs, total, done


# AGENT
class TabularAgent:
    def __init__(self, method="q", seed=0):
        self.method = method                                 # "q", "sarsa" or "qlambda"
        self.Q = defaultdict(lambda: [0.0] * N_ACTIONS)      # the score table
        self.rng = random.Random(seed)
        self.epsilon = EPS_START
        self.traces = {}                                     
        self.visits = defaultdict(int)                       # how often each (state, action) was updated

    def alpha(self, s, a):
        if ALPHA_MODE == "fixed":
            return ALPHA
        return max(ALPHA_MIN, 1.0 / self.visits[(s, a)])

    def best(self, state):
        scores = self.Q[state]
        return scores.index(max(scores))

    def act(self, state, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(N_ACTIONS)             # try something random
        return self.best(state)                              # use the best-known discount

    def start_day(self):
        self.traces = {}

    def update(self, s, a, r, s_next, a_next, done):
        self.visits[(s, a)] += 1
        if self.method == "sarsa":
            target = r if done else r + GAMMA * self.Q[s_next][a_next]
            self.Q[s][a] += self.alpha(s, a) * (target - self.Q[s][a])
            return

        target = r if done else r + GAMMA * max(self.Q[s_next])
        delta = target - self.Q[s][a]

        if self.method == "q":                               # one-step Q-learning: only this decision is updated
            self.Q[s][a] += self.alpha(s, a) * delta
            return

        # each weighted by how recently it was made (its trace).
        self.traces[(s, a)] = 1.0
        for (ts, ta), e in self.traces.items():
            self.Q[ts][ta] += self.alpha(ts, ta) * delta * e
        if not done and a_next == self.best(s_next):
            self.traces = {k: e * GAMMA * LAMBDA for k, e in self.traces.items() if e * GAMMA * LAMBDA > 0.01}
        else:
            self.traces = {}                              


def train(method, days, seed=0):
    agent = TabularAgent(method, seed)
    env = RestaurantEnv(seed=seed)
    history = []
    for day in range(days):
        # Explore a lot at first, then less and less.
        agent.epsilon = max(EPS_END, EPS_START - (EPS_START - EPS_END) * day / (0.8 * days))
        agent.start_day()
        obs, _ = env.reset(seed=seed * 1_000_000 + day)
        s = discretize(obs)
        a = agent.act(s)
        done, day_reward = False, 0.0
        while not done:
            obs, r, done = decide(env, a)
            s_next = discretize(obs)
            a_next = agent.act(s_next)
            agent.update(s, a, r, s_next, a_next, done)
            s, a = s_next, a_next
            day_reward += r
        history.append(day_reward)
    return agent, history


def greedy_policy(agent):
    return lambda obs: agent.act(discretize(obs), explore=False)


# EVALUATION: the same unseen test days for every policy

def evaluate(policy, days=50, seed=100_000):
    """Return one row of results per test day (day i always uses seed + i)."""
    env = RestaurantEnv(seed=seed)
    rows = []
    for day in range(days):
        obs, _ = env.reset(seed=seed + day)
        done, total, actions = False, 0.0, []
        while not done:
            a = policy(obs)
            actions.append(a)
            obs, r, done = decide(env, a)
            total += r
        s = env.restaurant.stats
        rows.append({
            "reward": total,
            "profit": s.profit,
            "walkout_pct": 100 * (s.left_seat + s.left_food) / max(1, s.arrived),
            "wait": s.average_customer_wait,
            "rating": s.average_satisfaction,
            "avg_discount_pct": 100 * statistics.mean(DISCOUNTS[x] for x in actions),
        })
    return rows


def summarize(rows):
    return {k: (statistics.mean(r[k] for r in rows), statistics.pstdev(r[k] for r in rows)) for k in rows[0]}


BASELINES = {
    "Never discount": lambda o: 0,
    "Always 20%": lambda o: 2,
    "Rule: 25% when 8+ orders wait": lambda o: 3 if o[I_QUEUE] * 180 >= 8 else 0,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=3000)
    args = parser.parse_args()

    policies = dict(BASELINES)
    for method, name in (("q", "Q-learning"), ("sarsa", "SARSA"), ("qlambda", "Q(lambda)")):
        agent, history = train(method, args.days)
        first, last = statistics.mean(history[:100]), statistics.mean(history[-100:])
        print(f"{name:10s} trained {args.days} days | avg reward first 100 days {first:7.0f} -> last 100 {last:7.0f}"
              f" | states visited {len(agent.Q)}")
        policies[name + " agent"] = greedy_policy(agent)

    print(f"\n{'Policy':28s} {'Reward':>15s} {'Profit $':>12s} {'Walkout %':>10s} {'Wait min':>9s} {'Rating':>7s} {'Avg disc %':>10s}")
    for name, policy in policies.items():
        m = summarize(evaluate(policy))
        print(f"{name:28s} {m['reward'][0]:8.0f} ±{m['reward'][1]:5.0f} {m['profit'][0]:6.0f} ±{m['profit'][1]:4.0f}"
              f" {m['walkout_pct'][0]:10.1f} {m['wait'][0]:9.1f} {m['rating'][0]:7.2f} {m['avg_discount_pct'][0]:10.1f}")


if __name__ == "__main__":
    main()
