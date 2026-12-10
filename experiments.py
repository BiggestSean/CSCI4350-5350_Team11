"""Final-report experiments.

1. Many-seed comparison: each method trained with 5 different seeds, every policy
   tested on the same 500 unseen days, and each agent compared day-by-day with
   "Always 20%" (paired difference with a 95% confidence interval).
2. Satisfaction-weight sweep: retrain Q-learning with different wait-penalty weights
   and show how its behaviour (discount use, profit, walkouts) changes.
"""

import argparse
import statistics
from multiprocessing import Pool

import restaurant_sim_V4 as SIM
import q_agent as A

METHODS = (("q", "Q-learning"), ("sarsa", "SARSA"), ("qlambda", "Q(lambda)"))
WEIGHTS = (0, 4, 8, 16, 32)          # SATISFACTION_PENALTY values to test (8 = our default)


def ci95(values):
    """Mean and half-width of a 95% confidence interval."""
    m = statistics.mean(values)
    half = 1.96 * statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else 0.0
    return m, half


def train_and_test(job):
    method, seed, train_days, test_days, weight = job
    SIM.SATISFACTION_PENALTY = weight            # each worker process sets its own copy
    agent, history = A.train(method, train_days, seed=seed)
    rows = A.evaluate(A.greedy_policy(agent), days=test_days)
    return job, rows, len(agent.Q), statistics.mean(history[:100]), statistics.mean(history[-100:])


def test_baseline(job):
    name, test_days, weight = job
    SIM.SATISFACTION_PENALTY = weight
    return job, A.evaluate(A.BASELINES[name], days=test_days)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    seeds = (1, 2) if args.quick else (1, 2, 3, 4, 5)
    train_days = 1000 if args.quick else 3000
    test_days = 100 if args.quick else 500
    out = []

    def say(line=""):
        print(line, flush=True)
        out.append(line)

    with Pool() as pool:
        base = dict((job[0], rows) for job, rows in pool.map(
            test_baseline, [(name, test_days, 8.0) for name in A.BASELINES]))
        jobs = [(m, s, train_days, test_days, 8.0) for m, _ in METHODS for s in seeds]
        results = pool.map(train_and_test, jobs)

        say(f"1. POLICY COMPARISON  ({len(seeds)} training seeds x {train_days} days; {test_days} test days; "
            f"mean ± 95% CI)")
        say(f"{'Policy':28s} {'Reward/day':>16s} {'Profit $/day':>16s} {'Walkout %':>12s} {'Wait min':>9s} "
            f"{'Avg disc %':>10s}")
        for name, rows in base.items():
            r, p, w = (ci95([x[k] for x in rows]) for k in ("reward", "profit", "walkout_pct"))
            say(f"{name:28s} {r[0]:8.0f} ± {r[1]:4.0f}   {p[0]:7.0f} ± {p[1]:3.0f}   {w[0]:6.1f} ± {w[1]:3.1f}"
                f" {statistics.mean(x['wait'] for x in rows):9.1f} {statistics.mean(x['avg_discount_pct'] for x in rows):10.1f}")
        by_method = {}
        for (method, seed, *_), rows, n_states, first, last in results:
            by_method.setdefault(method, []).append((seed, rows, n_states, first, last))
        for method, label in METHODS:
            pooled = [x for _, rows, *_ in by_method[method] for x in rows]
            r, p, w = (ci95([x[k] for x in pooled]) for k in ("reward", "profit", "walkout_pct"))
            say(f"{label + ' (all seeds)':28s} {r[0]:8.0f} ± {r[1]:4.0f}   {p[0]:7.0f} ± {p[1]:3.0f}   {w[0]:6.1f} ± {w[1]:3.1f}"
                f" {statistics.mean(x['wait'] for x in pooled):9.1f} {statistics.mean(x['avg_discount_pct'] for x in pooled):10.1f}")

        for ref_name in ("Always 20%", "Never discount"):
          say(f"\n   Paired difference vs {ref_name} (agent minus {ref_name}, same test days; 95% CI)")
          say(f"   {'Agent':12s} {'Seed':>4s} {'Reward diff':>16s} {'Profit diff $':>16s} {'Walkout diff pts':>18s}"
              f" {'States':>7s} {'Train reward first->last 100 days':>36s}")
          ref = base[ref_name]
          for method, label in METHODS:
            seed_means = []
            for seed, rows, n_states, first, last in by_method[method]:
                d = [ci95([a[k] - b[k] for a, b in zip(rows, ref)]) for k in ("reward", "profit", "walkout_pct")]
                seed_means.append(d[0][0])
                say(f"   {label:12s} {seed:4d} {d[0][0]:8.0f} ± {d[0][1]:4.0f}   {d[1][0]:7.0f} ± {d[1][1]:4.0f}"
                    f"   {d[2][0]:8.2f} ± {d[2][1]:4.2f}  {n_states:7d}   {first:12.0f} -> {last:8.0f}")
            better = sum(m > 0 for m in seed_means)
            say(f"   {label:12s} mean over seeds {statistics.mean(seed_means):6.0f}; better than {ref_name} "
                f"in {better} of {len(seed_means)} seeds")

        # ---------- 2. satisfaction-weight sweep ----------
        sweep_seeds = seeds[:2]
        sweep_test = max(100, test_days // 2)
        jobs = [("q", s, train_days, sweep_test, float(w)) for w in WEIGHTS for s in sweep_seeds]
        results = pool.map(train_and_test, jobs)
        say(f"\n2. SATISFACTION-WEIGHT SWEEP  (Q-learning, {len(sweep_seeds)} seeds x {train_days} days; "
            f"{sweep_test} test days; walkout penalty fixed at ${SIM.WALKOUT_PENALTY:.0f})")
        say(f"   {'Weight w':>8s} {'Avg discount %':>15s} {'Profit $/day':>13s} {'Walkout %':>10s} {'Wait min':>9s} {'Rating':>7s}")
        for w in WEIGHTS:
            rows = [x for (m, s, td, tt, ww), rr, *_ in results if ww == w for x in rr]
            say(f"   {w:8.0f} {statistics.mean(x['avg_discount_pct'] for x in rows):15.1f}"
                f" {statistics.mean(x['profit'] for x in rows):13.0f} {statistics.mean(x['walkout_pct'] for x in rows):10.1f}"
                f" {statistics.mean(x['wait'] for x in rows):9.1f} {statistics.mean(x['rating'] for x in rows):7.2f}")

    with open("results.txt", "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
