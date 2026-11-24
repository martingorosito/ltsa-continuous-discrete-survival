"""Generate synthetic (toy) cohorts to run the code without the original study data.

The study data cannot be shared. This script creates two artificial cohorts with the same
*structure* as the analysis files, but with generic variable names, generic codes and randomly
chosen associations:

- Cohort 1: 26 predictors; cohort 2: 27 predictors (most of them shared).
- `CatVar_1` is a four-level exposure group (1-4, labelled C1-C4; C1 is the reference group).
- Two outcomes, as for the two definitions of the event in the paper: (`Time_A`, `Event_A`) and a
  stricter, rarer version (`Time_B`, `Event_B`). Every B event is preceded by an A event. Times are
  in months.
- Event times follow a proportional hazards model with a Weibull baseline hazard; the linear
  predictor combines the exposure group and randomly weighted predictors. Follow-up ends at an
  administrative censoring time or at random drop-out.

Nothing in these data reflects the original variables, their coding or the study population, and
results obtained with them will not match the paper.

Usage (from the repository root):
    python src/generate_toy_data.py                 # 5000 rows per cohort -> data/cohort1.csv, data/cohort2.csv
    python src/generate_toy_data.py --n 8000 --seed 1
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PREDICTORS = {
    1: ([f'NumVar_{i}' for i in range(1, 5)] + [f'BinVar_{i}' for i in range(1, 7)]
        + [f'OrdVar_{i}' for i in range(1, 16)] + ['CatVar_1']),
    2: ([f'NumVar_{i}' for i in range(1, 6)] + [f'BinVar_{i}' for i in range(1, 6)]
        + [f'OrdVar_{i}' for i in range(1, 15)] + ['OrdVar_16', 'OrdVar_17'] + ['CatVar_1']),
}
GROUP_PROBS = [0.55, 0.20, 0.08, 0.17]       # exposure groups C1-C4
COHORTS = {  # event rates (A, B), administrative follow-up range (months), exposure log-hazard ratios C2-C4
    1: dict(rates=(0.18, 0.07), follow_up=(90, 170), group_effects=[0.35, 0.10, 0.45]),
    2: dict(rates=(0.13, 0.05), follow_up=(80, 165), group_effects=[0.40, 0.15, 0.60]),
}
MISSING_RATE = 0.02


def _feature_spec(rng):
    names = sorted(set(PREDICTORS[1]) | set(PREDICTORS[2]) - {'CatVar_1'})
    spec = {}
    for name in names:
        if name.startswith('NumVar'):
            s = dict(kind='num', scale=rng.uniform(1, 10), loc=rng.uniform(5, 40))
        elif name.startswith('BinVar'):
            s = dict(kind='bin', prevalence=rng.uniform(0.1, 0.5))
        else:
            n_levels = int(rng.integers(3, 6))
            s = dict(kind='ord', probs=rng.dirichlet(np.full(n_levels, 3.0)))
        s['loadings'] = rng.uniform(-0.45, 0.45, size=2)
        s['beta'] = rng.normal(0, 0.2) if rng.random() < 0.6 else 0.0
        spec[name] = s
    return spec


def _calibrate(fun, target, lo, hi, log=True):
    """Bisection on a monotone increasing function so that fun(x) is close to target."""
    for _ in range(100):
        mid = np.sqrt(lo * hi) if log else (lo + hi) / 2
        lo, hi = (mid, hi) if fun(mid) < target else (lo, mid)
    return mid


def _cohort(cohort, n, spec, rng):
    cfg = COHORTS[cohort]
    group = rng.choice(4, size=n, p=GROUP_PROBS)
    latent = np.column_stack([np.isin(group, [1, 3]) + rng.standard_normal(n),
                              np.isin(group, [2, 3]) + rng.standard_normal(n)]).astype(float)
    latent = (latent - latent.mean(axis=0)) / latent.std(axis=0)

    data, lp = {}, np.zeros(n)
    for name in [p for p in PREDICTORS[cohort] if p != 'CatVar_1']:
        s = spec[name]
        a, b = s['loadings']
        score = latent @ s['loadings'] + np.sqrt(1 - a**2 - b**2) * rng.standard_normal(n) + rng.normal(0, 0.1)
        if s['kind'] == 'num':
            values = (s['loc'] + s['scale'] * score).round(1)
        elif s['kind'] == 'ord':
            values = np.searchsorted(np.quantile(score, np.cumsum(s['probs'])[:-1]), score).astype(float)
        else:
            values = (score > np.quantile(score, 1 - s['prevalence'])).astype(float)
        data[name] = values
        lp += s['beta'] * (values - values.mean()) / (values.std() + 1e-9)
    data['CatVar_1'] = group + 1
    lp += np.r_[0, cfg['group_effects']][group]

    censor = np.minimum(rng.uniform(*cfg['follow_up'], size=n), rng.exponential(1500, size=n))
    u = rng.random(n)
    shape = 1.2

    # Outcome A: Weibull event times, scale tuned to the target event rate
    t_a_of = lambda lam: (-np.log(u) / (lam * np.exp(lp))) ** (1 / shape)
    lam = _calibrate(lambda l: np.mean(t_a_of(l) <= censor), cfg['rates'][0], 1e-12, 1.0)
    t_a = t_a_of(lam)
    event_a = t_a <= censor

    # Outcome B: a subset of the A events, some time later, more likely at higher risk
    delay = rng.exponential(18, size=n)
    v = rng.random(n)
    prob_b = lambda c: 1 / (1 + np.exp(-(c + 0.5 * lp)))
    c = _calibrate(lambda c: np.mean(event_a & (v < prob_b(c)) & (t_a + delay <= censor)),
                   cfg['rates'][1], -10.0, 10.0, log=False)
    event_b = event_a & (v < prob_b(c)) & (t_a + delay <= censor)
    t_b = np.where(event_b, t_a + delay, censor)

    df = pd.DataFrame(data)
    for col in df.columns:
        if col != 'CatVar_1':
            df.loc[rng.random(n) < MISSING_RATE, col] = np.nan
    df['Event_A'] = event_a.astype(int)
    df['Time_A'] = np.maximum(1, np.ceil(np.where(event_a, t_a, censor))).astype(int)
    df['Event_B'] = event_b.astype(int)
    df['Time_B'] = np.maximum(1, np.ceil(t_b)).astype(int)
    return df


def generate(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    spec = _feature_spec(rng)
    return {c: _cohort(c, n, spec, rng) for c in COHORTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--n', type=int, default=5000, help='rows per cohort (default 5000)')
    parser.add_argument('--seed', type=int, default=0, help='random seed (default 0)')
    parser.add_argument('--out', default=str(ROOT / 'data'), help='output folder')
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for cohort, df in generate(args.n, args.seed).items():
        path = out / f'cohort{cohort}.csv'
        df.to_csv(path, sep=';', index=False)
        print(f'Cohort {cohort}: {len(df)} rows, {len(PREDICTORS[cohort])} predictors, '
              f'outcome A {df["Event_A"].mean():.1%}, outcome B {df["Event_B"].mean():.1%}, '
              f'mean follow-up {df["Time_A"].mean() / 12:.1f} years -> {path}')


if __name__ == '__main__':
    main()
