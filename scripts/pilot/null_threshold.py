"""How often can an unchanged task pass the screening rule by luck?

Rule: parent wins - candidate wins >= m, and candidate wins >= 1, with n runs each.
Reports the worst case over the true success rate.
Run: .venv/bin/python scripts/pilot/null_threshold.py
"""

import numpy as np
from scipy.stats import binom


def null_pass(n, m, candidates, p):
    pmf = binom.pmf(np.arange(n + 1), n, p)
    total = 0.0
    for wins in range(1, n + 1):
        one = sum(pmf[k] for k in range(1, n + 1) if wins - k >= m)
        total += pmf[wins] * (1 - (1 - one) ** candidates)
    return total / pmf[1:].sum()


if __name__ == "__main__":
    grid = np.linspace(0.01, 0.99, 99)
    for n in (4, 8, 16):
        for m in range(1, n // 2 + 1):
            rates = [max(null_pass(n, m, c, p) for p in grid) for c in (1, 2)]
            print(f"n={n:2d} m={m} one candidate {rates[0]:.1%} two candidates {rates[1]:.1%}")
