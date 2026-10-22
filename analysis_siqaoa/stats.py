"""
stats.py -- the statistics behind every number quoted in the document.

Everything here is paired: the benchmark solves the *same* instance at the
*same* depth with every method, so siQAOA and a rule are compared instance by
instance and the spread across instances -- which is large, because a random
3-regular graph at n = 10 and one at n = 16 are different problems -- never
enters the comparison.  Unpaired means and medians are reported too, but the
claims rest on the paired numbers.

No SciPy.  The machine this runs on does not have it, and the four tests used
here are short enough to write out:

    sign_test         exact two-sided binomial, ties dropped (math.comb)
    wilcoxon          signed-rank, normal approximation with tie and
                      continuity correction; n is in the hundreds here, where
                      the approximation is accurate to the third decimal
    bootstrap_ci      percentile interval, resampling instances
    cliffs_delta      the probability that siQAOA beats a rule on a random
                      instance, minus the reverse; a rank effect size that
                      does not care how ar is scaled

Every function returns plain floats and dicts so the results can be written to
JSON and read back by the document writer -- no number in the .tex file is
typed by hand.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

__all__ = ["Paired", "paired", "sign_test", "wilcoxon", "bootstrap_ci",
           "cliffs_delta", "ratio_summary", "normal_cdf", "fmt_p", "describe"]


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def fmt_p(p: float, log10p: float | None = None) -> str:
    """A p-value as it should appear in text, log form when it underflows."""
    if log10p is not None and np.isfinite(log10p) and log10p < -4:
        return rf"$p < 10^{{{int(math.floor(log10p)) + 1}}}$"
    if p is None or not np.isfinite(p):
        return "n/a"
    if p <= 0.0:
        return r"$p < 10^{-300}$"
    if p < 1e-4:
        e = int(math.floor(math.log10(p)))
        return rf"$p < 10^{{{e + 1}}}$"
    return rf"$p = {p:.4f}$"


# --------------------------------------------------------------------- tests
def _log2_int(x: int) -> float:
    """log2 of an arbitrary-precision integer, without going through a float."""
    b = x.bit_length()
    if b <= 1023:
        return math.log2(x)
    shift = b - 53
    return shift + math.log2(x >> shift)


def sign_test(wins: int, losses: int) -> tuple:
    """Exact two-sided binomial test of ``wins`` out of ``wins + losses``.

    Returns ``(p, log10 p)``.  With 1440 paired instances a decisive result has
    a p-value around $10^{-400}$, far below the smallest float, so the tail is
    summed in exact integer arithmetic and the division is done in logs; the
    float p underflows to 0.0 and the log is what should be quoted.
    """
    n = wins + losses
    if n == 0:
        return float("nan"), float("nan")
    k = min(wins, losses)
    num = 2 * sum(math.comb(n, i) for i in range(0, k + 1))
    if num <= 0:
        return 0.0, float("-inf")
    log10p = (_log2_int(num) - n) * math.log10(2.0)
    if log10p >= 0.0:
        return 1.0, 0.0
    return (10.0 ** log10p if log10p > -300 else 0.0), log10p


def wilcoxon(d: np.ndarray) -> tuple:
    """Signed-rank statistic and two-sided p (normal approximation).

    Returns ``(W, p, n_effective)``.  Zero differences are dropped, as in the
    standard Wilcoxon procedure; ties share mid-ranks and the variance carries
    the usual tie correction.
    """
    d = np.asarray(d, float)
    d = d[np.isfinite(d) & (d != 0.0)]
    n = d.size
    if n < 6:
        return float("nan"), float("nan"), n
    a = np.abs(d)
    order = np.argsort(a, kind="mergesort")
    a_sorted = a[order]
    ranks = np.empty(n, float)
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and a_sorted[j + 1] == a_sorted[i]:
            j += 1
        r = 0.5 * (i + j) + 1.0
        ranks[i:j + 1] = r
        t = j - i + 1
        if t > 1:
            tie_term += t ** 3 - t
        i = j + 1
    signed = np.empty(n, float)
    signed[order] = ranks
    w_plus = float(signed[d > 0].sum())
    w_minus = float(signed[d < 0].sum())
    w = min(w_plus, w_minus)
    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    if var <= 0:
        return w, float("nan"), n
    z = (w - mu + 0.5) / math.sqrt(var)
    return w, min(1.0, 2.0 * normal_cdf(z)), n


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """P(x > y) - P(x < y), computed by ranking rather than by an O(n^2) sweep."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return float("nan")
    ys = np.sort(y)
    gt = np.searchsorted(ys, x, side="left").sum()     # y strictly below x
    ge = np.searchsorted(ys, x, side="right").sum()    # y <= x
    lt = x.size * y.size - ge                          # y strictly above x
    return float((gt - lt) / (x.size * y.size))


def bootstrap_ci(x, stat=np.mean, n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 20260922) -> tuple:
    """Percentile confidence interval of ``stat`` over ``x``."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    vals = stat(x[idx], axis=1)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def geometric_mean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if x.size else float("nan")


# ------------------------------------------------------------------ summaries
@dataclass
class Paired:
    """siQAOA against one baseline, on the instances both solved."""

    baseline: str
    metric: str
    n_pairs: int
    mean_a: float          # siQAOA
    mean_b: float          # baseline
    median_a: float
    median_b: float
    mean_diff: float       # a - b
    diff_lo: float
    diff_hi: float
    median_diff: float
    median_diff_lo: float
    median_diff_hi: float
    wins: int              # siQAOA strictly better
    losses: int
    ties: int
    win_rate: float        # wins / n_pairs
    sign_p: float
    sign_log10p: float     # the same test in logs; sign_p underflows past ~10^-308
    wilcoxon_p: float
    delta: float           # Cliff's delta, paired samples
    ratio_median: float    # median of b / a  (>1 means siQAOA is cheaper/faster)
    ratio_lo: float
    ratio_hi: float
    ratio_geom: float

    def as_dict(self):
        return asdict(self)


def paired(a, b, baseline: str, metric: str, higher_is_better: bool = True,
           n_boot: int = 10000, seed: int = 20260922) -> Paired:
    """Compare siQAOA (``a``) against one baseline (``b``), element by element.

    ``higher_is_better`` flips only what counts as a win and how the ratio is
    formed, so ``ratio_median`` always reads "how many times worse the baseline
    is": for ar it is a/b flipped to b-side deficit, for runtimes it is b/a.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = a.size
    d = a - b
    wins = int((d > 0).sum()) if higher_is_better else int((d < 0).sum())
    losses = int((d < 0).sum()) if higher_is_better else int((d > 0).sum())
    ties = int((d == 0).sum())
    lo, hi = bootstrap_ci(d, np.mean, n_boot=n_boot, seed=seed)
    mlo, mhi = bootstrap_ci(d, np.median, n_boot=n_boot, seed=seed + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (b / a) if not higher_is_better else np.where(a > 0, b / a, np.nan)
    rlo, rhi = bootstrap_ci(ratio, np.median, n_boot=n_boot, seed=seed + 2)
    _, wp, _ = wilcoxon(d)
    sp, slp = sign_test(wins, losses)
    return Paired(
        baseline=baseline, metric=metric, n_pairs=n,
        mean_a=float(np.mean(a)), mean_b=float(np.mean(b)),
        median_a=float(np.median(a)), median_b=float(np.median(b)),
        mean_diff=float(np.mean(d)), diff_lo=lo, diff_hi=hi,
        median_diff=float(np.median(d)), median_diff_lo=mlo, median_diff_hi=mhi,
        wins=wins, losses=losses, ties=ties,
        win_rate=float(wins / n) if n else float("nan"),
        sign_p=sp, sign_log10p=slp, wilcoxon_p=wp,
        delta=cliffs_delta(a, b),
        ratio_median=float(np.nanmedian(ratio)), ratio_lo=rlo, ratio_hi=rhi,
        ratio_geom=geometric_mean(ratio))


def ratio_summary(num, den, n_boot: int = 10000, seed: int = 20260922) -> dict:
    """Median and geometric mean of ``num/den`` over the paired entries."""
    num = np.asarray(num, float)
    den = np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den) & (den > 0)
    r = num[ok] / den[ok]
    lo, hi = bootstrap_ci(r, np.median, n_boot=n_boot, seed=seed)
    return dict(n=int(r.size), median=float(np.median(r)) if r.size else float("nan"),
                lo=lo, hi=hi, geom=geometric_mean(r),
                q25=float(np.percentile(r, 25)) if r.size else float("nan"),
                q75=float(np.percentile(r, 75)) if r.size else float("nan"),
                frac_gt1=float((r > 1).mean()) if r.size else float("nan"))


def describe(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return dict(n=0, mean=float("nan"), std=float("nan"), median=float("nan"),
                    q25=float("nan"), q75=float("nan"), min=float("nan"),
                    max=float("nan"))
    return dict(n=int(x.size), mean=float(x.mean()), std=float(x.std(ddof=1)),
                median=float(np.median(x)),
                q25=float(np.percentile(x, 25)), q75=float(np.percentile(x, 75)),
                min=float(x.min()), max=float(x.max()))
