"""Decision rule: failures first, then direction and size read separately.

For a ratio ρ = A ÷ B with interval [L, U] (for a co-primary contrast, the two-sided 97.5%
stratified paired-bootstrap percentile interval; A is the fuzzy arm, B the PID):

- **Direction:** U < 1 → "a_lower" (A has the lower ITAE); L > 1 → "b_lower"; otherwise
  "not_established".
- **Size**, with δ = 0.05: U < 1 − δ or L > 1 + δ → "exceeds" (practically relevant);
  1 − δ ≤ L and U ≤ 1 + δ → "equivalent" (any difference is within δ); otherwise "undetermined".
- **The eight sentences** are keyed by `KEYS`: the six of an established direction, then
  "no_relevant_difference" and "inconclusive". `SENTENCES` holds their wording, with {a} and {b} for
  the arms, {pct} for δ in % and {interval} for "ρ [L, U]".
- **Failures first.** If the arm with the lower ITAE (by the established direction) also has more
  failed runs, the verdict carries the qualifier "lower ITAE with more failures (k vs j)": k is that
  arm's count, j the other arm's, so it is never an unqualified "better".
- **H2, non-inferiority:** the claim is "not worse by more than δ", so only the upper bound counts:
  the one-sided 95% upper bound of ρ(TSK, Mamdani) must lie below 1 + δ.
- **Clopper–Pearson:** an exact binomial interval for a failure rate, from the beta quantiles; it
  stays honest at 0 failures (0 of 300 gives an upper bound of 1.2%).

Standard library, plus `scipy.stats.beta` inside `clopper_pearson` only.
"""

from __future__ import annotations

import math
import numbers

DELTA = 0.05  # the equivalence margin (an assumption fixed in advance)

# (direction, size) -> key of one of the eight sentences. "not_established" with "exceeds" can't
# occur: exceeds needs U < 1 − δ (so U < 1) or L > 1 + δ (so L > 1).
KEYS = {
    ("a_lower", "exceeds"): "a_lower_exceeds",
    ("a_lower", "equivalent"): "a_lower_equivalent",
    ("a_lower", "undetermined"): "a_lower_undetermined",
    ("b_lower", "exceeds"): "b_lower_exceeds",
    ("b_lower", "equivalent"): "b_lower_equivalent",
    ("b_lower", "undetermined"): "b_lower_undetermined",
    ("not_established", "equivalent"): "no_relevant_difference",
    ("not_established", "undetermined"): "inconclusive",
}

# What may be said in each case; the b_lower rows are the mirror of the a_lower rows.
SENTENCES = {
    "a_lower_exceeds": "{a}: lower held-out ITAE than {b}, by more than {pct}%: {interval}",
    "a_lower_equivalent": "{a}: slightly lower held-out ITAE than {b}, within the ±{pct}% equivalence band: {interval}",
    "a_lower_undetermined": "{a}: lower held-out ITAE than {b}; whether by more than {pct}% is undetermined: {interval}",
    "b_lower_exceeds": "{b}: lower held-out ITAE than {a}, by more than {pct}%: {interval}",
    "b_lower_equivalent": "{b}: slightly lower held-out ITAE than {a}, within the ±{pct}% equivalence band: {interval}",
    "b_lower_undetermined": "{b}: lower held-out ITAE than {a}; whether by more than {pct}% is undetermined: {interval}",
    "no_relevant_difference": "no practically relevant difference at δ = {pct}%: {interval}",
    "inconclusive": "inconclusive at this sample size: {interval}",
}


def _real(value, name) -> float:
    """`value` as a finite float (a bool is not a number here); ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{name}: expected a finite number, got {value!r}")
    return float(value)


def _ratio(value, name) -> float:
    """`value` as a finite float > 0 (a ratio or one of its bounds); ValueError otherwise."""
    x = _real(value, name)
    if x <= 0.0:
        raise ValueError(f"{name}: expected a ratio > 0, got {value!r}")
    return x


def _interval(lo, hi) -> tuple[float, float]:
    lo, hi = _ratio(lo, "lo"), _ratio(hi, "hi")
    if lo > hi:
        raise ValueError(f"lo, hi: expected lo <= hi, got ({lo!r}, {hi!r})")
    return lo, hi


def _delta(delta) -> float:
    d = _real(delta, "delta")
    if not 0.0 <= d < 1.0:
        raise ValueError(f"delta: expected 0 <= delta < 1, got {delta!r}")
    return d


def _count(value, name, *, minimum=0) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name}: expected an integer >= {minimum}, got {value!r}")
    return int(value)


def direction(lo, hi) -> str:
    """The direction axis: "a_lower" if hi < 1; "b_lower" if lo > 1; "not_established" otherwise."""
    lo, hi = _interval(lo, hi)
    if hi < 1.0:
        return "a_lower"
    if lo > 1.0:
        return "b_lower"
    return "not_established"


def size(lo, hi, *, delta=DELTA) -> str:
    """The size axis: "exceeds" if hi < 1 − δ or lo > 1 + δ; "equivalent" if 1 − δ ≤ lo and
    hi ≤ 1 + δ; "undetermined" otherwise. The boundaries are closed, so (0.95, 1.05) is equivalent."""
    lo, hi = _interval(lo, hi)
    d = _delta(delta)
    if hi < 1.0 - d or lo > 1.0 + d:
        return "exceeds"
    if 1.0 - d <= lo and hi <= 1.0 + d:
        return "equivalent"
    return "undetermined"


def verdict(rho, lo, hi, *, n_fail_a, n_fail_b, n, delta=DELTA) -> dict:
    """The reading of one contrast ρ = a ÷ b with interval [lo, hi] over n paired runs.

    Returns {rho, lo, hi, direction, size, key, qualifier, n_fail_a, n_fail_b, n}: key is one of
    `KEYS`' values (its wording in `SENTENCES`); qualifier is "lower ITAE with more failures
    (k vs j)" when the arm with the established lower ITAE also has more failed runs (k its count,
    j the other's), else None. ValueError on a ratio or bound that isn't finite and > 0, lo > hi,
    and failure counts that aren't integers in 0 .. n.
    """
    rho = _ratio(rho, "rho")
    lo, hi = _interval(lo, hi)
    n = _count(n, "n", minimum=1)
    k_a = _count(n_fail_a, "n_fail_a")
    k_b = _count(n_fail_b, "n_fail_b")
    if k_a > n or k_b > n:
        raise ValueError(f"n_fail_a, n_fail_b: expected counts in 0 .. {n}, got {k_a} and {k_b}")
    found_direction = direction(lo, hi)
    found_size = size(lo, hi, delta=delta)
    qualifier = None
    if found_direction == "a_lower" and k_a > k_b:
        qualifier = f"lower ITAE with more failures ({k_a} vs {k_b})"
    elif found_direction == "b_lower" and k_b > k_a:
        qualifier = f"lower ITAE with more failures ({k_b} vs {k_a})"
    return {"rho": rho, "lo": lo, "hi": hi, "direction": found_direction, "size": found_size,
            "key": KEYS[(found_direction, found_size)], "qualifier": qualifier,
            "n_fail_a": k_a, "n_fail_b": k_b, "n": n}


def h2_supported(upper, *, delta=DELTA) -> bool:
    """H2: the one-sided upper bound of ρ(TSK, Mamdani) lies below 1 + δ (strictly)."""
    return _ratio(upper, "upper") < 1.0 + _delta(delta)


def clopper_pearson(k, n, *, level=0.95) -> tuple[float, float]:
    """Exact two-sided interval for a binomial rate, k events in n trials.

    lo = beta.ppf((1 − level)/2, k, n − k + 1), and 0 at k = 0; hi = beta.ppf(1 − (1 − level)/2,
    k + 1, n − k), and 1 at k = n. ValueError unless 0 <= k <= n, n >= 1 and 0 < level < 1.
    """
    from scipy.stats import beta  # the one scipy use in the study

    n = _count(n, "n", minimum=1)
    k = _count(k, "k")
    if k > n:
        raise ValueError(f"k: expected 0 <= k <= n = {n}, got {k}")
    level = _real(level, "level")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level: expected a number in (0, 1), got {level!r}")
    tail = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - tail, k + 1, n - k))
    return lo, hi
