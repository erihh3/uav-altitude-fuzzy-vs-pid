"""Stratified paired bootstrap of the geometric-mean ratio.

- **Geometric-mean ratio.** ρ = exp(mean over paired runs of ln(a/b)). With common random numbers
  every arm runs on the same gust and noise arrays for a given seed, so a per-run ratio compares
  controllers, not luck; ρ = 0.95 means that A's ITAE is 5% lower than B's in the typical run.
- **Stratified paired bootstrap.** The runs are resampled with replacement B times, each cell within
  itself (50 from its own 50), and the statistic is recomputed every time; the spread of the B values
  estimates the uncertainty of ρ. One index table per bootstrap seed serves every arm, contrast,
  metric and cell, so "the same indices for every arm" holds by construction.
- **The statistic** is the mean of the cell means of d = ln a − ln b: every cell weighs the same,
  also in a resample and also when the cells differ in size.
- **Percentile interval.** The quantiles of the B values with NumPy's `method="linear"`: at
  (1 − level)/2 and 1 − (1 − level)/2 for a two-sided interval, at `level` for a one-sided upper
  bound. With B = 10,000 and level 0.975, 125 values lie beyond each end.

NumPy only. Every function checks its input's shape and values and raises ValueError, naming the
argument, on anything else.
"""

from __future__ import annotations

import numbers

import numpy as np

_SIDES = ("two", "upper")


def _positive_values(x, name) -> np.ndarray:
    """`x` as a non-empty 1-D float array of finite values > 0; ValueError otherwise."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name}: expected a non-empty 1-D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name}: expected finite values > 0 (a ratio of logs needs them)")
    return arr


def _cells(cell_index, name="cell_index") -> np.ndarray:
    """`cell_index` as a non-empty 1-D integer array; ValueError otherwise."""
    cells = np.asarray(cell_index)
    if cells.ndim != 1 or cells.size == 0:
        raise ValueError(f"{name}: expected a non-empty 1-D array, got shape {cells.shape}")
    if cells.dtype == bool or not np.issubdtype(cells.dtype, np.integer):
        raise ValueError(f"{name}: expected integer cell codes, got dtype {cells.dtype}")
    return cells


def _whole(value, name, *, minimum) -> int:
    """`value` as an int >= minimum (a bool is not an int here); ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name}: expected an integer >= {minimum}, got {value!r}")
    return int(value)


def geometric_mean_ratio(a, b) -> float:
    """exp(mean(ln a − ln b)) over paired runs: a and b are 1-D, of one length, in the same run order.

    ValueError on a shape mismatch and on a non-finite or non-positive value in either array.
    """
    a = _positive_values(a, "a")
    b = _positive_values(b, "b")
    if a.shape != b.shape:
        raise ValueError(f"a and b: expected paired runs of one length, got {a.shape} and {b.shape}")
    return float(np.exp(np.mean(np.log(a) - np.log(b))))


def stratified_indices(cell_index, *, B, seed) -> np.ndarray:
    """The (B, n) int64 index table of a bootstrap stratified by cell.

    cell_index (n,) holds each run's integer cell code. One `Generator(PCG64(seed))` stream; the cells
    are drawn in ascending code order, each with one `rng.integers(0, n_c, (B, n_c))` call whose
    draws are mapped to that cell's own run positions (ascending). So column j of the table only ever
    holds positions of run j's own cell, and the same seed gives the same table bitwise.
    """
    cells = _cells(cell_index)
    B = _whole(B, "B", minimum=1)
    seed = _whole(seed, "seed", minimum=0)
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = np.empty((B, cells.size), dtype=np.int64)
    for code in np.unique(cells):  # ascending
        own = np.flatnonzero(cells == code)  # (n_c,) this cell's run positions, ascending
        draws = rng.integers(0, own.size, size=(B, own.size))  # (B, n_c) in 0 .. n_c − 1
        idx[:, own] = own[draws]  # (B, n_c) positions of the same cell
    return idx


def _mean_of_cell_means(d, idx, groups) -> np.ndarray:
    """d (n,), idx (B, n), groups: each cell's column positions → (B,) mean over the cells."""
    means = np.stack([d[idx[:, cols]].mean(axis=1) for cols in groups])  # (n_cells, B)
    return means.mean(axis=0)  # (B,): every cell weighs the same


def bootstrap_means(d, idx, cell_index) -> np.ndarray:
    """The statistic on each resample: the mean over the cells of each cell's resampled mean of d.

    d is (n,) or (m, n) (m contrasts or metrics on the same runs), idx the (B, n) table of
    `stratified_indices` and cell_index (n,) the cell codes it was drawn with. Returns (B,) for a
    1-D d and (m, B) for a 2-D d; row i of the latter equals the call on d[i] bitwise. The identity
    table `np.arange(n)[None, :]` gives the statistic on the sample itself. ValueError on a shape
    mismatch, a non-finite d, an index outside 0 .. n − 1, or a column that draws outside its run's
    own cell (a table that isn't stratified by this cell_index).
    """
    d = np.asarray(d, dtype=float)
    if d.ndim not in (1, 2) or d.shape[-1] == 0:
        raise ValueError(f"d: expected shape (n,) or (m, n), got {d.shape}")
    if not np.all(np.isfinite(d)):
        raise ValueError("d: expected finite values")
    n = d.shape[-1]
    cells = _cells(cell_index)
    if cells.shape != (n,):
        raise ValueError(f"cell_index: expected shape ({n},) to match d, got {cells.shape}")
    idx = np.asarray(idx)
    if idx.ndim != 2 or idx.shape[1] != n or idx.shape[0] == 0:
        raise ValueError(f"idx: expected shape (B, {n}), got {idx.shape}")
    if idx.dtype == bool or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError(f"idx: expected integer positions, got dtype {idx.dtype}")
    if idx.min() < 0 or idx.max() >= n:
        raise ValueError(f"idx: expected positions in 0 .. {n - 1}")
    if np.any(cells[idx] != cells[None, :]):  # (B, n) against (1, n)
        raise ValueError("idx: a column draws outside its own cell (not stratified by this cell_index)")
    groups = [np.flatnonzero(cells == code) for code in np.unique(cells)]  # ascending codes
    if d.ndim == 1:
        return _mean_of_cell_means(d, idx, groups)  # (B,)
    return np.stack([_mean_of_cell_means(row, idx, groups) for row in d])  # (m, B)


def percentile_interval(v, *, level, sides="two"):
    """Percentile interval of the bootstrap values v (B,), with `np.quantile(method="linear")`.

    sides="two": (lo, hi), the quantiles at (1 − level)/2 and 1 − (1 − level)/2.
    sides="upper": (None, hi), the quantile at `level` (a one-sided upper bound).
    ValueError on v that isn't 1-D with at least 2 finite values, on level outside (0, 1) and on any
    other `sides`.
    """
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or v.size < 2 or not np.all(np.isfinite(v)):
        raise ValueError(f"v: expected a 1-D array of at least 2 finite values, got shape {v.shape}")
    if isinstance(level, bool) or not isinstance(level, numbers.Real) or not 0.0 < level < 1.0:
        raise ValueError(f"level: expected a number in (0, 1), got {level!r}")
    if sides == "two":
        tail = (1.0 - level) / 2.0
        lo, hi = np.quantile(v, [tail, 1.0 - tail], method="linear")
        return float(lo), float(hi)
    if sides == "upper":
        return None, float(np.quantile(v, level, method="linear"))
    raise ValueError(f"sides: expected one of {_SIDES}, got {sides!r}")
