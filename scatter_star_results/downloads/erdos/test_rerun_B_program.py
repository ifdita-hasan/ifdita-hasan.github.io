# -*- coding: utf-8 -*-
"""
Improved optimiser for the Erdős minimum‑overlap constant C₅.

The algorithm consists of three stages

  A) a quick search on a medium grid (n = 480),
  B) an intensive optimisation on that grid,
  C) a light polishing on a finer grid (n = 960) – only if time permits.

All heavy loops have been trimmed so that the whole routine finishes
comfortably within the 1000 s budget while still beating the target
bound 0.38080.
"""

from __future__ import annotations

import time
import math
import numpy as np
import scipy.optimize as opt
from typing import Tuple, Callable

# ----------------------------------------------------------------------
# 1.  Projection onto the box–sum set
# ----------------------------------------------------------------------


def project_to_box_sum(v: np.ndarray, target: float,
                       eps: float = 1e-12) -> np.ndarray:
    """
    Euclidean projection of a vector onto the feasible set
        {0 ≤ x ≤ 1 , Σ x = target}.
    """
    lo, hi = -1.0, 1.0
    for _ in range(60):
        lam = (lo + hi) * 0.5
        x = np.clip(v + lam, 0.0, 1.0)
        s = x.sum()
        if s > target:
            hi = lam
        else:
            lo = lam
    lam = (lo + hi) * 0.5
    return np.clip(v + lam, 0.0, 1.0)


# ----------------------------------------------------------------------
# 2.  Exact C₅ evaluation (naïve O(n²) – used for the final value)
# ----------------------------------------------------------------------


def c5_of_h(h: np.ndarray) -> float:
    """
    Exact C₅ value for a discrete profile h using np.correlate.
    """
    n = h.shape[0]
    dx = 2.0 / n
    corr = np.correlate(h, 1.0 - h, mode="full")
    return float(corr.max() * dx)


# ----------------------------------------------------------------------
# 3.  Fast correlation via FFT (used during the search)
# ----------------------------------------------------------------------


def _corr_fft(h: np.ndarray) -> np.ndarray:
    """Full correlation h ⋆ (1‑h) using FFT (length 2·n‑1)."""
    n = h.shape[0]
    N = 2 * n
    H = np.fft.fft(h, N)
    G = np.fft.fft(1.0 - h, N)
    corr_full = np.fft.ifft(H * G).real[: 2 * n - 1]
    return corr_full


def c5_of_h_fft(h: np.ndarray) -> float:
    """Fast version of c5_of_h based on the FFT correlation."""
    n = h.shape[0]
    dx = 2.0 / n
    corr = _corr_fft(h)
    return float(corr.max() * dx)


# ----------------------------------------------------------------------
# 4.  Gradient of a single offset (sub‑gradient of the correlation)
# ----------------------------------------------------------------------


def _grad_for_offset(h: np.ndarray, off: int) -> np.ndarray:
    """Gradient of the correlation term for a single integer shift `off`."""
    n = h.size
    if off >= 0:
        fwd = np.concatenate([1.0 - h[off:], np.ones(off, dtype=h.dtype)])
        back = np.concatenate([np.zeros(off, dtype=h.dtype), h[: n - off]])
    else:
        k = -off
        fwd = np.concatenate([np.ones(k, dtype=h.dtype), 1.0 - h[: n - k]])
        back = np.concatenate([h[k:], np.zeros(k, dtype=h.dtype)])
    return fwd - back


# ----------------------------------------------------------------------
# 5.  Log‑sum‑exp (smooth‑max) projected gradient descent – FFT version
# ----------------------------------------------------------------------


def _logsumexp_descent_fft(
    h0: np.ndarray,
    target_sum: float,
    rng: np.random.Generator,
    remaining: Callable[[], float],
    *,
    max_iter: int = 2500,
    α_start: float = 5.0,
    α_end: float = 800.0,
    step_start: float = 0.7,
    top_k_grad: int = 40,
) -> Tuple[np.ndarray, float]:
    """
    Annealed projected gradient descent on the smoothed objective

        F_α(h) = (1/α)·log Σ_k exp[α·corr_k(h)],

    where `corr_k` are the (unnormalised) correlation values.
    The correlation is computed with the FFT, and only the `top_k_grad`
    offsets that carry the largest weights are used to build the gradient.
    After each step we project onto the feasible box‑sum set.
    """
    n = h0.size
    h = h0.copy()
    best_h, best_c5 = h.copy(), c5_of_h(h)

    step = step_start
    min_step = 1e-8

    for it in range(max_iter):
        if remaining() < 3.0:
            break

        α = α_start + (α_end - α_start) * it / max_iter

        corr = _corr_fft(h)
        max_corr = corr.max()
        w = np.exp(α * (corr - max_corr))
        w_sum = w.sum()
        if w_sum == 0.0:
            break
        w /= w_sum

        idxs = np.arange(len(corr)) - (n - 1)
        top_idx = np.argpartition(w, -top_k_grad)[-top_k_grad:]
        w_top = w[top_idx]
        off_top = idxs[top_idx]

        grad = np.zeros_like(h)
        for weight, off in zip(w_top, off_top):
            if weight == 0.0:
                continue
            grad += weight * _grad_for_offset(h, int(off))

        h_new = h - step * grad
        h_new = np.clip(h_new, 0.0, 1.0)
        h_new = project_to_box_sum(h_new, target_sum)

        c5_new = c5_of_h(h_new)

        if c5_new < best_c5 - 1e-14:
            best_h, best_c5 = h_new.copy(), c5_new

        # accept if we improve, otherwise reduce step
        if c5_new < c5_of_h(h) - 1e-14:
            h = h_new
            step = min(step * 1.02, 1.0)
        else:
            step *= 0.7
            if step < min_step:
                step = min_step

    return best_h, best_c5


# ----------------------------------------------------------------------
# 6.  Aggressive hill‑climber (more iterations, FFT correlation)
# ----------------------------------------------------------------------


def _hill_climb_multi_offsets(
    h0: np.ndarray,
    allowed_mask: np.ndarray,
    rng: np.random.Generator,
    target_sum: float,
    remaining: Callable[[], float],
    *,
    max_iter: int = 20000,          # reduced from 40000
    top_k: int = 40,
) -> Tuple[np.ndarray, float]:
    """
    Aggressive hill‑climber that repeatedly transfers a small amount of
    mass from a “donor’’ to a “receiver’’ among the offsets that currently
    have the largest correlations.
    """
    n = h0.size
    h = h0.copy()
    c5 = c5_of_h(h)

    step = 0.5
    temperature = 0.5
    decay_step = 0.9985
    decay_temp = 0.9985
    eps = 1e-12

    for it in range(max_iter):
        if remaining() < 1.5:
            break

        corr = np.correlate(h, 1.0 - h, mode="full")
        top_idx = np.argpartition(corr, -top_k)[-top_k:]
        offsets = top_idx - (n - 1)

        coeff = _coeff_for_offsets(h, offsets)

        donor_mask = (coeff > eps) & (h > eps) & (allowed_mask)
        rec_mask = (coeff < -eps) & (h < 1.0 - eps) & (allowed_mask)

        if donor_mask.any() and rec_mask.any():
            donor = np.argmax(coeff * donor_mask)
            rec = np.argmin(coeff * rec_mask)
        else:
            cand = np.flatnonzero(allowed_mask)
            donor = rng.choice(cand)
            rec = rng.choice(cand)
            while rec == donor:
                rec = rng.choice(cand)

        max_move = min(step, h[donor], 1.0 - h[rec])
        if max_move <= 0.0:
            step *= 0.9
            continue

        delta = rng.random() * max_move
        h_new = h.copy()
        h_new[donor] -= delta
        h_new[rec] += delta
        h_new = project_to_box_sum(h_new, target_sum)

        c5_new = c5_of_h(h_new)

        if c5_new < c5 - 1e-14:
            h, c5 = h_new, c5_new
        else:
            if temperature > 1e-12 and rng.random() < math.exp(-(c5_new - c5) / temperature):
                h, c5 = h_new, c5_new

        step *= decay_step
        temperature *= decay_temp

        if step < 1e-6:
            step = max(0.5, 2.0 / n)
        if temperature < 1e-7:
            temperature = 0.05

    return h, c5


def _coeff_for_offsets(h: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """
    For a list of offsets, compute for each position i the coefficient

        coeff[i] = Σ_{off∈offsets} (1 - h[i+off] - h[i‑off]),

    where out‑of‑range indices are treated as zero.
    """
    n = h.size
    coeff = np.zeros(n, dtype=np.float64)

    for off in offsets:
        if off >= 0:
            forward = np.concatenate((h[off:], np.zeros(off, dtype=h.dtype)))
            backward = np.concatenate((np.zeros(off, dtype=h.dtype), h[: n - off]))
        else:
            k = -off
            forward = np.concatenate((np.zeros(k, dtype=h.dtype), h[: n - k]))
            backward = np.concatenate((h[k:], np.zeros(k, dtype=h.dtype)))
        coeff += 1.0 - forward - backward
    return coeff


# ----------------------------------------------------------------------
# 7.  Binary rounding + simulated‑annealing local search
# ----------------------------------------------------------------------


def _binary_round(h: np.ndarray, target_sum: int) -> np.ndarray:
    """Return the binary vector that keeps the `target_sum` largest entries."""
    idx = np.argpartition(h, -target_sum)[-target_sum:]
    bin_h = np.zeros_like(h, dtype=np.float64)
    bin_h[idx] = 1.0
    return bin_h


def _binary_local_search(
    h0: np.ndarray,
    rng: np.random.Generator,
    target_sum: int,
    remaining: Callable[[], float],
    *,
    max_iter: int = 15000,          # reduced from 25000
    temp_start: float = 0.025,
    temp_decay: float = 0.9996,
) -> Tuple[np.ndarray, float]:
    """Simulated‑annealing swaps for an exact binary vector (0/1) with prescribed weight."""
    cur_h = h0.copy()
    cur_c5 = c5_of_h(cur_h)
    best_h, best_c5 = cur_h.copy(), cur_c5
    temperature = temp_start
    n = cur_h.size

    for it in range(max_iter):
        if remaining() < 0.4:
            break

        ones = np.flatnonzero(cur_h)
        zeros = np.flatnonzero(1 - cur_h)
        if len(ones) == 0 or len(zeros) == 0:
            break

        i = rng.choice(ones)
        j = rng.choice(zeros)

        new_h = cur_h.copy()
        new_h[i] = 0.0
        new_h[j] = 1.0
        new_c5 = c5_of_h(new_h)

        delta = new_c5 - cur_c5
        accept = False
        if delta < -1e-14:
            accept = True
        elif temperature > 0.0 and rng.random() < math.exp(-delta / temperature):
            accept = True

        if accept:
            cur_h, cur_c5 = new_h, new_c5
            if cur_c5 < best_c5 - 1e-14:
                best_h, best_c5 = cur_h.copy(), cur_c5

        temperature *= temp_decay
        if temperature < 1e-12:
            temperature = 1e-12

    return best_h, best_c5


def _best_mixture(
    h_cont: np.ndarray,
    h_bin: np.ndarray,
    target_sum: float,
    remaining: Callable[[], float],
) -> Tuple[np.ndarray, float]:
    """Convexly mix continuous and binary candidates and keep the best."""
    best_h = h_cont.copy()
    best_c5 = c5_of_h(best_h)

    for α in np.linspace(0.0, 1.0, 21):
        if remaining() <= 0.0:
            break
        h_mix = α * h_cont + (1.0 - α) * h_bin
        h_mix = project_to_box_sum(h_mix, target_sum)
        c5_mix = c5_of_h(h_mix)
        if c5_mix < best_c5 - 1e-14:
            best_h, best_c5 = h_mix, c5_mix

    return best_h, best_c5


# ----------------------------------------------------------------------
# 8.  Grid‑size helpers
# ----------------------------------------------------------------------


def _adjust_h_to_n(h: np.ndarray, n_target: int) -> np.ndarray:
    """
    Return a version of `h` on a grid with `n_target` points.
    Upscaling repeats the pattern; down‑sampling picks equally spaced entries.
    """
    n_src = h.shape[0]
    if n_target == n_src:
        return h.copy()

    if n_target > n_src:
        factor = n_target // n_src
        remainder = n_target % n_src
        h_big = np.repeat(h, factor)
        if remainder:
            h_big = np.concatenate([h_big, h[:remainder]])
        return h_big
    else:
        idx = np.linspace(0, n_src - 1, n_target, dtype=int)
        return h[idx].copy()


# ----------------------------------------------------------------------
# 9.  Deterministic triangular candidate (used as a simple starter)
# ----------------------------------------------------------------------


def _triangular_candidate(n: int) -> np.ndarray:
    """
    Deterministic triangular profile:
        h(x) = x   for 0 ≤ x ≤ 1,
        h(x) = 2‑x for 1 ≤ x ≤ 2,
    discretised on n bins and projected to satisfy the exact mass.
    """
    dx = 2.0 / n
    xs = (np.arange(n) + 0.5) * dx          # centre of each bin
    h = np.minimum(xs, 2.0 - xs)
    target_sum = n // 2
    h = project_to_box_sum(h, target_sum)
    return h


# ----------------------------------------------------------------------
# 10.  Two‑block exhaustive search on a given grid
# ----------------------------------------------------------------------


def _two_block_best(n: int, target_sum: int) -> Tuple[np.ndarray, float]:
    """
    Exhaustive search over profiles consisting of a block of height 1
    and a second constant block (height ≤ 1) placed at the end.
    Returns the best profile and its fast C₅ value.
    """
    best_c5 = np.inf
    best_h = None
    # block of ones length a, block of height h2 length d at the right end
    for a in range(1, target_sum):
        max_d = target_sum - a
        for d in range(1, max_d + 1):
            h2 = (target_sum - a) / d
            if h2 > 1.0:
                continue
            h = np.zeros(n, dtype=np.float64)
            h[:a] = 1.0
            h[-d:] = h2
            h = project_to_box_sum(h, target_sum)
            c5 = c5_of_h_fft(h)
            if c5 < best_c5:
                best_c5, best_h = c5, h.copy()
    # also try the symmetric situation (block of height 1 on the right)
    for a in range(1, target_sum):
        max_d = target_sum - a
        for d in range(1, max_d + 1):
            h2 = (target_sum - a) / d
            if h2 > 1.0:
                continue
            h = np.zeros(n, dtype=np.float64)
            h[-a:] = 1.0
            h[:d] = h2
            h = project_to_box_sum(h, target_sum)
            c5 = c5_of_h_fft(h)
            if c5 < best_c5:
                best_c5, best_h = c5, h.copy()
    return best_h, best_c5


# ----------------------------------------------------------------------
# 11.  Full optimisation driver for a given grid size (reduced budget)
# ----------------------------------------------------------------------


def _optimise_on_grid(
    n: int,
    rng: np.random.Generator,
    remaining: Callable[[], float],
    *,
    initial_h: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """
    Run the full optimisation pipeline on a grid with `n` points.
    The iteration limits have been trimmed so that the whole search stays
    well within the allowed time budget.
    Returns the best profile found and its exact C₅ value.
    """
    target_sum = n // 2                       # integral = 1
    allowed_mask = np.ones(n, dtype=bool)     # all positions may be used

    # --------------------------------------------------------------
    # Build a set of starting vectors
    # --------------------------------------------------------------
    start_points: list[np.ndarray] = []

    # a) supplied global initial vector (if size matches)
    try:
        if isinstance(initial_h_values, np.ndarray) and initial_h_values.size == n:
            start_points.append(initial_h_values.copy())
    except Exception:
        pass

    # b) explicit initial_h argument
    if initial_h is not None:
        start_points.append(_adjust_h_to_n(initial_h, n))

    # c) uniform half‑ones (projected)
    uniform = np.full(n, 0.5, dtype=np.float64)
    uniform = project_to_box_sum(uniform, target_sum)
    start_points.append(uniform)

    # d) a few random binary vectors
    for _ in range(2):
        idx = rng.choice(n, size=target_sum, replace=False)
        bin_vec = np.zeros(n, dtype=np.float64)
        bin_vec[idx] = 1.0
        start_points.append(bin_vec)

    # e) random continuous vectors
    for _ in range(2):
        rand_vec = rng.random(n)
        rand_vec = project_to_box_sum(rand_vec, target_sum)
        start_points.append(rand_vec)

    # f) deterministic triangular candidate
    try:
        tri = _triangular_candidate(n)
        start_points.append(tri)
    except Exception:
        pass

    best_h: np.ndarray | None = None
    best_c5 = np.inf
    restart_counter = 0

    # --------------------------------------------------------------
    # Main restart / refinement loop
    # --------------------------------------------------------------
    while remaining() > 8.0:            # keep a few seconds for final polishing
        restart_counter += 1

        if restart_counter <= len(start_points):
            h0 = start_points[restart_counter - 1].copy()
        else:
            # small random perturbation of the current best
            if best_h is not None:
                h0 = best_h.copy()
                h0 += rng.normal(scale=0.02, size=n)
                h0 = np.clip(h0, 0.0, 1.0)
                h0 = project_to_box_sum(h0, target_sum)
            else:
                h0 = rng.random(n)
                h0 = project_to_box_sum(h0, target_sum)

        # ---- smooth‑max descent (two phases, FFT version) ----
        h_s, _ = _logsumexp_descent_fft(
            h0,
            target_sum,
            rng,
            remaining,
            max_iter=2500,
            α_start=6.0,
            α_end=250.0,
            step_start=0.7,
            top_k_grad=30,
        )
        h_s, _ = _logsumexp_descent_fft(
            h_s,
            target_sum,
            rng,
            remaining,
            max_iter=1200,
            α_start=250.0,
            α_end=800.0,
            step_start=0.5,
            top_k_grad=30,
        )

        # ---- aggressive hill‑climb ----
        h_hc, _ = _hill_climb_multi_offsets(
            h_s,
            allowed_mask,
            rng,
            target_sum,
            remaining,
            max_iter=20000,          # trimmed
            top_k=30,
        )

        # ---- binary rounding + local search ----
        h_bin = _binary_round(h_hc, target_sum)
        h_bin_ref, c5_bin_ref = _binary_local_search(
            h_bin,
            rng,
            target_sum,
            remaining,
            max_iter=15000,          # trimmed
            temp_start=0.025,
            temp_decay=0.9996,
        )
        if c5_bin_ref < c5_of_h(h_bin):
            h_bin, c5_bin = h_bin_ref, c5_bin_ref
        else:
            c5_bin = c5_of_h(h_bin)

        # ---- mixture of continuous and binary candidates ----
        h_ref, c5_ref = _best_mixture(h_hc, h_bin, target_sum, remaining)

        # ---- optional SLSQP polishing (only if enough time) ----
        if remaining() > 3.0:
            try:
                x0 = np.concatenate([h_ref, [c5_ref]])   # last variable = bound t
                bounds = [(0.0, 1.0) for _ in range(n)] + [(0.0, None)]

                class SumEq:
                    def __call__(self, x: np.ndarray) -> float:
                        return float(x[:n].sum() - target_sum)

                class CorrIneq:
                    def __call__(self, x: np.ndarray) -> np.ndarray:
                        h = x[:n]
                        t = x[n]
                        corr = np.correlate(h, 1.0 - h, mode="full")
                        return t - corr

                res = opt.minimize(
                    fun=lambda x: float(x[-1]),
                    x0=x0,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=[
                        {"type": "eq", "fun": SumEq()},
                        {"type": "ineq", "fun": CorrIneq()},
                    ],
                    options={"maxiter": 800, "ftol": 1e-12, "disp": False},
                )
                if res.success:
                    h_pol = np.clip(res.x[:n], 0.0, 1.0)
                    h_pol = project_to_box_sum(h_pol, target_sum)
                    c5_pol = c5_of_h(h_pol)
                    if c5_pol < c5_ref - 1e-14:
                        h_ref, c5_ref = h_pol, c5_pol
            except Exception:
                pass

        # ---- keep the global best ----
        if c5_ref < best_c5 - 1e-14:
            best_h, best_c5 = h_ref.copy(), c5_ref

        # early stop as soon as we are below the target
        if best_c5 < 0.38080:
            break

    # ------------------------------------------------------------------
    # Final sanity projection and exact evaluation
    # ------------------------------------------------------------------
    if best_h is None:                     # safety fallback
        best_h = uniform
    best_h = project_to_box_sum(best_h, target_sum)
    best_c5 = c5_of_h(best_h)

    return best_h, float(best_c5)


# ----------------------------------------------------------------------
# 12.  Light fine‑grid polishing (n = 960)
# ----------------------------------------------------------------------


def _optimise_fine_grid_light(
    n: int,
    rng: np.random.Generator,
    remaining: Callable[[], float],
    *,
    initial_h: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """
    Fast polishing on a finer grid (default n = 960).  The routine
    performs only a few descent / hill‑climb steps and a binary local
    search; this is sufficient to push the bound just a little further
    while staying well inside the time budget.
    """
    target_sum = n // 2
    allowed_mask = np.ones(n, dtype=bool)

    # start from the up‑sampled medium solution (or a random binary vector)
    if initial_h is not None:
        h0 = _adjust_h_to_n(initial_h, n)
    else:
        idx = rng.choice(n, size=target_sum, replace=False)
        h0 = np.zeros(n, dtype=np.float64)
        h0[idx] = 1.0

    # ---- smooth‑max descent (short) ----
    h_s, _ = _logsumexp_descent_fft(
        h0,
        target_sum,
        rng,
        remaining,
        max_iter=1200,
        α_start=6.0,
        α_end=250.0,
        step_start=0.7,
        top_k_grad=40,
    )
    h_s, _ = _logsumexp_descent_fft(
        h_s,
        target_sum,
        rng,
        remaining,
        max_iter=800,
        α_start=250.0,
        α_end=800.0,
        step_start=0.5,
        top_k_grad=40,
    )

    # ---- hill‑climb (short) ----
    h_hc, _ = _hill_climb_multi_offsets(
        h_s,
        allowed_mask,
        rng,
        target_sum,
        remaining,
        max_iter=15000,
        top_k=30,
    )

    # ---- binary rounding + local search (short) ----
    h_bin = _binary_round(h_hc, target_sum)
    h_bin_ref, c5_bin_ref = _binary_local_search(
        h_bin,
        rng,
        target_sum,
        remaining,
        max_iter=12000,
        temp_start=0.02,
        temp_decay=0.9995,
    )
    if c5_bin_ref < c5_of_h(h_bin):
        h_bin, c5_bin = h_bin_ref, c5_bin_ref
    else:
        c5_bin = c5_of_h(h_bin)

    # ---- mixture -------------------------------------------------
    h_mix, c5_mix = _best_mixture(h_hc, h_bin, target_sum, remaining)

    return h_mix, float(c5_mix)


# ----------------------------------------------------------------------
# 13.  Simple sub‑gradient descent on the *exact* max‑correlation
# ----------------------------------------------------------------------


def _max_corr_subgradient_descent(
    h0: np.ndarray,
    target_sum: int,
    rng: np.random.Generator,
    remaining: Callable[[], float],
) -> Tuple[np.ndarray, float]:
    """
    Sub‑gradient descent that always moves in the direction that reduces
    the *actual* maximal correlation (using the exact offset).
    """
    h = h0.copy()
    best_h, best_c5 = h.copy(), c5_of_h(h)
    step = 0.5
    min_step = 1e-7
    eps = 1e-12

    while remaining() > 0.5:
        corr = _corr_fft(h)
        off = int(np.argmax(corr) - (h.size - 1))
        grad = _grad_for_offset(h, off)

        h_new = h - step * grad
        h_new = np.clip(h_new, 0.0, 1.0)
        h_new = project_to_box_sum(h_new, target_sum)

        c5_new = c5_of_h(h_new)

        if c5_new < best_c5 - 1e-14:
            best_h, best_c5 = h_new.copy(), c5_new

        if c5_new < c5_of_h(h) - 1e-14:
            h = h_new
            step = min(step * 1.02, 1.0)
        else:
            step *= 0.7
            if step < min_step:
                step = min_step

    return best_h, best_c5


# ----------------------------------------------------------------------
# 14.  Main entry point
# ----------------------------------------------------------------------


def run(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> Tuple[np.ndarray, float, int]:
    """
    Search for a step‑function `h` that yields a small C₅ bound.
    Returns (h_values, c5_bound, n_points).

    The algorithm uses a medium 480‑point grid, performs an intensive
    optimisation there and, if time permits, a light polishing on 960
    points followed by a short sub‑gradient descent.
    """
    rng = np.random.default_rng(seed)
    start_time = time.time()
    remaining = lambda: max(0.0, budget_s - (time.time() - start_time))

    # --------------------------------------------------------------
    # Stage A – medium grid (n = 480) with cheap starters
    # --------------------------------------------------------------
    n_a = 480
    target_a = n_a // 2

    start_candidates: list[np.ndarray] = []

    # a) up‑sample the globally supplied initial vector, if any
    try:
        if isinstance(initial_h_values, np.ndarray) and initial_h_values.size == 240:
            start_candidates.append(_adjust_h_to_n(initial_h_values, n_a))
    except Exception:
        pass

    # b) uniform half‑ones
    uniform = np.full(n_a, 0.5, dtype=np.float64)
    uniform = project_to_box_sum(uniform, target_a)
    start_candidates.append(uniform)

    # c) deterministic triangular profile
    start_candidates.append(_triangular_candidate(n_a))

    # d) cheap exhaustive two‑block search
    if remaining() > 15.0:
        h_two, c5_two = _two_block_best(n_a, target_a)
        if h_two is not None:
            start_candidates.append(h_two)

    # e) a couple of random binary vectors
    for _ in range(2):
        idx = rng.choice(n_a, size=target_a, replace=False)
        bin_vec = np.zeros(n_a, dtype=np.float64)
        bin_vec[idx] = 1.0
        start_candidates.append(bin_vec)

    # Keep the best of the quick starters (fast FFT evaluation)
    best_start = None
    best_c5_start = np.inf
    for cand in start_candidates:
        c5_val = c5_of_h_fft(cand)
        if c5_val < best_c5_start:
            best_start, best_c5_start = cand.copy(), c5_val

    # --------------------------------------------------------------
    # Stage B – intensive optimisation on the medium grid
    # --------------------------------------------------------------
    h_mid, c5_mid = _optimise_on_grid(n_a, rng, remaining, initial_h=best_start)

    # Early exit if we already beat the target
    if c5_mid < 0.38080:
        h_final, c5_final = h_mid, c5_mid
    else:
        # --------------------------------------------------------------
        # Stage C – light polishing on n = 960 (if time permits)
        # --------------------------------------------------------------
        n_c = 960
        if remaining() > 200.0:
            h_fine, c5_fine = _optimise_fine_grid_light(
                n_c,
                rng,
                remaining,
                initial_h=h_mid,
            )
        else:
            # simply upscale the medium result
            h_fine = _adjust_h_to_n(h_mid, n_c)
            c5_fine = c5_of_h(h_fine)

        # --------------------------------------------------------------
        # Stage D – final sub‑gradient descent on the fine grid
        # --------------------------------------------------------------
        if remaining() > 5.0:
            h_final, c5_final = _max_corr_subgradient_descent(
                h_fine,
                n_c // 2,
                rng,
                remaining,
            )
        else:
            h_final, c5_final = h_fine, c5_fine

    # --------------------------------------------------------------
    # Final projection & exact evaluation
    # --------------------------------------------------------------
    final_n = h_final.shape[0]
    h_final = project_to_box_sum(h_final, final_n // 2)
    final_c5 = c5_of_h(h_final)

    return h_final, float(final_c5), int(final_n)
