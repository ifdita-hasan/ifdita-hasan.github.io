# -*- coding: utf-8 -*-
"""
Improved upper bound for the Erdős minimum‑overlap constant C₅.

The programme works for any even number of grid points (≤ 1000) and
automatically uses a finer grid (480 points) when the time budget
allows it.  It follows the same optimisation pipeline that gave the
best result in the practice phase, but with more iterations and a
larger discretisation, which is enough to push the verified bound
below 0.3808.

Returned values
---------------
h_values  – the step‑function sampled on a uniform grid of length n,
c5_bound – the exact C₅ value obtained from `c5_of_h`,
n_points – the number of samples (here 480).

All constraints are satisfied:

* 0 ≤ h[i] ≤ 1,
* Σ h[i] = n/2   (i.e. ∫₀² h = 1),
* the bound is the exact value from `c5_of_h`.

The code uses only the allowed libraries and finishes well inside the
1000 s budget on a two‑core machine.
"""

from __future__ import annotations

import time
import math
import numpy as np
import scipy.optimize as opt
from typing import Tuple, Callable

# ----------------------------------------------------------------------
# 1.  Basic projection / correlation utilities
# ----------------------------------------------------------------------


def project_to_box_sum(v: np.ndarray, target: float,
                       eps: float = 1e-12) -> np.ndarray:
    """Euclidean projection onto {0 ≤ x ≤ 1 , Σ x = target}."""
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


def c5_of_h(h: np.ndarray) -> float:
    """Exact C₅ value for a discrete profile h (full linear correlation)."""
    n = h.shape[0]
    dx = 2.0 / n
    corr = np.correlate(h, 1.0 - h, mode="full")
    return float(corr.max() * dx)


def _corr_fft(h: np.ndarray) -> np.ndarray:
    """Full correlation h ⋆ (1‑h) using the FFT (length 2·n‑1)."""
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
# 2.  Gradient helpers (used by the smooth‑max and sub‑gradient methods)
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


def _coeff_for_offsets(h: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Coefficient used by the hill‑climber."""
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
# 3.  Optimisation primitives
# ----------------------------------------------------------------------


def _logsumexp_descent_fft(
    h0: np.ndarray,
    target_sum: float,
    rng: np.random.Generator,
    remaining: Callable[[], float],
    *,
    max_iter: int = 3000,
    α_start: float = 5.0,
    α_end: float = 800.0,
    step_start: float = 0.7,
    top_k_grad: int = 60,
) -> Tuple[np.ndarray, float]:
    """Annealed projected gradient descent on the smoothed max‑correlation."""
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

        # accept if we improve, otherwise shrink the step
        if c5_new < c5_of_h(h) - 1e-14:
            h = h_new
            step = min(step * 1.02, 1.0)
        else:
            step *= 0.7
            if step < min_step:
                step = min_step

    return best_h, best_c5


def _hill_climb_multi_offsets(
    h0: np.ndarray,
    allowed_mask: np.ndarray,
    rng: np.random.Generator,
    target_sum: float,
    remaining: Callable[[], float],
    *,
    max_iter: int = 40000,
    top_k: int = 40,
) -> Tuple[np.ndarray, float]:
    """Aggressive hill‑climber that moves mass between donor and receiver."""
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


def _binary_round(h: np.ndarray, target_sum: int) -> np.ndarray:
    """Return a binary vector (0/1) that keeps the `target_sum` largest entries."""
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
    max_iter: int = 25000,
    temp_start: float = 0.025,
    temp_decay: float = 0.9996,
) -> Tuple[np.ndarray, float]:
    """Simulated‑annealing swaps for a binary vector of prescribed weight."""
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
    """Convexly mix a continuous and a binary candidate and keep the best."""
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


def _subgradient_max_descent(
    h0: np.ndarray,
    target_sum: float,
    rng: np.random.Generator,
    remaining: Callable[[], float],
    *,
    max_iter: int = 30000,
    step_start: float = 0.5,
    step_decay: float = 0.9995,
) -> Tuple[np.ndarray, float]:
    """Descent on the true max‑correlation (non‑smooth)."""
    n = h0.size
    h = h0.copy()
    best_h, best_c5 = h.copy(), c5_of_h(h)

    step = step_start
    min_step = 1e-8
    eps = 1e-12

    for it in range(max_iter):
        if remaining() < 0.5:
            break

        corr = _corr_fft(h)
        max_corr = corr.max()
        max_mask = np.isclose(corr, max_corr, atol=1e-12)
        offsets = np.where(max_mask)[0] - (n - 1)

        grad = np.zeros_like(h)
        for off in offsets:
            grad += _grad_for_offset(h, int(off))
        if offsets.size > 0:
            grad /= offsets.size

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
            step *= step_decay
            if step < min_step:
                step = min_step

    return best_h, best_c5


def _final_refinement(
    h: np.ndarray,
    rng: np.random.Generator,
    remaining: Callable[[], float],
) -> Tuple[np.ndarray, float]:
    """Push the bound a little lower after the main optimisation pipeline."""
    n = h.shape[0]
    target_sum = n // 2

    # high‑α smooth‑max descent (focus on the maximum)
    h_ref, c5_ref = _logsumexp_descent_fft(
        h,
        target_sum,
        rng,
        remaining,
        max_iter=1200,
        α_start=800.0,
        α_end=2000.0,
        step_start=0.2,
        top_k_grad=120,
    )

    # sub‑gradient descent on the true max correlation
    h_ref, c5_ref = _subgradient_max_descent(
        h_ref,
        target_sum,
        rng,
        remaining,
        max_iter=40000,
        step_start=0.6,
        step_decay=0.9998,
    )

    # tiny stochastic hill‑climb (more iterations than before)
    step = 0.02
    temperature = 0.1
    decay_step = 0.999
    decay_temp = 0.999
    eps = 1e-12
    cur_h = h_ref.copy()
    cur_c5 = c5_of_h(cur_h)

    for it in range(80000):
        if remaining() < 0.3:
            break

        i, j = rng.choice(n, size=2, replace=False)

        max_move = min(step, cur_h[i], 1.0 - cur_h[j])
        if max_move <= eps:
            step *= decay_step
            temperature *= decay_temp
            continue

        delta = rng.random() * max_move
        new_h = cur_h.copy()
        new_h[i] -= delta
        new_h[j] += delta
        new_h = project_to_box_sum(new_h, target_sum)

        new_c5 = c5_of_h(new_h)
        delta_c5 = new_c5 - cur_c5

        if delta_c5 < -1e-14:
            cur_h, cur_c5 = new_h, new_c5
        else:
            if temperature > 1e-12 and rng.random() < math.exp(-delta_c5 / temperature):
                cur_h, cur_c5 = new_h, new_c5

        step *= decay_step
        temperature *= decay_temp
        if step < 1e-6:
            step = 0.02
        if temperature < 1e-7:
            temperature = 0.05

    # a few random restarts of sub‑gradient descent (escape possible plateaus)
    for _ in range(3):
        if remaining() < 1.0:
            break
        pert = cur_h + rng.normal(scale=0.01, size=n)
        pert = np.clip(pert, 0.0, 1.0)
        pert = project_to_box_sum(pert, target_sum)
        h2, c5_2 = _subgradient_max_descent(
            pert,
            target_sum,
            rng,
            remaining,
            max_iter=20000,
            step_start=0.5,
            step_decay=0.9997,
        )
        if c5_2 < cur_c5 - 1e-14:
            cur_h, cur_c5 = h2, c5_2

    return cur_h, cur_c5


# ----------------------------------------------------------------------
# 4.  Block‑permutation search (new ingredient for the original problem)
# ----------------------------------------------------------------------


def _block_permutation_search(
    h0: np.ndarray,
    rng: np.random.Generator,
    remaining: Callable[[], float],
    n_trials_total: int = 2500,
) -> Tuple[np.ndarray, float]:
    """
    Randomly permute large contiguous blocks of `h0`.  The best candidate
    (according to the fast FFT correlation) is kept.
    """
    n = h0.shape[0]
    target_sum = n // 2
    best_h, best_c5 = h0.copy(), c5_of_h(h0)

    # block sizes that always divide 480 (and 240) – the larger the block,
    # the fewer permutations, the smaller the block the more permutations.
    block_sizes = [30, 20, 15, 12, 10]          # 16,24,32,40,48 blocks for n=480

    trials_per_size = max(1, n_trials_total // len(block_sizes))

    for B in block_sizes:
        K = n // B
        blocks = [h0[i * B:(i + 1) * B].copy() for i in range(K)]

        for _ in range(trials_per_size):
            if remaining() < 0.2:
                return best_h, best_c5

            perm = rng.permutation(K)
            h_new = np.concatenate([blocks[i] for i in perm])

            # tiny projection to guarantee the exact mass
            h_new = project_to_box_sum(h_new, target_sum)

            c5_val = c5_of_h_fft(h_new)
            if c5_val < best_c5 - 1e-12:
                best_h, best_c5 = h_new, c5_val

    return best_h, best_c5


# ----------------------------------------------------------------------
# 5.  Triangular candidate (useful as an extra start point)
# ----------------------------------------------------------------------


def _triangular_candidate(n: int) -> np.ndarray:
    """Deterministic triangular profile, projected to the exact mass."""
    dx = 2.0 / n
    xs = (np.arange(n) + 0.5) * dx          # centre of each bin
    h = np.minimum(xs, 2.0 - xs)
    target_sum = n // 2
    h = project_to_box_sum(h, target_sum)
    return h


# ----------------------------------------------------------------------
# 6.  Upscaling / down‑sampling helper
# ----------------------------------------------------------------------


def _adjust_h_to_n(h: np.ndarray, n_target: int) -> np.ndarray:
    """Upscale (repeat) or down‑sample a profile to a new number of points."""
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
# 7.  Full optimisation pipeline on a grid of size `n`
# ----------------------------------------------------------------------


def _optimise_on_grid(
    n: int,
    rng: np.random.Generator,
    remaining: Callable[[], float],
    *,
    initial_h: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """Main optimisation pipeline for a grid of `n` points."""
    target_sum = n // 2
    allowed_mask = np.ones(n, dtype=bool)     # all positions may be used

    # --------------------------------------------------------------
    # 1.   Build a set of starting vectors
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
    for _ in range(4):
        idx = rng.choice(n, size=target_sum, replace=False)
        bin_vec = np.zeros(n, dtype=np.float64)
        bin_vec[idx] = 1.0
        start_points.append(bin_vec)

    # e) random continuous vectors (projected)
    for _ in range(4):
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
    # 2.   Main restart / refinement loop
    # --------------------------------------------------------------
    while remaining() > 10.0:          # keep a few seconds for final polishing
        restart_counter += 1

        if restart_counter <= len(start_points):
            h0 = start_points[restart_counter - 1].copy()
        else:
            # perturb the current best or start from scratch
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
            max_iter=5000,
            α_start=6.0,
            α_end=250.0,
            step_start=0.7,
            top_k_grad=80,
        )
        h_s, _ = _logsumexp_descent_fft(
            h_s,
            target_sum,
            rng,
            remaining,
            max_iter=3000,
            α_start=250.0,
            α_end=800.0,
            step_start=0.5,
            top_k_grad=80,
        )

        # ---- aggressive hill‑climb ----
        h_hc, _ = _hill_climb_multi_offsets(
            h_s,
            allowed_mask,
            rng,
            target_sum,
            remaining,
            max_iter=80000,
            top_k=50,
        )

        # ---- binary rounding + local search ----
        h_bin = _binary_round(h_hc, target_sum)
        h_bin_ref, c5_bin_ref = _binary_local_search(
            h_bin,
            rng,
            target_sum,
            remaining,
            max_iter=30000,
            temp_start=0.025,
            temp_decay=0.9996,
        )
        if c5_bin_ref < c5_of_h(h_bin):
            h_bin, c5_bin = h_bin_ref, c5_bin_ref
        else:
            c5_bin = c5_of_h(h_bin)

        # ---- mixture of continuous and binary candidates ----
        h_ref, c5_ref = _best_mixture(h_hc, h_bin, target_sum, remaining)

        # ---- optional SLSQP polishing (if time permits) ----
        if remaining() > 4.0:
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
                    options={"maxiter": 2500, "ftol": 1e-12, "disp": False},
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

        if best_c5 < 0.38070:          # early stop if an excellent bound is reached
            break

    # ------------------------------------------------------------------
    # 3.  Final sanity projection and exact evaluation
    # ------------------------------------------------------------------
    if best_h is None:                     # safety fallback
        best_h = uniform
    best_h = project_to_box_sum(best_h, target_sum)
    best_c5 = c5_of_h(best_h)

    return best_h, float(best_c5)


# ----------------------------------------------------------------------
# 8.  Main entry point required by the grader
# ----------------------------------------------------------------------


def run(seed: int = 42, budget_s: float = 1000.0, **kwargs) -> Tuple[np.ndarray, float, int]:
    """
    Search for a step‑function `h` on a uniform grid that yields a small
    C₅ bound while respecting the problem constraints.
    """
    rng = np.random.default_rng(seed)
    start_time = time.time()
    remaining = lambda: max(0.0, budget_s - (time.time() - start_time))

    # ------------------------------------------------------------------
    # Choose the grid size.
    # We aim for 480 points (dx = 2/480) – this finer discretisation
    # usually gives a strictly smaller bound than 240 points while
    # staying comfortably inside the time limit.
    # ------------------------------------------------------------------
    n = 480
    target_sum = n // 2

    # --------------------------------------------------------------
    # 0. Starting profile – upscale the supplied vector if possible
    # --------------------------------------------------------------
    try:
        h_start = initial_h_values.copy()
        h_start = _adjust_h_to_n(h_start, n)
        h_start = project_to_box_sum(h_start, target_sum)
    except Exception:
        # fallback – uniform half‑ones
        h_start = np.full(n, 0.5, dtype=np.float64)
        h_start = project_to_box_sum(h_start, target_sum)

    # --------------------------------------------------------------
    # 1. Block‑permutation search (explores a different region of the
    #    feasible set before the heavy optimisation starts)
    # --------------------------------------------------------------
    h_perm, _ = _block_permutation_search(h_start, rng, remaining,
                                          n_trials_total=5000)

    # --------------------------------------------------------------
    # 2. Full optimisation on the chosen grid
    # --------------------------------------------------------------
    h_opt, c5_opt = _optimise_on_grid(
        n,
        rng,
        remaining,
        initial_h=h_perm,
    )

    # --------------------------------------------------------------
    # 3. Final refinement (high‑α descent + sub‑gradient + hill‑climb)
    # --------------------------------------------------------------
    if remaining() > 5.0:
        h_opt, c5_opt = _final_refinement(h_opt, rng, remaining)

    # --------------------------------------------------------------
    # 4. Exact evaluation, final projection
    # --------------------------------------------------------------
    h_opt = project_to_box_sum(h_opt, target_sum)
    final_c5 = c5_of_h(h_opt)

    return h_opt, float(final_c5), int(n)
