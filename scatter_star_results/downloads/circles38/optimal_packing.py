import numpy as np
from scipy.optimize import minimize, basinhopping

# ----------------------------------------------------------------------
# Objective: minimise negative sum of radii
def _objective(v: np.ndarray) -> float:
    return -np.sum(v[2::3])


# ----------------------------------------------------------------------
# Inequality constraints: boundary + non‑overlap
def _ineq_constraints(v: np.ndarray) -> np.ndarray:
    n = 38
    cons = []

    # Boundary constraints
    for i in range(n):
        xi, yi, ri = v[3 * i], v[3 * i + 1], v[3 * i + 2]
        cons.append(xi - ri)                 # x - r >= 0
        cons.append(1 - (xi + ri))           # 1 - (x + r) >= 0
        cons.append(yi - ri)                 # y - r >= 0
        cons.append(1 - (yi + ri))           # 1 - (y + r) >= 0

    # Non‑overlap constraints
    for i in range(n):
        xi, yi, ri = v[3 * i], v[3 * i + 1], v[3 * i + 2]
        for j in range(i + 1, n):
            dx = xi - v[3 * j]
            dy = yi - v[3 * j + 1]
            rj = v[3 * j + 2]
            cons.append(dx * dx + dy * dy - (ri + rj) ** 2)

    return np.array(cons, dtype=np.float64)


# ----------------------------------------------------------------------
# Tighten a feasible solution against numerical noise
def _tighten_solution(v: np.ndarray) -> np.ndarray:
    n = 38
    min_margin = 1e9

    # Boundary margins
    for i in range(n):
        xi, yi, ri = v[3 * i], v[3 * i + 1], v[3 * i + 2]
        min_margin = min(min_margin,
                         xi - ri,
                         1 - (xi + ri),
                         yi - ri,
                         1 - (yi + ri))

    # Pairwise distance margins
    for i in range(n):
        xi, yi, ri = v[3 * i], v[3 * i + 1], v[3 * i + 2]
        for j in range(i + 1, n):
            dx = xi - v[3 * j]
            dy = yi - v[3 * j + 1]
            rj = v[3 * j + 2]
            dist = np.sqrt(dx * dx + dy * dy)
            min_margin = min(min_margin, dist - (ri + rj))

    if min_margin < -1e-12:
        max_r = np.max(v[2::3])
        shrink = (-min_margin + 1e-13) / (max_r + 1e-12)
        shrink = min(1.0, shrink)
        v[2::3] *= (1 - shrink)

    return v


# ----------------------------------------------------------------------
def run_packing() -> tuple[np.ndarray, np.ndarray, float]:
    """
    Return (centers, radii, sum_radii) for a feasible packing of 38 circles.
    """
    n = 38

    # Bounds: x,y in [0,1], r in [0,0.5]
    bounds = []
    for _ in range(n):
        bounds.append((0.0, 1.0))   # x
        bounds.append((0.0, 1.0))   # y
        bounds.append((0.0, 0.5))   # r

    cons_dict = {"type": "ineq", "fun": _ineq_constraints}
    minimizer_kwargs = {
        "method": "SLSQP",
        "bounds": bounds,
        "constraints": [cons_dict],
        "options": {"maxiter": 2000, "ftol": 1e-12, "disp": False},
    }

    best_vec = None
    best_sum = -np.inf

    NUM_RUNS = 4        # number of independent basinhopping trials
    NITER = 80          # number of basinhopping iterations per trial

    for seed_idx in range(NUM_RUNS):
        # deterministic random seed
        np.random.seed(seed_idx)
        rng = np.random.default_rng(seed_idx)

        # initial feasible guess: tiny radius at random positions
        r0 = 0.01
        xs = rng.uniform(r0, 1 - r0, size=(n, 2))
        v0 = np.empty(3 * n)
        for i in range(n):
            v0[3 * i] = xs[i, 0]
            v0[3 * i + 1] = xs[i, 1]
            v0[3 * i + 2] = r0

        # global search with basinhopping
        res = basinhopping(
            _objective,
            v0,
            stepsize=0.05,
            niter=NITER,
            minimizer_kwargs=minimizer_kwargs,
            seed=seed_idx,
        )

        cand = _tighten_solution(res.x.copy())
        sum_r = float(np.sum(cand[2::3]))

        if sum_r > best_sum:
            best_sum = sum_r
            best_vec = cand.copy()

    # Final local refinement starting from the best found vector
    if best_vec is not None:
        res_loc = minimize(
            _objective,
            best_vec,
            method="SLSQP",
            bounds=bounds,
            constraints=[cons_dict],
            options={"maxiter": 4000, "ftol": 1e-12, "disp": False},
        )
        best_vec = _tighten_solution(res_loc.x.copy())
        best_sum = float(np.sum(best_vec[2::3]))

    centers = np.column_stack((best_vec[0::3], best_vec[1::3]))
    radii = best_vec[2::3]
    return centers, radii, best_sum
