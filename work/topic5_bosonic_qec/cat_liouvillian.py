import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import expm
from scipy.sparse.linalg import eigs, expm_multiply
from scipy.special import gammaincc


mp.mp.dps = 50


def fock_operators(N):
    a = sp.diags(np.sqrt(np.arange(1, N, dtype=float)), 1, format="csr")
    adag = a.T.tocsr()
    n = sp.diags(np.arange(N, dtype=float), 0, format="csr")
    return a, adag, n, (a @ a).tocsr(), (adag @ adag).tocsr()


def coherent_state(N, alpha):
    coeffs = np.array(
        [alpha**j / math.sqrt(math.factorial(j)) for j in range(N)], dtype=float
    )
    return coeffs / np.linalg.norm(coeffs)


def logical_basis(N, alpha):
    plus = coherent_state(N, alpha)
    minus = coherent_state(N, -alpha)
    cat_plus = (plus + minus) / np.linalg.norm(plus + minus)
    cat_minus = (plus - minus) / np.linalg.norm(plus - minus)
    return plus, minus, cat_plus, cat_minus


def logical_operators(N, alpha):
    plus, minus, cat_plus, cat_minus = logical_basis(N, alpha)
    eye = np.eye(N)
    ident = np.outer(plus, plus) + np.outer(minus, minus)
    x = np.outer(plus, minus) + np.outer(minus, plus)
    y = -1j * (np.outer(plus, minus) - np.outer(minus, plus))
    z = np.outer(plus, plus) - np.outer(minus, minus)
    projectors = {
        "plus": np.outer(plus, plus),
        "minus": np.outer(minus, minus),
        "cat_plus": np.outer(cat_plus, cat_plus),
        "cat_minus": np.outer(cat_minus, cat_minus),
    }
    return {
        "I": ident,
        "X": x,
        "Y": y,
        "Z": z,
        "eye": eye,
        "projectors": projectors,
    }


def poisson_tail(N, nbar):
    return float(gammaincc(N, nbar))


def default_truncation(nbar, margin=24):
    return int(max(32, math.ceil(nbar + 8.0 * math.sqrt(nbar + 1.0) + margin)))


def _single_liouvillian_terms(N, alpha, K, kappa2, kappa1, n_th, kappa_phi):
    a, adag, n, a2, adag2 = fock_operators(N)
    eye = sp.eye(N, format="csr")
    A = (a2 - (alpha**2) * eye).tocsr()
    H = (-K * (A.T @ A)).tocsr()
    channels = [
        (A, kappa2),
        (a, kappa1 * (1.0 + n_th)),
        (adag, kappa1 * n_th),
        (n, kappa_phi),
    ]
    return H, channels, a, adag, n, A


def _apply_liouvillian(H, channels, N, dtype=complex):
    eye = sp.eye(N, format="csr")
    L = sp.csr_matrix((N * N, N * N), dtype=dtype)
    if np.any(np.abs(H.data) > 0):
        L = L - 1j * (
            sp.kron(H, eye, format="csr") - sp.kron(eye, H.T, format="csr")
        )
    for op, rate in channels:
        if rate == 0:
            continue
        C = (op.T @ op).tocsr()
        L = L + rate * (
            sp.kron(op, op, format="csr")
            - 0.5
            * (
                sp.kron(C, eye, format="csr")
                + sp.kron(eye, C.T, format="csr")
            )
        )
    return L.tocsr()


def build_liouvillian(
    N,
    nbar,
    K=0.0,
    kappa2=1.0,
    kappa1=0.0,
    n_th=0.0,
    kappa_phi=0.0,
    H_drive=None,
):
    alpha = np.sqrt(nbar)
    H, channels, _, _, _, _ = _single_liouvillian_terms(
        N, alpha, K, kappa2, kappa1, n_th, kappa_phi
    )
    if H_drive is not None:
        H = (H + H_drive).tocsr()
    return _apply_liouvillian(H, channels, N)


def parity_indices(N):
    idx = np.arange(N * N)
    parity = ((idx // N) + (idx % N)) % 2
    return np.where(parity == 0)[0], np.where(parity == 1)[0]


def build_blocks(
    N,
    nbar,
    K=0.0,
    kappa2=1.0,
    kappa1=0.0,
    n_th=0.0,
    kappa_phi=0.0,
):
    alpha = np.sqrt(nbar)
    H, channels, _, _, _, _ = _single_liouvillian_terms(
        N, alpha, K, kappa2, kappa1, n_th, kappa_phi
    )
    L = _apply_liouvillian(H, channels, N)
    even, odd = parity_indices(N)
    return L.tocsr()[even][:, even], L.tocsr()[odd][:, odd], even, odd


def noiseless_gap(
    nbar, K, kappa2=1.0, N=None, return_details=False
):
    if N is None:
        N = default_truncation(nbar, margin=16)
    even_block, odd_block, _, _ = build_blocks(
        N, nbar, K=K, kappa2=kappa2, kappa1=0.0, n_th=0.0, kappa_phi=0.0
    )
    details = {}
    gaps = []
    for label, block in [("even", even_block), ("odd", odd_block)]:
        vals, _ = eigs(
            block,
            k=5,
            sigma=-1e-3,
            which="LM",
            tol=1e-10,
            maxiter=5000,
        )
        ordered = np.sort(vals.real)
        zeros = ordered[np.abs(ordered) < 1e-6]
        nonzero = -ordered[ordered < -1e-6]
        gap = float(np.min(nonzero)) if nonzero.size else float("nan")
        gaps.append(gap)
        details[label] = {
            "zero_eigenvalues": [float(x) for x in zeros[:2]],
            "gap": gap,
        }
    result = {
        "nbar": float(nbar),
        "K_over_kappa2": float(K / kappa2) if kappa2 else float("inf"),
        "kappa2": float(kappa2),
        "N": int(N),
        "gap": float(min(gaps)),
        "zero_count_expected": 4,
        "zero_count_numeric": sum(len(details[s]["zero_eigenvalues"]) for s in details),
        "details": details,
    }
    return (result, details) if return_details else result


def _to_mp(z):
    return mp.mpc(float(np.real(z)), float(np.imag(z)))


def _mp_rayleigh(B, right, left):
    right_mp = [_to_mp(z) for z in right]
    left_mp = [_to_mp(z) for z in left]
    indices = B.indices
    indptr = B.indptr
    data = B.data
    numerator = mp.mpc(0)
    for i in range(B.shape[0]):
        row_sum = mp.mpc(0)
        for p in range(indptr[i], indptr[i + 1]):
            row_sum += _to_mp(data[p]) * right_mp[indices[p]]
        numerator += left_mp[i] * row_sum
    denominator = mp.fsum(
        left_mp[i] * right_mp[i] for i in range(B.shape[0])
    )
    return numerator / denominator


def _inverse_iteration(B, sigma, iterations=60, seed=1):
    rng = np.random.default_rng(seed)
    n = B.shape[0]
    vec = rng.normal(size=n) + 1j * rng.normal(size=n)
    vec /= np.linalg.norm(vec)
    shifted = (B - sigma * sp.eye(n, format="csr")).tocsc()
    lu = spla.splu(shifted)
    for _ in range(iterations):
        vec = lu.solve(vec)
        vec /= np.linalg.norm(vec)
    return vec


def _logical_overlap(vec, sel, logical_op):
    op = np.zeros(logical_op.shape, dtype=complex)
    op.reshape(-1)[sel] = vec
    norm = np.linalg.norm(op)
    if norm == 0:
        return 0.0
    op /= norm
    return float(abs(np.trace(logical_op.conj().T @ op)) / np.sqrt(2.0))


def _refine_logical_mode(
    block,
    sel,
    target_operator,
    sigma,
    seed,
    label,
):
    right = _inverse_iteration(block, sigma, iterations=60, seed=seed)
    left = _inverse_iteration(block.T, sigma, iterations=60, seed=seed + 100)
    overlap = _logical_overlap(right, sel, target_operator)
    value = _mp_rayleigh(block, right, left)
    chosen = (value, right, left, overlap, True)
    if overlap >= 0.2:
        return chosen
    vals, rvecs = eigs(
        block,
        k=8,
        sigma=sigma,
        which="LM",
        tol=1e-10,
        maxiter=5000,
    )
    candidates = []
    for j in range(len(vals)):
        candidates.append(
            (
                float(abs(_logical_overlap(rvecs[:, j], sel, target_operator))),
                complex(vals[j]),
                j,
            )
        )
    candidates.sort(reverse=True, key=lambda item: item[0])
    best_overlap, best_value, best_j = candidates[0]
    right = rvecs[:, best_j]
    left = _inverse_iteration(block.T, np.conj(best_value), iterations=60, seed=seed + 100)
    value = _mp_rayleigh(block, right, left)
    return (value, right, left, float(best_overlap), False)


def extract_rates(
    nbar,
    K=0.0,
    kappa1=1e-2,
    kappa2=1.0,
    n_th=0.0,
    kappa_phi=0.0,
    N=None,
    return_diagnostics=False,
):
    if N is None:
        N = default_truncation(nbar)
    alpha = np.sqrt(nbar)
    even_block, odd_block, even_sel, odd_sel = build_blocks(
        N,
        nbar,
        K=K,
        kappa2=kappa2,
        kappa1=kappa1,
        n_th=n_th,
        kappa_phi=kappa_phi,
    )
    logical = logical_operators(N, alpha)
    gamma_z_est = 2.0 * nbar * kappa1 * (1.0 + 2.0 * n_th)
    if gamma_z_est <= 0:
        gamma_z_est = max(1e-3, kappa_phi)
    sigma_odd = max(0.25 * gamma_z_est, 1e-5)
    sigma_even = -0.8 * gamma_z_est
    value_odd, right_odd, left_odd, overlap_odd, clean_odd = _refine_logical_mode(
        odd_block, odd_sel, logical["Z"], sigma_odd, 11, "odd"
    )
    value_even, right_even, left_even, overlap_even, clean_even = _refine_logical_mode(
        even_block, even_sel, logical["X"], sigma_even, 23, "even"
    )
    gamma_x = float(-np.real(value_odd))
    gamma_z = float(-np.real(value_even))
    result = {
        "gamma_X": gamma_x,
        "gamma_Z": gamma_z,
        "bias": float(gamma_z / gamma_x) if gamma_x > 0 else float("inf"),
        "raw_eigenvalue_X": complex(value_odd),
        "raw_eigenvalue_Z": complex(value_even),
        "N": int(N),
        "poisson_tail": poisson_tail(N, nbar),
        "logical_overlap_X_mode": overlap_odd,
        "logical_overlap_Z_mode": overlap_even,
        "clean_convergence": bool(clean_odd and clean_even),
    }
    if return_diagnostics:
        result["diagnostics"] = {
            "sigma_odd": sigma_odd,
            "sigma_even": sigma_even,
            "right_odd": right_odd,
            "left_odd": left_odd,
            "right_even": right_even,
            "left_even": left_even,
            "odd_sel": odd_sel,
            "even_sel": even_sel,
        }
    return result


def validate_dark_space_and_symmetries():
    N = 30
    nbar = 3.0
    alpha = np.sqrt(nbar)
    L = build_liouvillian(
        N, nbar, K=1.0, kappa2=1.0, kappa1=0.0, n_th=0.0, kappa_phi=0.0
    )
    values = np.linalg.eigvals(L.toarray())
    smallest = np.sort(np.abs(values))[:8]
    logical = logical_operators(N, alpha)
    residual_norms = {}
    for name in ["I", "X", "Y", "Z"]:
        operator = logical[name]
        if np.max(np.abs(operator.imag)) < 1e-14:
            operator = operator.real
        vec = operator.reshape(-1)
        residual_norms[name] = float(np.linalg.norm(L @ vec))
    rng = np.random.default_rng(3)
    rho = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    rho = rho + rho.conj().T
    evolved = (L @ rho.reshape(-1)).reshape(N, N)
    hermiticity_error = float(np.linalg.norm(evolved - evolved.conj().T))
    trace_error = float(abs(np.trace(evolved)))
    trace_row = np.zeros(N * N, dtype=complex)
    for i in range(N):
        trace_row[i * N + i] = 1.0
    trace_preservation = float(np.linalg.norm(trace_row @ L.toarray()))
    return {
        "N": N,
        "nbar": nbar,
        "K": 1.0,
        "four_smallest_abs_eigenvalues": [float(x) for x in smallest[:4]],
        "max_fourth_zero": float(smallest[3]),
        "logical_operator_residual_norms": residual_norms,
        "max_logical_residual": float(max(residual_norms.values())),
        "hermiticity_error": hermiticity_error,
        "trace_error": trace_error,
        "trace_preservation_superoperator_norm": trace_preservation,
        "passed": bool(
            smallest[3] < 1e-11
            and max(residual_norms.values()) < 1e-6
            and hermiticity_error < 1e-10
            and trace_error < 1e-10
            and trace_preservation < 1e-10
        ),
    }


def _find_direct_evolution_parameters():
    for nbar, K, kappa1, n_th, kappa_phi in [
        (3.0, 4.0, 0.2, 0.2, 0.05),
        (3.0, 8.0, 0.2, 0.2, 0.05),
        (3.0, 8.0, 0.5, 0.2, 0.05),
    ]:
        rates = extract_rates(
            nbar,
            K=K,
            kappa1=kappa1,
            n_th=n_th,
            kappa_phi=kappa_phi,
            N=34,
        )
        if rates["gamma_X"] > 2e-3 and rates["gamma_Z"] > 2e-3:
            return {
                "nbar": nbar,
                "K": K,
                "kappa1": kappa1,
                "n_th": n_th,
                "kappa_phi": kappa_phi,
                "rates": rates,
            }
    raise RuntimeError("No suitable direct-evolution validation point found")


def validate_direct_evolution():
    nbar_x = 3.0
    N_x = 30
    params_x = dict(K=4.0, kappa2=1.0, kappa1=0.2, n_th=0.2, kappa_phi=0.05)
    L_x = build_liouvillian(N_x, nbar_x, **params_x)
    logical_x = logical_operators(N_x, np.sqrt(nbar_x))
    rates_x = extract_rates(nbar_x, N=N_x, **params_x)
    gamma_x = rates_x["gamma_X"]
    t_end_x = 5.0 / gamma_x
    times_x = np.linspace(0.0, t_end_x, 81)
    rho_x0 = logical_x["projectors"]["plus"]
    trajectory_x = expm_multiply(
        L_x, rho_x0.reshape(-1), start=0.0, stop=t_end_x, num=81, endpoint=True
    )
    z_values = []
    for vec in trajectory_x:
        rho_t = vec.reshape(N_x, N_x)
        z_values.append(
            float(np.real(np.trace(logical_x["Z"] @ rho_t)))
        )
    z_values = np.array(z_values)
    fit_start_x = int(0.2 * len(times_x))
    fit_end_x = int(0.8 * len(times_x))
    slope_x, _ = np.polyfit(
        times_x[fit_start_x:fit_end_x],
        np.log(np.abs(z_values[fit_start_x:fit_end_x])),
        1,
    )
    phase_x = float(gamma_x / (-slope_x) - 1.0)

    nbar_z = 8.0
    N_z = 48
    params_z = dict(K=0.0, kappa2=1.0, kappa1=0.02, n_th=0.0, kappa_phi=0.0)
    L_z = build_liouvillian(N_z, nbar_z, **params_z)
    logical_z = logical_operators(N_z, np.sqrt(nbar_z))
    rates_z = extract_rates(nbar_z, N=N_z, **params_z)
    gamma_z = rates_z["gamma_Z"]
    t_end_z = 8.0 / gamma_z
    times_z = np.linspace(0.0, t_end_z, 81)
    rho_z0 = logical_z["projectors"]["cat_plus"]
    trajectory_z = expm_multiply(
        L_z, rho_z0.reshape(-1), start=0.0, stop=t_end_z, num=81, endpoint=True
    )
    parity = sp.diags(
        [(-1.0) ** j for j in range(N_z)], 0, format="csr"
    )
    x_values = []
    for vec in trajectory_z:
        rho_t = vec.reshape(N_z, N_z)
        x_values.append(float(np.real(np.trace(parity @ rho_t))))
    x_values = np.array(x_values)
    x_inf = 0.0
    fit_start_z = int(0.1 * len(times_z))
    fit_end_z = int(0.8 * len(times_z))
    slope_z, _ = np.polyfit(
        times_z[fit_start_z:fit_end_z],
        np.log(np.abs(x_values[fit_start_z:fit_end_z])),
        1,
    )
    phase_z = float(gamma_z / (-slope_z) - 1.0)

    N_rk = 14
    t_end_rk = 0.3
    dt = 0.002
    L_rk = build_liouvillian(N_rk, 2.0, K=1.0, kappa2=1.0, kappa1=0.02, n_th=0.02, kappa_phi=0.001)
    rho0 = logical_operators(N_rk, np.sqrt(2.0))["Y"] / np.sqrt(2.0)
    vec0 = rho0.reshape(-1)
    steps = int(round(t_end_rk / dt))
    rk_vec = vec0.copy()
    for _ in range(steps):
        k1 = L_rk @ rk_vec
        k2 = L_rk @ (rk_vec + 0.5 * dt * k1)
        k3 = L_rk @ (rk_vec + 0.5 * dt * k2)
        k4 = L_rk @ (rk_vec + dt * k3)
        rk_vec = rk_vec + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    exp_vec = expm_multiply(L_rk, vec0, start=0.0, stop=t_end_rk, num=2, endpoint=True)[-1]
    rk_difference = float(np.linalg.norm(rk_vec - exp_vec))
    return {
        "parameters": {
            "bit_flip_point": {"nbar": nbar_x, **params_x},
            "phase_flip_point": {"nbar": nbar_z, **params_z},
        },
        "eigenvalue_gamma_X": gamma_x,
        "eigenvalue_gamma_Z": gamma_z,
        "trajectory_gamma_X_from_population": float(-slope_x),
        "trajectory_gamma_Z_from_parity": float(-slope_z),
        "steady_parity_expectation": float(x_inf),
        "relative_error_gamma_X": float(abs(phase_x)),
        "relative_error_gamma_Z": float(abs(phase_z)),
        "rho_plus_stays_hermitian": bool(
            np.max(np.abs(trajectory_x[-1].reshape(N_x, N_x) - trajectory_x[-1].reshape(N_x, N_x).conj().T)) < 1e-10
        ),
        "rho_catplus_stays_hermitian": bool(
            np.max(np.abs(trajectory_z[-1].reshape(N_z, N_z) - trajectory_z[-1].reshape(N_z, N_z).conj().T)) < 1e-10
        ),
        "rk4_vs_expm_difference": rk_difference,
        "passed": bool(
            abs(phase_x) < 0.05
            and abs(phase_z) < 0.05
            and rk_difference < 1e-8
        ),
    }


def validate_truncation_convergence():
    nbar = 10.0
    K = 0.0
    kappa1 = 0.01
    table = []
    for N in [24, 32, 40, 48, 56, 60]:
        rates = extract_rates(
            nbar, K=K, kappa1=kappa1, kappa2=1.0, n_th=0.0, kappa_phi=0.0, N=N
        )
        table.append(
            {
                "N": N,
                "gamma_X": rates["gamma_X"],
                "gamma_Z": rates["gamma_Z"],
                "poisson_tail": rates["poisson_tail"],
            }
        )
    ref = table[-1]
    relative_errors = [
        abs(row["gamma_X"] / ref["gamma_X"] - 1.0) for row in table[:-1]
    ]
    return {
        "nbar": nbar,
        "K": K,
        "kappa1_over_kappa2": kappa1,
        "table": table,
        "relative_error_vs_N60": relative_errors,
        "N40_relative_error": float(abs(table[2]["gamma_X"] / ref["gamma_X"] - 1.0)),
        "N56_relative_error": float(abs(table[4]["gamma_X"] / ref["gamma_X"] - 1.0)),
        "passed": bool(abs(table[4]["gamma_X"] / ref["gamma_X"] - 1.0) < 0.005),
    }


def run_validation(output_path=None):
    results = {
        "dark_space_and_symmetries": validate_dark_space_and_symmetries(),
        "direct_evolution": validate_direct_evolution(),
        "truncation_convergence": validate_truncation_convergence(),
    }
    results["all_passed"] = bool(
        all(
            results[key]["passed"]
            for key in [
                "dark_space_and_symmetries",
                "direct_evolution",
                "truncation_convergence",
            ]
        )
    )
    if output_path is not None:
        Path(output_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "validation_results.json"
    validation = run_validation(out)
    print(json.dumps(validation, indent=2))
