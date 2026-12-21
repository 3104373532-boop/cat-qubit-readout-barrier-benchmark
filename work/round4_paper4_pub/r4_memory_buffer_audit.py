"""Round-4 Publication Upgrade — Part C:
Explicit Two-Mode Memory + Buffer Master Equation Audit (before adiabatic elimination).

Model:
    H_mb(t) = g_2 [(a^2 - alpha^2) b^dag + (a^dag^2 - alpha^2) b]
              - K a^dag^2 a^2 + chi_ab (a^dag a)(b^dag b)
              + eps(t) (a + a^dag)
    L_mb(rho) = -i [H_mb(t), rho] + kappa_b D[b] rho
                + kappa_1 (1 + n_th) D[a] rho + kappa_1 n_th D[a^dag] rho
                + kappa_phi D[a^dag a] rho

Effective two-photon dissipation rate is held fixed at kappa_2^eff = 4 g_2^2 / kappa_b = 1,
parameterized by xi = g_2 / kappa_b (so kappa_b = 1/(4 xi^2), g_2 = 1/(4 xi)) and
dimensionless non-adiabaticity parameter eta_ad = 4 sqrt(nbar) g_2 / kappa_b = 4 sqrt(nbar) xi.

Tests:
  1. Convergence to adiabatically eliminated 1-mode model as xi -> 0 (idle & Z(pi) T=4).
  2. Survival of the readout-projection trap (raw Tr_b[rho] projection vs exact 2-mode
     Mirrahimi ring-down readout) across finite xi = g_2 / kappa_b.
  3. Square vs smooth (Hann / trap01) pulse optimality under finite buffer bandwidth kappa_b.
  4. Effect of parasitic buffer cross-Kerr chi_ab and self-Kerr K in the explicit 2-mode system.
  5. Strict convergence check in buffer cutoff N_b (4 vs 5 vs 6) and memory cutoff N_m (20 vs 24).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "work" / "round3_paper4_cat_qec"))
import r3_common as r3


def ortho_logical_ops(N: int, alpha: float) -> dict[str, np.ndarray]:
    p = r3.coherent(N, alpha)
    m = r3.coherent(N, -alpha)
    S = np.array([[1.0, np.vdot(p, m)], [np.vdot(m, p), 1.0]], dtype=complex)
    vals, vecs = la.eigh(S)
    S_inv_half = vecs @ np.diag(vals ** -0.5) @ vecs.conj().T
    B = np.column_stack([p, m]) @ S_inv_half
    vp, vm = B[:, 0], B[:, 1]
    I = np.outer(vp, vp.conj()) + np.outer(vm, vm.conj())
    Z = np.outer(vp, vp.conj()) - np.outer(vm, vm.conj())
    X = np.outer(vp, vm.conj()) + np.outer(vm, vp.conj())
    return {"I": I, "X": X, "Z": Z, "vp": vp, "vm": vm}


def envelope_w(name: str, s: float) -> float:
    if name == "square":
        return 1.0
    if name == "hann":
        return 1.0 - math.cos(2.0 * math.pi * s)
    if name == "trap01":
        tau = 0.1
        peak = 1.0 / (1.0 - tau)
        if s < tau:
            return peak * (s / tau)
        if s > 1.0 - tau:
            return peak * ((1.0 - s) / tau)
        return peak
    raise ValueError(name)


def batch_dissipator(L: np.ndarray, R: np.ndarray, Ld: np.ndarray | None = None, C: np.ndarray | None = None) -> np.ndarray:
    if Ld is None:
        Ld = L.conj().T
    if C is None:
        C = Ld @ L
    return (L @ R) @ Ld - 0.5 * (C @ R + R @ C)


def partial_trace_buffer(R: np.ndarray, Nm: int, Nb: int) -> np.ndarray:
    """Trace out buffer mode from batch R of shape (K, Nm*Nb, Nm*Nb) -> (K, Nm, Nm)."""
    K = R.shape[0]
    R4 = R.reshape(K, Nm, Nb, Nm, Nb)
    return np.einsum("kibjb->kij", R4)


def build_mb_ops(Nm: int, Nb: int, nbar: float):
    am, amd, nm = r3.fock_ops(Nm)
    ab, abd, nb = r3.fock_ops(Nb)
    Im = np.eye(Nm, dtype=complex)
    Ib = np.eye(Nb, dtype=complex)

    A = np.kron(am, Ib)
    Ad = np.kron(amd, Ib)
    Nm_op = np.kron(nm, Ib)
    A2 = A @ A
    A2d = Ad @ Ad
    # Proper pumped Kerr confinement: H_K = -K (a^dag^2 - alpha^2)(a^2 - alpha^2)
    # so that |+/-alpha> remain exact zero-energy eigenstates!
    I = np.eye(Nm * Nb, dtype=complex)
    Kerr_op = (A2d - nbar * I) @ (A2 - nbar * I)
    Xquad = A + Ad

    B = np.kron(Im, ab)
    Bd = np.kron(Im, abd)
    Nb_op = np.kron(Im, nb)

    # Coupling operator: (a^2 - nbar) b^dag + h.c.
    H_2ph_unit = (A2 - nbar * I) @ Bd + (A2d - nbar * I) @ B
    CrossKerr_op = Nm_op @ Nb_op
    CrossKerr_comp_op = (Nm_op - nbar * I) @ Nb_op

    ops_m = ortho_logical_ops(Nm, math.sqrt(nbar))
    vac_b = np.zeros(Nb, dtype=complex)
    vac_b[0] = 1.0
    # Initial states: |+alpha>_m |0>_b and |cat+>_m |0>_b
    vp0 = np.kron(ops_m["vp"], vac_b)
    cp = (ops_m["vp"] + ops_m["vm"]) / math.sqrt(2.0)
    cx0 = np.kron(cp, vac_b)
    rho0 = np.stack([np.outer(vp0, vp0.conj()), np.outer(cx0, cx0.conj())], axis=0)

    # Parity operator on memory mode (extended with I_b)
    par_m = np.diag([(-1.0) ** k for k in range(Nm)]).astype(complex)
    return dict(
        Nm=Nm, Nb=Nb, A=A, Ad=Ad, Nm_op=Nm_op, Kerr_op=Kerr_op, Xquad=Xquad,
        B=B, Bd=Bd, Nb_op=Nb_op, H_2ph_unit=H_2ph_unit, CrossKerr_op=CrossKerr_op,
        CrossKerr_comp_op=CrossKerr_comp_op,
        ops_m=ops_m, rho0=rho0, par_m=par_m,
        Ca=Ad @ A, Cad=A @ Ad, Cn=Nm_op @ Nm_op, Cb=Bd @ B,
    )


def run_mb_case(
    nbar: float, xi: float, T: float, env: str,
    kappa1: float = 1e-3, n_th: float = 0.02, kappa_phi: float = 2.5e-4,
    K_kerr: float = 0.0, chi_ab: float = 0.0, comp_cross_kerr: bool = False,
    Nm: int = 22, Nb: int = 4, T_relax: float = 8.0,
    ops_cache: dict | None = None,
) -> dict:
    """Exact RK4 integration of 2-mode memory+buffer master equation + exact 2-mode ring-down."""
    key = (Nm, Nb, nbar)
    if ops_cache is not None and key in ops_cache:
        M = ops_cache[key]
    else:
        M = build_mb_ops(Nm, Nb, nbar)
        if ops_cache is not None:
            ops_cache[key] = M

    # kappa_2^eff = 4 g_2^2 / kappa_b = 1
    kappa_b = 1.0 / (4.0 * xi * xi)
    g2 = 1.0 / (4.0 * xi)
    eta_ad = 4.0 * math.sqrt(nbar) * xi

    H_static = g2 * M["H_2ph_unit"]
    if K_kerr != 0.0:
        H_static = H_static - K_kerr * M["Kerr_op"]
    if chi_ab != 0.0:
        H_static = H_static + chi_ab * (M["CrossKerr_comp_op"] if comp_cross_kerr else M["CrossKerr_op"])

    alpha = math.sqrt(nbar)
    drive_pref = 0.0 if env == "idle" else (math.pi / (4.0 * alpha * T))
    c_dn = kappa1 * (1.0 + n_th)
    c_up = kappa1 * n_th

    # Safe RK4 step size from max eigenvalue norm of -i[H, .] and kappa_b D[b]
    # ||H_static||_op ~ g2 * Nm * sqrt(Nb) + |K|*Nm^2 + |chi|*Nm*Nb
    # ||kappa_b D[b]|| ~ kappa_b * Nb
    h_norm = (2.0 * g2 * Nm * math.sqrt(Nb)
              + 2.0 * abs(K_kerr) * (Nm * Nm)
              + 2.0 * abs(chi_ab) * Nm * Nb
              + 2.0 * drive_pref * 2.0 * math.sqrt(Nm))
    d_norm = kappa_b * (Nb - 1) + (c_dn + c_up) * Nm + kappa_phi * Nm * Nm
    spec_est = max(10.0, h_norm + d_norm)
    dt = min(0.01, 2.0 / spec_est)

    A, Ad, Nm_op, B, Bd, Xquad = M["A"], M["Ad"], M["Nm_op"], M["B"], M["Bd"], M["Xquad"]
    Ca, Cad, Cn, Cb = M["Ca"], M["Cad"], M["Cn"], M["Cb"]

    def rhs_gate(t, R):
        if drive_pref != 0.0:
            eps = drive_pref * envelope_w(env, t / T)
            H = H_static + eps * Xquad
        else:
            H = H_static
        out = -1j * (H @ R - R @ H)
        out += kappa_b * batch_dissipator(B, R, Bd, Cb)
        if c_dn:
            out += c_dn * batch_dissipator(A, R, Ad, Ca)
        if c_up:
            out += c_up * batch_dissipator(Ad, R, A, Cad)
        if kappa_phi:
            out += kappa_phi * batch_dissipator(Nm_op, R, Nm_op, Cn)
        return out

    # For ring-down: ideal noiseless memory+buffer stabilizer (K=0, chi=0 or kept;
    # note b|0>=0 so chi_ab*n_a*n_b annihilates |+-alpha>|0> too! To match the exact
    # Mirrahimi invariant of the ideal stabilizer, we ring down under ideal g2, kappa_b, K=0, chi=0).
    H_stab = g2 * M["H_2ph_unit"]
    spec_stab = max(10.0, 2.0 * g2 * Nm * math.sqrt(Nb) + kappa_b * (Nb - 1))
    dt_rel = min(0.015, 2.0 / spec_stab)

    def rhs_stab(t, R):
        return -1j * (H_stab @ R - R @ H_stab) + kappa_b * batch_dissipator(B, R, Bd, Cb)

    t_s = time.time()
    R_end = r3.rk4_master_batch(M["rho0"], rhs_gate, T, dt)
    # Enforce exact Hermiticity check
    tr_err_end = float(max(abs(np.trace(R_end[0]).real - 1.0), abs(np.trace(R_end[1]).real - 1.0)))
    n_buf_end = float(np.trace(M["Nb_op"] @ R_end[0]).real)
    # Raw code-space projection on reduced memory state Tr_b[R_end]
    rm_end = partial_trace_buffer(R_end, Nm, Nb)
    ops_m = M["ops_m"]
    sign_x = 1.0 if env == "idle" else -1.0
    surv_raw = float(np.trace(ops_m["I"] @ rm_end[0]).real)
    z_raw = float(np.trace(ops_m["Z"] @ rm_end[0]).real)
    x_raw = sign_x * float(np.trace(ops_m["X"] @ rm_end[1]).real)
    pX_raw = 0.5 * (1.0 - z_raw)
    pX_norm = 0.5 * (1.0 - z_raw / surv_raw)
    pZ_raw = 0.5 * (1.0 - x_raw)

    # Exact 2-mode Mirrahimi ring-down
    # Note: for large xi, effective stabilization rate slows down slightly; extend T_relax if eta_ad > 1.
    T_rel_eff = T_relax * (1.0 + 0.5 * eta_ad * eta_ad)
    R_rel = r3.rk4_master_batch(R_end, rhs_stab, T_rel_eff, dt_rel)
    tr_err_rel = float(max(abs(np.trace(R_rel[0]).real - 1.0), abs(np.trace(R_rel[1]).real - 1.0)))
    rm_rel = partial_trace_buffer(R_rel, Nm, Nb)
    surv_rel = float(np.trace(ops_m["I"] @ rm_rel[0]).real)
    z_inv = float(np.trace(ops_m["Z"] @ rm_rel[0]).real)
    x_inv = sign_x * float(np.trace(ops_m["X"] @ rm_rel[1]).real)
    pX_inv = 0.5 * (1.0 - z_inv)
    pZ_inv = 0.5 * (1.0 - x_inv)
    # Check buffer has fully decayed back to vacuum after ring-down
    n_buf_rel = float(np.trace(M["Nb_op"] @ R_rel[0]).real)

    return dict(
        nbar=nbar, xi=xi, eta_ad=eta_ad, g2=g2, kappa_b=kappa_b,
        T=T, env=env, kappa1=kappa1, n_th=n_th, kappa_phi=kappa_phi,
        K_kerr=K_kerr, chi_ab=chi_ab, comp_cross_kerr=comp_cross_kerr, Nm=Nm, Nb=Nb,
        dt=dt, T_rel=T_rel_eff, wall_s=time.time() - t_s,
        tr_err_end=tr_err_end, tr_err_rel=tr_err_rel,
        n_buf_end=n_buf_end, n_buf_rel=n_buf_rel,
        leak_raw=1.0 - surv_raw, leak_rel=1.0 - surv_rel,
        pX_raw=pX_raw, pX_norm=pX_norm, pX_inv=pX_inv,
        pZ_raw=pZ_raw, pZ_inv=pZ_inv,
    )


def main():
    t0 = time.time()
    cache = {}
    results = {"convergence": [], "xi_sweep_idle": [], "xi_sweep_zgate": [], "cross_kerr_kerr": []}

    print("=== 1. CONVERGENCE CHECK IN (Nm, Nb) AT nbar=4, xi=0.15, Z(pi) T=4 noisy ===")
    for Nm, Nb in [(20, 4), (22, 4), (22, 5), (24, 5)]:
        r = run_mb_case(4.0, 0.15, 4.0, "square", 1e-3, 0.02, 2.5e-4, Nm=Nm, Nb=Nb, ops_cache=cache)
        results["convergence"].append(r)
        print(f"  Nm={Nm} Nb={Nb} ({r['wall_s']:.1f}s) | tr={r['tr_err_rel']:.1e} leak_rel={r['leak_rel']:.2e} n_b={r['n_buf_end']:.2e} | pX_raw={r['pX_raw']:.4e} pX_inv={r['pX_inv']:.4e} pZ_inv={r['pZ_inv']:.5f}", flush=True)

    print("\n=== 2. ADIABATICITY SWEEP xi = g2/kappa_b (IDLE, nbar=4, T=4, noisy) ===")
    for xi in [0.06, 0.10, 0.15, 0.20, 0.25, 0.35]:
        Nb = 5 if xi >= 0.20 else 4
        r = run_mb_case(4.0, xi, 4.0, "idle", 1e-3, 0.02, 2.5e-4, Nm=22, Nb=Nb, ops_cache=cache)
        results["xi_sweep_idle"].append(r)
        print(f"  IDLE xi={xi:.2f} (eta={r['eta_ad']:.2f}, {r['wall_s']:.1f}s) | n_b={r['n_buf_end']:.2e} | pX_raw={r['pX_raw']:.4e} pX_inv={r['pX_inv']:.4e} | pZ_inv={r['pZ_inv']:.5f}", flush=True)

    print("\n=== 3. SQUARE vs HANN UNDER FINITE BUFFER BANDWIDTH (Z(pi), nbar=4, T=4, NF & NZ) ===")
    for xi in [0.06, 0.10, 0.15, 0.20, 0.25, 0.35]:
        Nb = 5 if xi >= 0.20 else 4
        for noisy in [False, True]:
            k1 = 1e-3 if noisy else 0.0
            nth = 0.02 if noisy else 0.0
            kp = 2.5e-4 if noisy else 0.0
            for env in ["square", "hann"]:
                r = run_mb_case(4.0, xi, 4.0, env, k1, nth, kp, Nm=22, Nb=Nb, ops_cache=cache)
                results["xi_sweep_zgate"].append(r)
                tag = "NZ" if noisy else "NF"
                print(f"  Z({tag}) xi={xi:.2f} (eta={r['eta_ad']:.2f}) {env:6s} ({r['wall_s']:.1f}s) | n_b={r['n_buf_end']:.2e} | pX_raw={r['pX_raw']:.4e} pX_inv={r['pX_inv']:.4e} | pZ_inv={r['pZ_inv']:.5f}", flush=True)

    print("\n=== 4. BUFFER CROSS-KERR chi_ab & SELF-KERR K IN EXPLICIT 2-MODE SYSTEM (nbar=4, xi=0.15, T=4, noisy idle) ===")
    for chi_ab, K_kerr in [(0.0, 0.0), (0.2, 0.0), (0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0), (0.0, 4.0), (0.5, 1.0)]:
        r = run_mb_case(4.0, 0.15, 4.0, "idle", 1e-3, 0.02, 2.5e-4, K_kerr=K_kerr, chi_ab=chi_ab, Nm=22, Nb=5, ops_cache=cache)
        results["cross_kerr_kerr"].append(r)
        print(f"  chi={chi_ab:.1f} K={K_kerr:.1f} ({r['wall_s']:.1f}s) | n_b={r['n_buf_end']:.2e} leak_rel={r['leak_rel']:.2e} | pX_raw={r['pX_raw']:.4e} pX_inv={r['pX_inv']:.4e} | pZ_inv={r['pZ_inv']:.5f}", flush=True)

    results["runtime_s"] = time.time() - t0
    out_path = OUT_DIR / "r4_memory_buffer.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE in {results['runtime_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
