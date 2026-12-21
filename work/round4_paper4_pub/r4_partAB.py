"""Round-4 Publication Upgrade:
Part A: Four-protocol readout audit (raw projection, trace-renormalized projection,
        ideal homodyne quadrature-sign sgn(x), exact Mirrahimi conserved observable J_P)
        across idle and Z(pi) gates (square, trap01, hann) at nbar = 4, 6, 8.
Part B: Analytical Origin-Barrier Completeness Theorem for Shifted-Fock Bases (SFB)
        comparing exact ||V_{qc}^dag |0>||^2 and Poisson Q(qc, nbar) against
        converged lab-frame two-mode CX gate bit-flip convergence data.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import expm_multiply
from scipy.special import erfc, gammaincc

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "work" / "round3_paper4_cat_qec"))
sys.path.insert(0, str(ROOT / "work" / "topic5_bosonic_qec"))
import cat_liouvillian as cl
import r3_common as r3


def batch_dissipator(L: np.ndarray, R: np.ndarray) -> np.ndarray:
    Ld = L.conj().T
    C = Ld @ L
    return (L @ R) @ Ld - 0.5 * (C @ R + R @ C)


def homodyne_sgn_x_matrix(N: int) -> np.ndarray:
    """Exact <m|sgn(x)|n> in Fock basis via 320-pt Gauss-Legendre on [0, 16]."""
    u, w = leggauss(320)
    L = 16.0
    x = 0.5 * L * (u + 1.0)
    wt = 0.5 * L * w
    psi = np.zeros((N, len(x)), dtype=float)
    psi[0] = (math.pi ** -0.25) * np.exp(-0.5 * x * x)
    if N > 1:
        psi[1] = math.sqrt(2.0) * x * psi[0]
    for n in range(1, N - 1):
        psi[n + 1] = math.sqrt(2.0 / (n + 1.0)) * x * psi[n] - math.sqrt(n / (n + 1.0)) * psi[n - 1]
    I_pos = (psi * wt[None, :]) @ psi.T
    idx = np.arange(N)
    odd_mask = ((idx[:, None] + idx[None, :]) % 2 == 1).astype(float)
    return (2.0 * I_pos * odd_mask).astype(complex)


def ortho_logical_ops(N: int, alpha: float) -> dict[str, np.ndarray]:
    """Loewdin-symmetric orthonormalized logical basis spanning {|+alpha>, |-alpha>}."""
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
    Y = -1j * (np.outer(vp, vm.conj()) - np.outer(vm, vp.conj()))
    return {"I": I, "X": X, "Y": Y, "Z": Z, "vp": vp, "vm": vm, "p": p, "m": m}


def sparse_adjoint_stab_liouvillian(N: int, nbar: float) -> sp.csr_matrix:
    """Sparse row-major superoperator for D^dag[a^2 - nbar]."""
    a = sp.diags(np.sqrt(np.arange(1, N, dtype=float)), 1, format="csr")
    L = (a @ a - nbar * sp.eye(N, format="csr")).tocsr()
    Ld = L.conj().T.tocsr()
    C = (Ld @ L).tocsr()
    I = sp.eye(N, format="csr")
    return (sp.kron(Ld, L.T, format="csr")
            - 0.5 * sp.kron(C, I, format="csr")
            - 0.5 * sp.kron(I, C.T, format="csr")).tocsr()


def mirrahimi_invariants(N: int, nbar: float, T_relax: float = 10.0) -> dict[str, np.ndarray]:
    """Exact Mirrahimi conserved observables J_P = exp(L_stab^dag T_relax)(P_L)."""
    ops, inv = r3.mirrahimi_invariants_fock(N, nbar, T_relax=T_relax)
    out = {"ops": ops}
    for k in ("I", "X", "Y", "Z"):
        M = 0.5 * (inv[k] + inv[k].conj().T)
        out[k] = M
    return out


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


def run_single_mode_readout_audit(
    nbar: float, T: float, env: str, kappa1: float, n_th: float, kappa_phi: float, N: int,
    inv_cache: dict | None = None, sgn_cache: dict | None = None
) -> dict:
    alpha = math.sqrt(nbar)
    inv = inv_cache[(N, nbar)] if inv_cache and (N, nbar) in inv_cache else mirrahimi_invariants(N, nbar, T_relax=6.0)
    if inv_cache is not None:
        inv_cache[(N, nbar)] = inv
    ops = inv["ops"]
    Msgn = sgn_cache[N] if sgn_cache and N in sgn_cache else homodyne_sgn_x_matrix(N)
    if sgn_cache is not None:
        sgn_cache[N] = Msgn
    parity = np.diag([(-1.0) ** k for k in range(N)]).astype(complex)

    # Use exact logical states: (I+Z)/2 = |+><+| and (I+X)/2 = |cat+><cat+|
    rho_p = 0.5 * (ops["I"] + ops["Z"])
    rho_x = 0.5 * (ops["I"] + ops["X"])
    V0 = np.column_stack([rho_p.reshape(-1), rho_x.reshape(-1)])

    L0 = cl.build_liouvillian(N, nbar, K=0.0, kappa2=1.0, kappa1=kappa1, n_th=n_th, kappa_phi=kappa_phi)
    a_sp, ad_sp, _, _, _ = cl.fock_operators(N)
    Hx = (a_sp + ad_sp).tocsr()
    eye_sp = sp.eye(N, format="csr")
    Lx = (-1j * (sp.kron(Hx, eye_sp, format="csr") - sp.kron(eye_sp, Hx.T, format="csr"))).tocsr()
    drive_pref = 0.0 if env == "idle" else (math.pi / (4.0 * alpha * T))

    if env in ("idle", "square"):
        L_tot = L0 + drive_pref * Lx
        V_out = expm_multiply(L_tot * T, V0)
        nsteps = 1
    else:
        # Midpoint exponential splitting (48 steps; verified <1e-9 convergence)
        nsteps = 48
        h = T / nsteps
        V_out = V0.copy()
        for k in range(nsteps):
            tm = (k + 0.5) * h
            eps = drive_pref * envelope_w(env, tm / T)
            V_out = expm_multiply((L0 + eps * Lx) * h, V_out)
    rp = V_out[:, 0].reshape(N, N)
    rx = V_out[:, 1].reshape(N, N)
    tr_err = max(abs(np.trace(rp).real - 1.0), abs(np.trace(rx).real - 1.0))
    sign_x = 1.0 if env == "idle" else -1.0

    surv_p = float(np.trace(ops["I"] @ rp).real)
    surv_x = float(np.trace(ops["I"] @ rx).real)
    leak_p = 1.0 - surv_p
    leak_x = 1.0 - surv_x

    # 1. Raw code-space projection
    z_raw = float(np.trace(ops["Z"] @ rp).real)
    x_raw = sign_x * float(np.trace(ops["X"] @ rx).real)
    pX_raw = 0.5 * (1.0 - z_raw)
    pZ_raw = 0.5 * (1.0 - x_raw)

    # 2. Trace-renormalized code-space projection
    z_norm = z_raw / surv_p
    x_norm = x_raw / surv_x
    pX_norm = 0.5 * (1.0 - z_norm)
    pZ_norm = 0.5 * (1.0 - x_norm)

    # 3. Homodyne quadrature-sign readout (Z) + exact parity (X)
    z_hom = float(np.trace(Msgn @ rp).real)
    x_par = sign_x * float(np.trace(parity @ rx).real)
    pX_hom = 0.5 * (1.0 - z_hom)
    pZ_par = 0.5 * (1.0 - x_par)

    # 4. Exact Mirrahimi conserved observable readout
    z_inv = float(np.trace(inv["Z"] @ rp).real)
    x_inv = sign_x * float(np.trace(inv["X"] @ rx).real)
    pX_inv = 0.5 * (1.0 - z_inv)
    pZ_inv = 0.5 * (1.0 - x_inv)

    return dict(
        nbar=nbar, T=T, env=env, kappa1=kappa1, n_th=n_th, kappa_phi=kappa_phi,
        N=N, nsteps=nsteps, tr_err=tr_err,
        leak_p=leak_p, leak_x=leak_x,
        pX_raw=pX_raw, pX_norm=pX_norm, pX_hom=pX_hom, pX_inv=pX_inv,
        pZ_raw=pZ_raw, pZ_norm=pZ_norm, pZ_par=pZ_par, pZ_inv=pZ_inv,
        hom_ideal_floor=0.5 * float(erfc(math.sqrt(2.0 * nbar))),
        analytic_half_pleak=(kappa_phi / 8.0 + kappa1 * n_th / (8.0 * nbar)),
    )


def origin_barrier_completeness(nbar: float, qc: int, N_full: int = 78) -> dict:
    """Exact projection weight of origin barrier states |0>, |1>, |2> onto parity-adapted SFB V_{qc}."""
    alpha = math.sqrt(nbar)
    a_full, ad_full, _ = r3.fock_ops(N_full)
    Dp = la.expm(alpha * (ad_full - a_full))
    Dm = la.expm(-alpha * (ad_full - a_full))
    even_vecs, odd_vecs = [], []
    for k in range(qc):
        ek = np.zeros(N_full, dtype=complex)
        ek[k] = 1.0
        vp = Dp @ ek
        vm = Dm @ ek
        even_vecs.append(vp + ((-1) ** k) * vm)
        odd_vecs.append(vp - ((-1) ** k) * vm)
    Qe, _ = la.qr(np.column_stack(even_vecs), mode="economic")
    Qo, _ = la.qr(np.column_stack(odd_vecs), mode="economic")
    V = np.hstack([Qe, Qo])

    e0 = np.zeros(N_full, dtype=complex); e0[0] = 1.0
    e1 = np.zeros(N_full, dtype=complex); e1[1] = 1.0
    e2 = np.zeros(N_full, dtype=complex); e2[2] = 1.0
    c0 = float(np.linalg.norm(V.conj().T @ e0) ** 2)
    c1 = float(np.linalg.norm(V.conj().T @ e1) ** 2)
    c2 = float(np.linalg.norm(V.conj().T @ e2) ** 2)

    Q_pois = float(gammaincc(qc, nbar))
    c1_pois = 0.0
    for k in range(qc):
        if k == 0:
            c1_pois += math.exp(-nbar) * nbar
        else:
            c1_pois += math.exp(-nbar) * (nbar ** (k - 1)) / math.factorial(k) * ((k - nbar) ** 2)
    return dict(
        nbar=nbar, qc=qc,
        C0_exact=c0, C1_exact=c1, C2_exact=c2,
        Q_poisson=Q_pois, C1_poisson=c1_pois,
    )


def main():
    t0 = time.time()
    inv_cache, sgn_cache = {}, {}

    print("=== CHECK 1: sgn(x) & Mirrahimi J_Z accuracy ===")
    excited_d1 = []
    for nb, N in [(4, 38), (6, 46), (8, 54)]:
        inv = mirrahimi_invariants(N, nb, T_relax=6.0)
        inv_cache[(N, nb)] = inv
        M = homodyne_sgn_x_matrix(N)
        sgn_cache[N] = M
        rho_p0 = 0.5 * (inv["ops"]["I"] + inv["ops"]["Z"])
        pX_hom_id = 0.5 * (1.0 - float(np.trace(M @ rho_p0).real))
        pX_inv_id = 0.5 * (1.0 - float(np.trace(inv["Z"] @ rho_p0).real))
        exact_erfc = 0.5 * float(erfc(math.sqrt(2.0 * nb)))
        a, ad, _ = r3.fock_ops(N)
        Dp = la.expm(math.sqrt(nb) * (ad - a))
        e1 = np.zeros(N, dtype=complex); e1[1] = 1.0
        d1 = Dp @ e1
        pX_raw_d1 = 0.5 * (1.0 - float(np.vdot(d1, inv["ops"]["Z"] @ d1).real))
        pX_hom_d1 = 0.5 * (1.0 - float(np.vdot(d1, M @ d1).real))
        pX_inv_d1 = 0.5 * (1.0 - float(np.vdot(d1, inv["Z"] @ d1).real))
        excited_d1.append(dict(
            nbar=nb, pX_hom_ideal=pX_hom_id, pX_hom_erfc=exact_erfc,
            pX_raw_d1=pX_raw_d1, pX_hom_d1=pX_hom_d1, pX_inv_d1=pX_inv_d1
        ))
        print(f"n={nb}: ideal |+>: hom={pX_hom_id:.3e} (erfc={exact_erfc:.3e}), inv={pX_inv_id:.2e} | D(a)|1>: raw={pX_raw_d1:.4f}, hom={pX_hom_d1:.3e}, inv={pX_inv_d1:.3e}", flush=True)

    print("\n=== PART A: FOUR-PROTOCOL READOUT AUDIT ===")
    partA = []
    for nb, N in [(4, 38), (6, 46), (8, 54)]:
        res = run_single_mode_readout_audit(nb, 4.0, "idle", 1e-3, 0.02, 2.5e-4, N, inv_cache, sgn_cache)
        partA.append(res)
        print(
            f"IDLE n={nb} T=4 | leak={res['leak_p']:.3e} | "
            f"pX: raw={res['pX_raw']:.3e} norm={res['pX_norm']:.3e} hom={res['pX_hom']:.3e} inv={res['pX_inv']:.3e} | "
            f"pZ: raw={res['pZ_raw']:.3e} norm={res['pZ_norm']:.3e} inv={res['pZ_inv']:.3e}"
        )

    for nb, N, T in [(4, 38, 4.0), (6, 46, 4.0), (8, 54, 4.0)]:
        for noisy in [False, True]:
            k1 = 1e-3 if noisy else 0.0
            nth = 0.02 if noisy else 0.0
            kp = 2.5e-4 if noisy else 0.0
            for env in ["square", "trap01", "hann"]:
                res = run_single_mode_readout_audit(nb, T, env, k1, nth, kp, N, inv_cache, sgn_cache)
                partA.append(res)
                tag = "NZ" if noisy else "NF"
                print(
                    f"Z(pi) {tag} n={nb} T={T:.0f} {env:6s} | leak={res['leak_p']:.3e} | "
                    f"pX: raw={res['pX_raw']:.3e} norm={res['pX_norm']:.3e} hom={res['pX_hom']:.3e} inv={res['pX_inv']:.3e} | "
                    f"pZ: raw={res['pZ_raw']:.3e} norm={res['pZ_norm']:.3e} inv={res['pZ_inv']:.3e}"
                )

    print("\n--- Fast-gate strong-leakage stress test (T=1.5) ---")
    for nb, N, T in [(4, 38, 1.5), (6, 46, 1.5)]:
        for noisy in [False, True]:
            k1 = 1e-3 if noisy else 0.0
            nth = 0.02 if noisy else 0.0
            kp = 2.5e-4 if noisy else 0.0
            for env in ["square", "hann"]:
                res = run_single_mode_readout_audit(nb, T, env, k1, nth, kp, N, inv_cache, sgn_cache)
                partA.append(res)
                tag = "NZ" if noisy else "NF"
                print(
                    f"FAST  {tag} n={nb} T={T:.1f} {env:6s} | leak={res['leak_p']:.3e} | "
                    f"pX: raw={res['pX_raw']:.3e} norm={res['pX_norm']:.3e} hom={res['pX_hom']:.3e} inv={res['pX_inv']:.3e} | "
                    f"pZ: raw={res['pZ_raw']:.3e} norm={res['pZ_norm']:.3e} inv={res['pZ_inv']:.3e}"
                )

    print("\n=== PART B: SHIFTED-FOCK ORIGIN-BARRIER COMPLETENESS THEOREM ===")
    partB = {"curves": {}, "cx_comparison": [], "excited_d1_readout": excited_d1}
    for nb in [2, 4, 6, 8, 10, 12]:
        curve = [origin_barrier_completeness(nb, qc, N_full=78) for qc in range(1, nb + 10)]
        partB["curves"][str(nb)] = curve
        q90 = next(r["qc"] for r in curve if r["C0_exact"] >= 0.90)
        q95 = next(r["qc"] for r in curve if r["C0_exact"] >= 0.95)
        q99 = next(r["qc"] for r in curve if r["C0_exact"] >= 0.99)
        qp95 = next(r["qc"] for r in curve if r["Q_poisson"] >= 0.95)
        print(f"nbar={nb:2d} | C0_exact>=0.90/0.95/0.99 at qc={q90:2d}/{q95:2d}/{q99:2d} | Q_poisson>=0.95 at qc={qp95:2d} (nbar+{qp95-nb})")

    cx_table = [
        (4, [(3, 1.401e-5, 7.945e-5, 0.04288), (5, 7.625e-5, 1.491e-4, 0.04299), (7, 1.092e-4, 1.929e-4, 0.04297), (8, 1.108e-4, 1.959e-4, 0.04297)]),
        (6, [(4, 1.155e-7, 1.128e-6, 0.02929), (6, 6.374e-7, 1.586e-6, 0.02926), (8, 1.350e-6, 2.261e-6, 0.02926), (9, 1.434e-6, 2.431e-6, 0.02926), (10, 1.443e-6, 2.485e-6, 0.02926)]),
        (8, [(4, 1.035e-9, 3.060e-8, 0.02214), (7, 5.090e-9, 3.396e-8, 0.02214), (9, 1.423e-8, 3.970e-8, 0.02214), (11, 1.747e-8, 4.380e-8, 0.02214)]),
    ]
    print("\n--- Exact CX bit-flip convergence vs Origin-Barrier Completeness ---")
    for nb, pts in cx_table:
        p_ref = pts[-1][1]
        for qc, pxc, pxt, pzc in pts:
            ob = origin_barrier_completeness(nb, qc, N_full=78)
            row = dict(pXc=pxc, pXt=pxt, pZc=pzc, frac_pXc=pxc / p_ref, **ob)
            partB["cx_comparison"].append(row)
            print(f"  n={nb} qc={qc:2d} | pXc/ref={pxc/p_ref:6.3f} | C0_exact={ob['C0_exact']:6.4f} | Q_pois={ob['Q_poisson']:6.4f} | C1_exact={ob['C1_exact']:6.4f}")

    out = {"partA_readout_protocols": partA, "partB_sfb_barrier": partB, "runtime_s": time.time() - t0}
    (OUT_DIR / "r4_partAB.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.time()-t0:.1f}s -> {OUT_DIR / 'r4_partAB.json'}")


if __name__ == "__main__":
    main()
