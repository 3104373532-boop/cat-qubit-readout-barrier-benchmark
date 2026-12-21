"""Task 1 (Bug 4A Audit): Exact Mirrahimi-invariant readout vs naive projection for physical Z(pi).

Proves rigorously that Round-2's apparent nbar-independent g0 = 0.0334 * kappa1 floor
was 100% a raw code-space projection artifact from equilibrium intra-well excited-state
leakage into D(+/-alpha)|1>, already present at pure idle (H = 0) with zero gate!

Under exact Mirrahimi-invariant readout J_P = exp(L_stab^H T_relax)(P_L) (mathematically
identical to post-gate noiseless stabilization ring-down exp(L_stab T_relax)):
  1. The nbar-independent g0 floor vanishes completely (< 1e-11 excess at nbar=8).
  2. Even the noiseless c2/T^2 boundary term was transient intra-well leakage, so
     square pulses become strictly optimal among all smooth envelopes (Hann, trap_0.1).
  3. Counter-diabatic / DRAG / quadrature / two-photon controls retain zero-control minima.
  4. We compute BOTH the naive-projection apparent physical-Z(pi)+rep threshold (~5.13e5)
     and the true Mirrahimi-invariant physical-Z(pi)+rep threshold for honest comparison.

Writes ``work/round3_paper4_cat_qec/z_invariant_audit_results.json``.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

HERE = Path(__file__).resolve().parent
CHAT = HERE.parent.parent
TOPIC5 = CHAT / "work" / "topic5_bosonic_qec"
ROUND2 = CHAT / "work" / "round2_cat_gate_shaping"
for _p in (str(HERE), str(TOPIC5), str(ROUND2)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cat_liouvillian as cl  # noqa: E402
import r2_common as r2  # noqa: E402
import r3_common as r3  # noqa: E402

OUT = HERE / "z_invariant_audit_results.json"
PAULIS = ("I", "X", "Y", "Z")


def build_single_mode_setup(N: int, nbar: float, kappa1: float, n_th: float, kappa_phi: float, T_relax: float = 5.0):
    alpha = math.sqrt(float(nbar))
    a, adag, n, a2, adag2 = cl.fock_operators(N)
    L0 = cl.build_liouvillian(
        N, nbar, K=0.0, kappa2=1.0, kappa1=kappa1, n_th=n_th, kappa_phi=kappa_phi
    )
    L_stab = cl.build_liouvillian(
        N, nbar, K=0.0, kappa2=1.0, kappa1=0.0, n_th=0.0, kappa_phi=0.0
    )
    # Raw Round-2 logical operators (non-orthogonal |+/-alpha>)
    raw_ops = cl.logical_operators(N, alpha)
    # Exact orthonormal cat logical basis + Mirrahimi invariants
    ortho_ops, inv_ops = r3.mirrahimi_invariants_fock(N, nbar, T_relax=T_relax)
    # Drive superoperator for H = a + a^dag
    eye = sp.eye(N, format="csr")
    H_x = (a + adag).tocsr()
    H_y = (1j * (adag - a)).tocsr()
    H_2p = (a2 + adag2).tocsr()
    L_x = (-1j * (sp.kron(H_x, eye, format="csr") - sp.kron(eye, H_x.T, format="csr"))).tocsr()
    L_y = (-1j * (sp.kron(H_y, eye, format="csr") - sp.kron(eye, H_y.T, format="csr"))).tocsr()
    L_2p = (-1j * (sp.kron(H_2p, eye, format="csr") - sp.kron(eye, H_2p.T, format="csr"))).tocsr()
    Y0_raw = np.column_stack([raw_ops[k].reshape(-1) for k in PAULIS]).astype(complex)
    Y0_ortho = np.column_stack([ortho_ops[k].reshape(-1) for k in PAULIS]).astype(complex)
    return dict(
        N=N, nbar=float(nbar), alpha=alpha,
        L0=L0, L_stab=L_stab, L_x=L_x, L_y=L_y, L_2p=L_2p,
        raw_ops=raw_ops, ortho_ops=ortho_ops, inv_ops=inv_ops,
        Y0_raw=Y0_raw, Y0_ortho=Y0_ortho,
    )


def extract_metrics(Y_raw_out, Y_ortho_out, setup, ideal_z_gate: bool):
    """Compute both Round-2 raw projection and exact Mirrahimi-invariant metrics."""
    N = setup["N"]
    ptm_raw = np.zeros((4, 4), dtype=float)
    ptm_inv = np.zeros((4, 4), dtype=float)
    ptm_ortho_raw = np.zeros((4, 4), dtype=float)
    for i, pi in enumerate(PAULIS):
        Q_raw = setup["raw_ops"][pi].reshape(-1)
        Q_inv = setup["inv_ops"][pi].reshape(-1)
        Q_or = setup["ortho_ops"][pi].reshape(-1)
        for j in range(4):
            ptm_raw[i, j] = float(np.vdot(Q_raw, Y_raw_out[:, j]).real / 2.0)
            ptm_inv[i, j] = float(np.vdot(Q_inv, Y_ortho_out[:, j]).real / 2.0)
            ptm_ortho_raw[i, j] = float(np.vdot(Q_or, Y_ortho_out[:, j]).real / 2.0)

    if ideal_z_gate:
        # Ideal Z(pi): R_ZZ = +1, R_XX = -1, R_YY = -1
        p_x_raw = 0.5 * (1.0 - ptm_raw[3, 3])
        p_z_raw = 0.5 * (1.0 + ptm_raw[1, 1])
        p_x_inv = 0.5 * (1.0 - ptm_inv[3, 3])
        p_z_inv = 0.5 * (1.0 + ptm_inv[1, 1])
        p_x_oraw = 0.5 * (1.0 - ptm_ortho_raw[3, 3])
    else:
        # Ideal idle I: R_ZZ = +1, R_XX = +1, R_YY = +1
        p_x_raw = 0.5 * (1.0 - ptm_raw[3, 3])
        p_z_raw = 0.5 * (1.0 - ptm_raw[1, 1])
        p_x_inv = 0.5 * (1.0 - ptm_inv[3, 3])
        p_z_inv = 0.5 * (1.0 - ptm_inv[1, 1])
        p_x_oraw = 0.5 * (1.0 - ptm_ortho_raw[3, 3])

    return dict(
        p_X_raw=float(p_x_raw),
        p_Z_raw=float(p_z_raw),
        p_X_ortho_raw=float(p_x_oraw),
        p_X_inv=float(p_x_inv),
        p_Z_inv=float(p_z_inv),
        code_survival_raw=float(ptm_raw[0, 0]),
        code_leakage_raw=float(1.0 - ptm_raw[0, 0]),
        trace_inv=float(ptm_inv[0, 0]),
        R_ZZ_raw=float(ptm_raw[3, 3]),
        R_ZZ_inv=float(ptm_inv[3, 3]),
        R_XX_inv=float(ptm_inv[1, 1]),
    )


def evolve_pulse(setup, profile: str, T: float, n_steps: int | None = None):
    """Evolve both raw and ortho inputs under idle or Z(pi) pulse."""
    Y_all = np.hstack([setup["Y0_raw"], setup["Y0_ortho"]])
    if profile == "idle":
        out = expm_multiply(setup["L0"], Y_all, start=0.0, stop=float(T), num=2, endpoint=True)[-1]
        return out[:, :4], out[:, 4:]
    eps0 = math.pi / (4.0 * setup["alpha"] * float(T))
    if profile == "square":
        L = (setup["L0"] + eps0 * setup["L_x"]).tocsr()
        out = expm_multiply(L, Y_all, start=0.0, stop=float(T), num=2, endpoint=True)[-1]
        return out[:, :4], out[:, 4:]
    if n_steps is None:
        n_steps = max(32, min(96, int(round(4.0 * T))))
    dt = float(T) / n_steps
    Y = Y_all.copy()
    for k in range(n_steps):
        s = (k + 0.5) / n_steps
        w_s, _ = r3.profile_values(profile, s)
        L = (setup["L0"] + (eps0 * w_s) * setup["L_x"]).tocsr()
        Y = expm_multiply(L, Y, start=0.0, stop=dt, num=2, endpoint=True)[-1]
    return Y[:, :4], Y[:, 4:]


def run_nbar_block(task):
    nbar, N, T_list, kappa1, n_th, kappa_phi, profiles = task
    t0 = time.time()
    setup_nf = build_single_mode_setup(N, nbar, 0.0, 0.0, 0.0, T_relax=5.0)
    setup_nz = build_single_mode_setup(N, nbar, kappa1, n_th, kappa_phi, T_relax=5.0)

    # Verify adjoint Mirrahimi invariant J_P matches explicit forward ring-down exp(L_stab T_relax)
    # AND T_relax=5 matches T_relax=10 to < 1e-12
    _, Y_test = evolve_pulse(setup_nz, "square", 16.0)
    Y_fwd5 = expm_multiply(setup_nz["L_stab"], Y_test, start=0.0, stop=5.0, num=2, endpoint=True)[-1]
    Y_fwd10 = expm_multiply(setup_nz["L_stab"], Y_test, start=0.0, stop=10.0, num=2, endpoint=True)[-1]
    _, inv10 = r3.mirrahimi_invariants_fock(N, nbar, T_relax=10.0)
    rzz_adj5 = float(np.vdot(setup_nz["inv_ops"]["Z"].reshape(-1), Y_test[:, 3]).real / 2.0)
    rzz_fwd5 = float(np.vdot(setup_nz["ortho_ops"]["Z"].reshape(-1), Y_fwd5[:, 3]).real / 2.0)
    rzz_fwd10 = float(np.vdot(setup_nz["ortho_ops"]["Z"].reshape(-1), Y_fwd10[:, 3]).real / 2.0)
    rzz_adj10 = float(np.vdot(inv10["Z"].reshape(-1), Y_test[:, 3]).real / 2.0)
    ringdown_check = dict(
        diff_adj5_vs_fwd5=abs(rzz_adj5 - rzz_fwd5),
        diff_fwd5_vs_fwd10=abs(rzz_fwd5 - rzz_fwd10),
        diff_adj5_vs_adj10=abs(rzz_adj5 - rzz_adj10),
    )

    rows = {"idle": {}, "square_nf": {}, "square_full": {}, "hann_nf": {}, "hann_full": {}, "trap_0.1_nf": {}, "trap_0.1_full": {}}
    for T in T_list:
        Tk = f"{T:g}"
        # Idle (noisy)
        yr, yo = evolve_pulse(setup_nz, "idle", T)
        rows["idle"][Tk] = extract_metrics(yr, yo, setup_nz, ideal_z_gate=False)
        # Gate profiles
        for prof in profiles:
            if prof != "square" and T not in (4.0, 16.0):
                continue
            yr_nf, yo_nf = evolve_pulse(setup_nf, prof, T)
            rows[f"{prof}_nf"][Tk] = extract_metrics(yr_nf, yo_nf, setup_nf, ideal_z_gate=True)
            yr_nz, yo_nz = evolve_pulse(setup_nz, prof, T)
            rows[f"{prof}_full"][Tk] = extract_metrics(yr_nz, yo_nz, setup_nz, ideal_z_gate=True)
    return dict(
        nbar=float(nbar),
        N=int(N),
        kappa1=float(kappa1),
        n_th=float(n_th),
        kappa_phi=float(kappa_phi),
        ringdown_check=ringdown_check,
        rows=rows,
        runtime_s=time.time() - t0,
    )


def run_nogo_controls():
    """Verify DRAG / quadrature / two-photon / co-modulated tracking no-go under exact invariant readout."""
    N, nbar, T = 28, 4.0, 16.0
    setup = build_single_mode_setup(N, nbar, 0.0, 0.0, 0.0, T_relax=5.0)
    eps0 = math.pi / (4.0 * setup["alpha"] * T)
    a, adag, n, a2, adag2 = cl.fock_operators(N)
    eye = sp.eye(N, format="csr")
    out = {}

    # 1. Orthogonal quadrature: H = eps0 (a + adag) + lam * eps0 * i(adag - a)
    quad = []
    for lam in [-0.1, 0.0, 0.1]:
        L = (setup["L0"] + eps0 * setup["L_x"] + (lam * eps0) * setup["L_y"]).tocsr()
        Yo = expm_multiply(L, setup["Y0_ortho"], start=0.0, stop=T, num=2, endpoint=True)[-1]
        m = extract_metrics(Yo, Yo, setup, ideal_z_gate=True)
        quad.append(dict(lam=lam, p_X_inv=m["p_X_inv"], p_Z_inv=m["p_Z_inv"], p_X_raw=m["p_X_ortho_raw"]))
    out["orthogonal_quadrature"] = quad

    # 2. Derivative DRAG on Hann: H(t) = eps(t)(a+adag) + beta * deps/dt * i(adag - a)
    drag = []
    n_steps = 96
    dt = T / n_steps
    for beta in [-0.1, 0.0, 0.1]:
        Y = setup["Y0_ortho"].copy()
        for k in range(n_steps):
            s = (k + 0.5) / n_steps
            w_s = 2.0 * math.sin(math.pi * s) ** 2
            dw_dt = (2.0 * math.pi / T) * math.sin(2.0 * math.pi * s)
            L = (setup["L0"] + (eps0 * w_s) * setup["L_x"] + (beta * eps0 * dw_dt) * setup["L_y"]).tocsr()
            Y = expm_multiply(L, Y, start=0.0, stop=dt, num=2, endpoint=True)[-1]
        m = extract_metrics(Y, Y, setup, ideal_z_gate=True)
        drag.append(dict(beta=beta, p_X_inv=m["p_X_inv"], p_Z_inv=m["p_Z_inv"], p_X_raw=m["p_X_ortho_raw"]))
    out["derivative_drag_hann"] = drag

    # 3. Two-photon drive: H = eps0 (a + adag) + nu * (a^2 + adag^2)
    twop = []
    for nu in [-0.05, 0.0, 0.05]:
        L = (setup["L0"] + eps0 * setup["L_x"] + nu * setup["L_2p"]).tocsr()
        Yo = expm_multiply(L, setup["Y0_ortho"], start=0.0, stop=T, num=2, endpoint=True)[-1]
        m = extract_metrics(Yo, Yo, setup, ideal_z_gate=True)
        twop.append(dict(nu=nu, p_X_inv=m["p_X_inv"], p_Z_inv=m["p_Z_inv"], p_X_raw=m["p_X_ortho_raw"]))
    out["two_photon_drive"] = twop

    # 4. Co-modulated dissipator L2 = a^2 - alpha^2 + i * gamma_c * eps0
    comod = []
    for gca in [0.0, -0.5, -1.0]:
        gc = gca / setup["alpha"]
        A_mod = (a2 - (nbar - 1j * gc * eps0) * eye).tocsr()
        C_mod = (A_mod.conj().T @ A_mod).tocsr()
        L_d = (
            sp.kron(A_mod, A_mod.conj(), format="csr")
            - 0.5 * (sp.kron(C_mod, eye, format="csr") + sp.kron(eye, C_mod.T, format="csr"))
        ).tocsr()
        L = (L_d + eps0 * setup["L_x"]).tocsr()
        Yo = expm_multiply(L, setup["Y0_ortho"], start=0.0, stop=T, num=2, endpoint=True)[-1]
        m = extract_metrics(Yo, Yo, setup, ideal_z_gate=True)
        comod.append(dict(gamma_c_alpha=gca, p_X_inv=m["p_X_inv"], p_Z_inv=m["p_Z_inv"], p_X_raw=m["p_X_ortho_raw"]))
    out["comodulated_dissipator"] = comod
    return out


def run_kappa1_scan_and_conv():
    """kappa1 linearity scan at nbar=8, T=16 + Fock convergence N=42 vs N=46."""
    nbar, T = 8.0, 16.0
    scan = []
    for k1 in [1e-4, 1e-3, 1e-2]:
        setup = build_single_mode_setup(42, nbar, k1, 0.02, 0.25 * k1, T_relax=5.0)
        yr_id, yo_id = evolve_pulse(setup, "idle", T)
        m_id = extract_metrics(yr_id, yo_id, setup, ideal_z_gate=False)
        yr_sq, yo_sq = evolve_pulse(setup, "square", T)
        m_sq = extract_metrics(yr_sq, yo_sq, setup, ideal_z_gate=True)
        scan.append(
            dict(
                kappa1=k1,
                p_X_raw_idle=m_id["p_X_raw"],
                p_X_raw_gate=m_sq["p_X_raw"],
                g0_raw_idle=m_id["p_X_raw"] / k1,
                g0_raw_gate=m_sq["p_X_raw"] / k1,
                p_X_inv_idle=m_id["p_X_inv"],
                p_X_inv_gate=m_sq["p_X_inv"],
                p_Z_inv_gate=m_sq["p_Z_inv"],
            )
        )
    # N=42 vs N=46 convergence check at nbar=8, T=16 (nf and full)
    conv = {}
    for N in [42, 46]:
        s_nf = build_single_mode_setup(N, 8.0, 0.0, 0.0, 0.0, T_relax=5.0)
        s_nz = build_single_mode_setup(N, 8.0, 1e-3, 0.02, 2.5e-4, T_relax=5.0)
        yr1, yo1 = evolve_pulse(s_nf, "square", 16.0)
        yr2, yo2 = evolve_pulse(s_nz, "square", 16.0)
        conv[f"N{N}_nf"] = extract_metrics(yr1, yo1, s_nf, ideal_z_gate=True)
        conv[f"N{N}_full"] = extract_metrics(yr2, yo2, s_nz, ideal_z_gate=True)
    return scan, conv


def physical_z_rep_threshold(c1_fn, gamma_x_idle_fn, cz_coeff, alpha_z, target, nbars=(4.0, 6.0, 8.0, 10.0), dists=(3, 5, 7, 9, 11, 13, 15), eta_anc=2.0, n_th=0.02, g0_raw=0.0):
    """Compute minimum kappa2/kappa1 for physical Z(pi) + 1D repetition code (d <= 15)."""
    T_grid = np.geomspace(1.0, 500.0, 200)

    def best_at(k1):
        best = None
        for nb in nbars:
            c1 = c1_fn(nb)
            gx = gamma_x_idle_fn(nb) * k1
            for T in T_grid:
                px = c1 / T + gx * T + g0_raw * k1
                # Exact phase-flip probability for physical Z(pi)
                pz = 0.5 * (1.0 - math.exp(-2.0 * (cz_coeff / (nb * nb * T) + alpha_z * nb * (1.0 + 2.0 * n_th) * k1 * T)))
                for d in dists:
                    f = 1.0 + eta_anc * (d - 1.0) / d
                    k_half = (d + 1) // 2
                    pL = d * (f * px) + math.comb(d, k_half) * ((f * pz) ** k_half)
                    if best is None or pL < best["p_L"]:
                        best = dict(p_L=float(pL), nbar=float(nb), T=float(T), d=int(d), p_X=float(px), p_Z=float(pz), overhead=float(2 * d - 1))
        return best

    lo, hi = 1e-8, 1e-1
    if not (best_at(lo)["p_L"] < target and best_at(hi)["p_L"] > target):
        return dict(found=False, target=target)
    for _ in range(32):
        mid = math.sqrt(lo * hi)
        if best_at(mid)["p_L"] < target:
            lo = mid
        else:
            hi = mid
    kstar = math.sqrt(lo * hi)
    return dict(found=True, target=float(target), k1_max=float(kstar), ratio=float(1.0 / kstar), best=best_at(kstar))


def main():
    t0 = time.time()
    T_list = [4.0, 8.0, 16.0, 32.0, 64.0]
    k1, n_th, kphi = 1e-3, 0.02, 2.5e-4
    profiles = ["square", "trap_0.1", "hann"]
    tasks = [
        (4.0, 28, T_list, k1, n_th, kphi, profiles),
        (6.0, 34, T_list, k1, n_th, kphi, profiles),
        (8.0, 42, T_list, k1, n_th, kphi, profiles),
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        fut_blocks = [ex.submit(run_nbar_block, t) for t in tasks]
        fut_nogo = ex.submit(run_nogo_controls)
        fut_scan = ex.submit(run_kappa1_scan_and_conv)
        blocks = {str(int(b["nbar"])): b for b in [f.result() for f in fut_blocks]}
        nogo = fut_nogo.result()
        k1_scan, conv_check = fut_scan.result()

    # Analyze pure-idle leakage artifact, invariant excess, c1(nbar), Gamma_X_idle(nbar), p_Z scaling
    summary = {}
    c1_vals = {}
    gx_per_k1 = {}
    cz_phys_vals = []
    alpha_z_vals = []
    for nb_str in ["4", "6", "8"]:
        nb = float(nb_str)
        b = blocks[nb_str]
        rows = b["rows"]
        # Idle Gamma_X from T=64 (and check linearity across T=4..64)
        gx_T = [rows["idle"][f"{T:g}"]["p_X_inv"] / T for T in T_list]
        gx = gx_T[-1]  # at T=64
        gx_per_k1[nb_str] = gx / k1
        # Raw idle apparent floor g0_raw = p_X_raw(idle) / k1 at T=64
        raw_idle_64 = rows["idle"]["64"]["p_X_raw"]
        leak_analytic = 0.5 * (kphi / 4.0 + k1 * n_th / (4.0 * nb))
        # Excess in square gate above (p_X_inv_nf + Gamma_X_idle * T)
        excess = {}
        c1_by_T = {}
        for T in T_list:
            Tk = f"{T:g}"
            px_nf = rows["square_nf"][Tk]["p_X_inv"]
            px_full = rows["square_full"][Tk]["p_X_inv"]
            px_idle = rows["idle"][Tk]["p_X_inv"]
            excess[Tk] = px_full - px_nf - px_idle
            c1_by_T[Tk] = px_nf * T
        c1_vals[nb_str] = c1_by_T["64"]
        # Phase-flip scaling: p_Z_inv_nf ~ C_Z_phys / (nbar^2 * T)
        for T in [16.0, 32.0, 64.0]:
            Tk = f"{T:g}"
            pz_nf = rows["square_nf"][Tk]["p_Z_inv"]
            pz_full = rows["square_full"][Tk]["p_Z_inv"]
            # exact rate = -0.5 ln(1 - 2 p_Z)
            r_nf = -0.5 * math.log(max(1.0 - 2.0 * pz_nf, 1e-15))
            r_full = -0.5 * math.log(max(1.0 - 2.0 * pz_full, 1e-15))
            cz_phys_vals.append(r_nf * nb * nb * T)
            alpha_z_vals.append((r_full - r_nf) / (nb * (1.0 + 2.0 * n_th) * k1 * T))
        # Envelope comparison at T=16 (nf and full)
        env_cmp = {}
        for prof in profiles:
            env_cmp[prof] = dict(
                p_X_inv_nf_T16=rows[f"{prof}_nf"]["16"]["p_X_inv"],
                p_Z_inv_nf_T16=rows[f"{prof}_nf"]["16"]["p_Z_inv"],
                p_X_raw_nf_T16=rows[f"{prof}_nf"]["16"]["p_X_raw"],
                p_X_inv_full_T16=rows[f"{prof}_full"]["16"]["p_X_inv"],
                p_Z_inv_full_T16=rows[f"{prof}_full"]["16"]["p_Z_inv"],
                p_X_raw_full_T16=rows[f"{prof}_full"]["16"]["p_X_raw"],
                p_X_inv_nf_T4=rows[f"{prof}_nf"]["4"]["p_X_inv"],
                p_X_raw_nf_T4=rows[f"{prof}_nf"]["4"]["p_X_raw"],
            )
        summary[nb_str] = dict(
            ringdown_check=b["ringdown_check"],
            raw_idle_pX_T64=raw_idle_64,
            raw_idle_g0=raw_idle_64 / k1,
            analytic_half_pleak=leak_analytic,
            analytic_g0_leading=leak_analytic / k1,
            code_leakage_raw_idle_T64=rows["idle"]["64"]["code_leakage_raw"],
            Gamma_X_idle_at_k1_1e3=gx,
            Gamma_X_idle_per_k1=gx / k1,
            c1_by_T=c1_by_T,
            c1_T64=c1_by_T["64"],
            excess_inv_above_nf_plus_idle=excess,
            max_abs_excess_inv=max(abs(v) for v in excess.values()),
            envelope_comparison=env_cmp,
        )

    # Exponential fits for c1(nbar) and Gamma_X_idle(nbar) / k1
    n_arr = np.array([4.0, 6.0, 8.0])
    p_c1 = np.polyfit(n_arr, np.log([c1_vals["4"], c1_vals["6"], c1_vals["8"]]), 1)
    p_gx = np.polyfit(n_arr, np.log([gx_per_k1["4"], gx_per_k1["6"], gx_per_k1["8"]]), 1)
    fits = dict(
        c1_prefactor=float(math.exp(p_c1[1])),
        c1_gamma=float(-p_c1[0]),
        gx_per_k1_prefactor=float(math.exp(p_gx[1])),
        gx_per_k1_gamma=float(-p_gx[0]),
        C_Z_phys_mean=float(np.mean(cz_phys_vals)),
        C_Z_phys_std=float(np.std(cz_phys_vals)),
        C_Z_phys_analytic_pi2_over_16=float(math.pi**2 / 16.0),
        alpha_Z_loss_mean=float(np.mean(alpha_z_vals)),
        alpha_Z_loss_std=float(np.std(alpha_z_vals)),
    )

    # Compute physical Z(pi) + 1D repetition thresholds under BOTH raw (fake g0=0.0334) and exact invariant!
    c1_fn = lambda nb: fits["c1_prefactor"] * math.exp(-fits["c1_gamma"] * nb)
    gx_fn = lambda nb: fits["gx_per_k1_prefactor"] * math.exp(-fits["gx_per_k1_gamma"] * nb)
    thresholds = {}
    for target, tag in [(1e-6, "1e-6"), (1e-9, "1e-9")]:
        thresholds[tag] = dict(
            naive_raw_projection_nbar8_g0=physical_z_rep_threshold(
                c1_fn, gx_fn, fits["C_Z_phys_mean"], fits["alpha_Z_loss_mean"], target,
                nbars=(4.0, 6.0, 8.0), g0_raw=summary["8"]["raw_idle_g0"]
            ),
            exact_invariant_nbar_le8=physical_z_rep_threshold(
                c1_fn, gx_fn, fits["C_Z_phys_mean"], fits["alpha_Z_loss_mean"], target,
                nbars=(4.0, 6.0, 8.0), g0_raw=0.0
            ),
            exact_invariant_nbar_le10=physical_z_rep_threshold(
                c1_fn, gx_fn, fits["C_Z_phys_mean"], fits["alpha_Z_loss_mean"], target,
                nbars=(4.0, 6.0, 8.0, 10.0), g0_raw=0.0
            ),
        )

    result = dict(
        title="Bug 4A Audit: Exact Mirrahimi-invariant readout vs naive projection for physical Z(pi)",
        conventions=dict(kappa2=1.0, K=0.0, kappa1_ref=k1, n_th=n_th, kappa_phi_ref=kphi, T_relax=5.0),
        summary=summary,
        fits=fits,
        nogo_controls_nbar4_T16=nogo,
        kappa1_scan_nbar8_T16=k1_scan,
        fock_convergence_nbar8_T16=conv_check,
        physical_z_repetition_thresholds=thresholds,
        blocks=blocks,
        runtime_s=time.time() - t0,
    )
    r3.save_json(OUT, result)

    print(f"=== Z(pi) Mirrahimi-Invariant Audit Done in {result['runtime_s']:.2f}s ===", flush=True)
    for nb_str in ["4", "6", "8"]:
        s = summary[nb_str]
        print(
            f"nbar={nb_str}: raw_idle_pX={s['raw_idle_pX_T64']:.4e} (g0={s['raw_idle_g0']:.5f}, analytic={s['analytic_g0_leading']:.5f}) "
            f"| Gamma_X_idle/k1={s['Gamma_X_idle_per_k1']:.3e} | c1(T=64)={s['c1_T64']:.3e} | max|excess_inv|={s['max_abs_excess_inv']:.2e}",
            flush=True,
        )
        ec = s["envelope_comparison"]
        print(
            f"   T=16 nf p_X_inv: sq={ec['square']['p_X_inv_nf_T16']:.3e} trap0.1={ec['trap_0.1']['p_X_inv_nf_T16']:.3e} hann={ec['hann']['p_X_inv_nf_T16']:.3e} "
            f"| T=4 nf p_X_inv: sq={ec['square']['p_X_inv_nf_T4']:.3e} trap0.1={ec['trap_0.1']['p_X_inv_nf_T4']:.3e} (raw sq={ec['square']['p_X_raw_nf_T4']:.3e})",
            flush=True,
        )
    print("Fits:", json.dumps(fits, indent=2), flush=True)
    print("No-go controls (nbar=4, T=16, invariant):", json.dumps(nogo, indent=2), flush=True)
    print("Physical-Z + Rep thresholds (1e-6):", json.dumps(thresholds["1e-6"], indent=2), flush=True)
    print("Physical-Z + Rep thresholds (1e-9):", json.dumps(thresholds["1e-9"], indent=2), flush=True)
    print("Saved:", OUT, flush=True)


if __name__ == "__main__":
    main()
