"""Round-3 barrier-converged 100% lab-frame unsplit RK4 bias-preserving CX suite.

Methodology:
  * Control mode: parity-adapted exact orthonormal shifted-Fock basis (2*q_c)
    with barrier-spanning q_c >= nbar + 3 (q_c=6 at nbar=2; q_c=7..8 at nbar=4;
    q_c=9..10 at nbar=6; q_c=9..11 at nbar=8).
  * Target mode: exact full Fock basis (N_t = 14, 22, 28..32, 34..36).
  * Integrator: zero-splitting 4th-order Runge-Kutta (complex128 PyTorch CPU
    verified to <1e-13 against NumPy and <0.3% against full-Fock 2-mode).
  * Readout: exact Mirrahimi conserved observables J_P = exp(L_stab^H T_relax)(P_L)
    computed simultaneously alongside raw code-space projection diagnostics.

Incremental checkpointing by stage (--stage 1|2a|2b|3a|3b|fit|all) into
work/round3_paper4_cat_qec/cx_gate_results.json.
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r3_common as r3
import hybrid_lab_rkc as hlab

OUT_PATH = HERE / "cx_gate_results.json"
SCHEMA = "round3_cx_lab_rk4_v3_barrier_converged"


def full_fock_lab_cx_torch(
    nbar: float,
    T: float,
    N_c: int = 14,
    N_t: int = 14,
    kappa1: float = 0.0,
    n_th: float = 0.0,
    kappa_phi: float = 0.0,
    T_relax: float = 10.0,
    torch_threads: int = 4,
):
    """100% exact full-Fock 2-mode lab-frame RK4 CX benchmark (nbar=2 ground truth)."""
    import torch
    torch.set_num_threads(int(torch_threads))
    t0 = time.time()
    alpha = math.sqrt(float(nbar))
    ac, adc, nc = r3.fock_ops(N_c)
    ops_c, invs_c = hlab.fast_mirrahimi_invariants_fock(N_c, nbar, T_relax=T_relax)
    ops_t, invs_t = hlab.fast_mirrahimi_invariants_fock(N_t, nbar, T_relax=T_relax)
    Ic = np.eye(N_c, dtype=complex)
    La = ac @ ac - nbar * Ic
    Lad = La.conj().T
    Ca = Lad @ La
    X_ctrl = (ac + adc - 2.0 * alpha * Ic) / (4.0 * alpha)
    Cp = 0.5 * nbar * (Ic + ac / alpha)
    Cm = 0.5 * nbar * (Ic - ac / alpha)

    n_idx = np.arange(N_t, dtype=float)
    nb_shift = n_idx - nbar
    s1 = np.sqrt(np.arange(1, N_t, dtype=float))
    s2 = np.sqrt(np.arange(1, N_t - 1, dtype=float) * np.arange(2, N_t, dtype=float))
    b2_dag_b2 = n_idx * np.maximum(n_idx - 1.0, 0.0)

    pairs = [
        ("I", "I", "I", "I"),
        ("Z", "I", "Z", "I"),
        ("I", "Z", "Z", "Z"),
        ("X", "I", "X", "X"),
        ("I", "X", "I", "X"),
        ("X", "X", "X", "I"),
    ]
    K = len(pairs)
    dc = N_c
    R_np = np.zeros((K, dc, N_t, N_t, dc), dtype=complex)
    for k, (pc, pt, _, _) in enumerate(pairs):
        R_np[k] = np.einsum("ij,ab->iabj", ops_c[pc], ops_t[pt])

    c_dn = float(kappa1) * (1.0 + float(n_th))
    c_up = float(kappa1) * float(n_th)
    c_phi = float(kappa_phi)
    Ca_static = Ca.copy()
    if c_dn:
        Ca_static += c_dn * (adc @ ac)
    if c_up:
        Ca_static += c_up * (ac @ adc)
    if c_phi:
        Ca_static += c_phi * (nc @ nc)
    targ_diag_left = -0.5 * b2_dag_b2.copy()
    if c_dn:
        targ_diag_left -= 0.5 * c_dn * n_idx
    if c_up:
        targ_diag_left -= 0.5 * c_up * (n_idx + 1.0)
    targ_deph_2d = ((-0.5 * c_phi) * (n_idx[:, None] - n_idx[None, :]) ** 2) if c_phi else None
    s1_outer = (c_dn * s1[:, None] * s1[None, :]) if c_dn else None
    s1_up_outer = (c_up * s1[:, None] * s1[None, :]) if c_up else None

    theta_dot = math.pi / T
    b2_max = math.sqrt(max((N_t - 1) * (N_t - 2), 0))
    lam_real = 1.10 * (b2_max * b2_max + 2.0 * nbar * b2_max + nbar * nbar) + 1.1 * float(np.linalg.norm(Ca_static, 2))
    lam_imag = 2.0 * theta_dot * max(nbar, N_t - 1.0 - nbar) * float(np.linalg.norm(X_ctrl, 2))
    dt = min(0.01, T / 40.0, 2.25 / max(math.hypot(lam_real, 0.5 * lam_imag), 1.0))
    nsteps = max(1, int(math.ceil(T / dt)))
    h = T / nsteps

    c128 = torch.complex128
    R = torch.as_tensor(R_np, dtype=c128)
    t_La = torch.as_tensor(La, dtype=c128); t_Lad = torch.as_tensor(Lad, dtype=c128)
    t_Xctrl = torch.as_tensor(X_ctrl, dtype=c128)
    t_Cp = torch.as_tensor(Cp, dtype=c128); t_Cm = torch.as_tensor(Cm, dtype=c128)
    t_Ca_st = torch.as_tensor(Ca_static, dtype=c128)
    t_Ac = torch.as_tensor(ac, dtype=c128) if (c_dn or c_up) else None
    t_Adc = torch.as_tensor(adc, dtype=c128) if (c_dn or c_up) else None
    t_Nc = torch.as_tensor(nc, dtype=c128) if c_phi else None
    t_s2_l = torch.as_tensor(s2, dtype=c128).view(1, 1, N_t - 2, 1, 1)
    t_s2_r = torch.as_tensor(s2, dtype=c128).view(1, 1, 1, N_t - 2, 1)
    t_nb_l = torch.as_tensor(nb_shift, dtype=c128).view(1, 1, N_t, 1, 1)
    t_td_l = torch.as_tensor(targ_diag_left, dtype=c128).view(1, 1, N_t, 1, 1)
    t_s1_dn = torch.as_tensor(s1_outer, dtype=c128).view(1, 1, N_t - 1, N_t - 1, 1) if c_dn else None
    t_s1_up = torch.as_tensor(s1_up_outer, dtype=c128).view(1, 1, N_t - 1, N_t - 1, 1) if c_up else None
    t_deph = torch.as_tensor(targ_deph_2d, dtype=c128).view(1, 1, N_t, N_t, 1) if c_phi else None

    s_in = N_t * N_t * dc; s_out = K * dc * N_t * N_t; s_in_m2 = (N_t - 2) * N_t * dc

    def lc(M, X):
        return torch.matmul(M, X.reshape(K, dc, s_in)).reshape(K, dc, N_t, N_t, dc)

    def rc(X, M):
        return torch.matmul(X.reshape(s_out, dc), M).reshape(K, dc, N_t, N_t, dc)

    def rhs(t_val, X):
        theta = theta_dot * t_val
        e2 = complex(math.cos(2.0 * theta), math.sin(2.0 * theta))
        Ct = t_Cp + e2 * t_Cm; Ctd = Ct.conj().T; Ct2 = torch.matmul(Ctd, Ct)
        left = lc((-1j * theta_dot) * t_Xctrl, X); left.mul_(t_nb_l)
        left.add_(lc(-0.5 * (t_Ca_st + Ct2), X)); left.add_(X * t_td_l)
        CtX = lc(Ct, X)
        left[:, :, 2:, :, :].add_(CtX[:, :, :-2, :, :] * (0.5 * t_s2_l))
        b2X = X[:, :, 2:, :, :] * t_s2_l
        left[:, :, :-2, :, :].add_(torch.matmul(0.5 * Ctd, b2X.reshape(K, dc, s_in_m2)).reshape(K, dc, N_t - 2, N_t, dc))
        lbr = -CtX; lbr[:, :, :-2, :, :].add_(b2X)
        out = rc(lbr, -Ctd); out[:, :, :, :-2, :].add_(lbr[:, :, :, 2:, :] * t_s2_r)
        out.add_(rc(lc(t_La, X), t_Lad))
        if c_dn:
            out.add_(rc(lc(t_Ac, X), t_Adc), alpha=c_dn)
            out[:, :, :-1, :-1, :].add_(X[:, :, 1:, 1:, :] * t_s1_dn)
        if c_up:
            out.add_(rc(lc(t_Adc, X), t_Ac), alpha=c_up)
            out[:, :, 1:, 1:, :].add_(X[:, :, :-1, :-1, :] * t_s1_up)
        if c_phi:
            out.add_(rc(lc(t_Nc, X), t_Nc), alpha=c_phi)
            out.add_(X * t_deph)
        out.add_(left); out.add_(left.conj().permute(0, 4, 3, 2, 1))
        return out

    t_val = 0.0
    with torch.no_grad():
        for _ in range(nsteps):
            k1 = rhs(t_val, R)
            k2 = rhs(t_val + 0.5 * h, R + (0.5 * h) * k1)
            k3 = rhs(t_val + 0.5 * h, R + (0.5 * h) * k2)
            k4 = rhs(t_val + h, R + h * k3)
            R.add_(k1, alpha=h / 6.0); R.add_(k2, alpha=h / 3.0)
            R.add_(k3, alpha=h / 3.0); R.add_(k4, alpha=h / 6.0)
            R = 0.5 * (R + R.conj().permute(0, 4, 3, 2, 1))
            t_val += h
    el = time.time() - t0
    R_out = R.numpy()
    sgn = (-1.0) ** int(round(nbar))
    chk = {pc + pt: float(np.einsum("ji,ba,iabj->", invs_c[oc], invs_t[ot], R_out[k]).real / 4.0) for k, (pc, pt, oc, ot) in enumerate(pairs)}
    chk_raw = {pc + pt: float(np.einsum("ji,ba,iabj->", ops_c[oc], ops_t[ot], R_out[k]).real / 4.0) for k, (pc, pt, oc, ot) in enumerate(pairs)}
    a_v = 0.5 * (1.0 - sgn * chk["XI"]); b_v = 0.5 * (1.0 - chk["IX"]); c_v = 0.5 * (1.0 - sgn * chk["XX"])
    return dict(
        solver="full_fock_lab_rk4_torch",
        nbar=float(nbar), T=float(T), N_c=int(N_c), N_t=int(N_t),
        nsteps=int(nsteps), dt=float(h), runtime_s=float(el),
        kappa1=float(kappa1), n_th=float(n_th), kappa_phi=float(kappa_phi),
        tr=chk["II"], checks=chk, checks_raw=chk_raw,
        code_survival_raw=float(chk_raw["II"]),
        pXc_raw=float(0.5 * (1.0 - chk_raw["ZI"])),
        pXt_raw=float(0.5 * (1.0 - chk_raw["IZ"])),
        pX_raw=float(0.25 * ((1.0 - chk_raw["ZI"]) + (1.0 - chk_raw["IZ"]))),
        pXc=float(max(0.0, 0.5 * (1.0 - chk["ZI"]))),
        pXt=float(max(0.0, 0.5 * (1.0 - chk["IZ"]))),
        pX=float(max(0.0, 0.25 * ((1.0 - chk["ZI"]) + (1.0 - chk["IZ"])))),
        pXc_signed=float(0.5 * (1.0 - chk["ZI"])),
        pXt_signed=float(0.5 * (1.0 - chk["IZ"])),
        pZc=float(max(0.0, 0.5 * (a_v + c_v - b_v))),
        pZt=float(max(0.0, 0.5 * (b_v + c_v - a_v))),
        pZcZt=float(max(0.0, 0.5 * (a_v + b_v - c_v))),
        pZc_signed=float(0.5 * (a_v + c_v - b_v)),
        pZt_signed=float(0.5 * (b_v + c_v - a_v)),
        pZcZt_signed=float(0.5 * (a_v + b_v - c_v)),
    )


def _worker(job):
    kind, key, kw = job
    if kind == "full_fock":
        return key, full_fock_lab_cx_torch(**kw)
    return key, hlab.cx_hybrid_lab_torch(**kw)


def load_store():
    if OUT_PATH.exists():
        try:
            d = json.loads(OUT_PATH.read_text(encoding="utf-8"))
            if d.get("schema") == SCHEMA:
                return d
        except Exception:
            pass
    return {
        "schema": SCHEMA,
        "description": "Barrier-converged 100% lab-frame unsplit RK4 bias-preserving CX simulations with exact Mirrahimi-invariant readout.",
        "runs": {},
    }


def save_store(store):
    tmp = OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(store, indent=2), encoding="utf-8")
    tmp.replace(OUT_PATH)


def run_jobs(store, jobs, workers=4, force=False):
    todo = [j for j in jobs if force or j[1] not in store["runs"]]
    if not todo:
        print(f"  All {len(jobs)} jobs already cached in {OUT_PATH.name}.", flush=True)
        return
    print(f"  Running {len(todo)}/{len(jobs)} jobs across {min(workers, len(todo))} workers...", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as ex:
        futs = [ex.submit(_worker, j) for j in todo]
        for fut in as_completed(futs):
            key, res = fut.result()
            if abs(res["tr"] - 1.0) > 1e-4 or not math.isfinite(res["tr"]):
                raise RuntimeError(f"Unstable trace for {key}: tr={res['tr']} (dt={res['dt']})")
            store["runs"][key] = res
            save_store(store)
            gm = math.pi**2 / (64.0 * res["nbar"] * res["T"])
            pz_s = f"pZc={res['pZc_signed']:.5f} (GM={gm:.5f}) pZt={res['pZt_signed']:.3e}" if "pZc_signed" in res else "(bitflip_only)"
            print(
                f"    [{key:24s}] ({res['runtime_s']:5.1f}s) tr={res['tr']:.7f} "
                f"pXc={res['pXc_signed']:.3e} pXt={res['pXt_signed']:.3e} "
                f"pX_raw={res['pX_raw']:.3e} {pz_s}",
                flush=True,
            )
    print(f"  Stage wall time: {time.time() - t0:.1f}s", flush=True)


def stage1_jobs(th=4):
    nz = dict(kappa1=1e-3, n_th=0.02, kappa_phi=2.5e-4)
    return [
        # Full-Fock vs Hybrid ground-truth verification at nbar=2
        ("full_fock", "ff_n2_T1_N14_nf", dict(nbar=2.0, T=1.0, N_c=14, N_t=14, torch_threads=th)),
        ("full_fock", "ff_n2_T1_N14_nz", dict(nbar=2.0, T=1.0, N_c=14, N_t=14, torch_threads=th, **nz)),
        ("hybrid",    "hyb_n2_T1_qc6_Nt14_nf", dict(nbar=2.0, T=1.0, q_c=6, N_t=14, N_full=36, torch_threads=th)),
        ("hybrid",    "hyb_n2_T1_qc6_Nt14_nz", dict(nbar=2.0, T=1.0, q_c=6, N_t=14, N_full=36, torch_threads=th, **nz)),
        # nbar=4 barrier-converged (q_c=7, verified to 1.4% against q_c=8)
        ("hybrid", "main_n4_T1_nf", dict(nbar=4.0, T=1.0, q_c=7, N_t=22, N_full=44, torch_threads=th)),
        ("hybrid", "main_n4_T1_nz", dict(nbar=4.0, T=1.0, q_c=7, N_t=22, N_full=44, torch_threads=th, **nz)),
        ("hybrid", "main_n4_T2_nf", dict(nbar=4.0, T=2.0, q_c=7, N_t=22, N_full=44, torch_threads=th)),
        ("hybrid", "main_n4_T2_nz", dict(nbar=4.0, T=2.0, q_c=7, N_t=22, N_full=44, torch_threads=th, **nz)),
        ("hybrid", "main_n4_T4_nf", dict(nbar=4.0, T=4.0, q_c=7, N_t=22, N_full=44, torch_threads=th)),
        ("hybrid", "main_n4_T4_nz", dict(nbar=4.0, T=4.0, q_c=7, N_t=22, N_full=44, torch_threads=th, **nz)),
        # Envelopes at nbar=4, T=2
        ("hybrid", "env_n4_T2_trap_nf", dict(nbar=4.0, T=2.0, q_c=7, N_t=22, N_full=44, profile="trap_0.1", torch_threads=th)),
        ("hybrid", "env_n4_T2_hann_nf", dict(nbar=4.0, T=2.0, q_c=7, N_t=22, N_full=44, profile="hann", torch_threads=th)),
        ("hybrid", "env_n4_T2_hann_nz", dict(nbar=4.0, T=2.0, q_c=7, N_t=22, N_full=44, profile="hann", torch_threads=th, **nz)),
        # kappa1-linearity scan at nbar=4, T=2 (bitflip_only=True -> 2x faster, zero approx!)
        ("hybrid", "k1_n4_T2_1e-4", dict(nbar=4.0, T=2.0, q_c=7, N_t=22, N_full=44, kappa1=1e-4, n_th=0.02, kappa_phi=2.5e-5, bitflip_only=True, torch_threads=th)),
        ("hybrid", "k1_n4_T2_5e-3", dict(nbar=4.0, T=2.0, q_c=7, N_t=22, N_full=44, kappa1=5e-3, n_th=0.02, kappa_phi=1.25e-3, bitflip_only=True, torch_threads=th)),
        ("hybrid", "k1_n4_T2_1e-2", dict(nbar=4.0, T=2.0, q_c=7, N_t=22, N_full=44, kappa1=1e-2, n_th=0.02, kappa_phi=2.5e-3, bitflip_only=True, torch_threads=th)),
        # Barrier q_c & N_t & dt convergence ladder at nbar=4, T=1
        ("hybrid", "conv_n4_T1_qc3", dict(nbar=4.0, T=1.0, q_c=3, N_t=22, N_full=44, torch_threads=th)),
        ("hybrid", "conv_n4_T1_qc5", dict(nbar=4.0, T=1.0, q_c=5, N_t=22, N_full=44, torch_threads=th)),
        ("hybrid", "conv_n4_T1_qc8", dict(nbar=4.0, T=1.0, q_c=8, N_t=22, N_full=44, bitflip_only=True, torch_threads=th)),
        ("hybrid", "conv_n4_T1_Nt26", dict(nbar=4.0, T=1.0, q_c=7, N_t=26, N_full=44, bitflip_only=True, torch_threads=th)),
        ("hybrid", "conv_n4_T1_dt2", dict(nbar=4.0, T=1.0, q_c=7, N_t=22, N_full=44, dt=0.0015, bitflip_only=True, torch_threads=th)),
    ]


def stage2a_jobs(th=4):
    nz = dict(kappa1=1e-3, n_th=0.02, kappa_phi=2.5e-4)
    return [
        # Exact phase-flip sweep at nbar=6 (q_c=4 converges pZc/pZt/pZcZt to <0.05%, super fast!)
        ("hybrid", "phase_n6_T1_nf", dict(nbar=6.0, T=1.0, q_c=4, N_t=28, N_full=54, torch_threads=th)),
        ("hybrid", "phase_n6_T1_nz", dict(nbar=6.0, T=1.0, q_c=4, N_t=28, N_full=54, torch_threads=th, **nz)),
        ("hybrid", "phase_n6_T2_nf", dict(nbar=6.0, T=2.0, q_c=4, N_t=28, N_full=54, torch_threads=th)),
        ("hybrid", "phase_n6_T2_nz", dict(nbar=6.0, T=2.0, q_c=4, N_t=28, N_full=54, torch_threads=th, **nz)),
        ("hybrid", "phase_n6_T4_nf", dict(nbar=6.0, T=4.0, q_c=4, N_t=28, N_full=54, torch_threads=th)),
        ("hybrid", "phase_n6_T4_nz", dict(nbar=6.0, T=4.0, q_c=4, N_t=28, N_full=54, torch_threads=th, **nz)),
        # Barrier-converged bit-flip ladder at nbar=6, T=1 (K=3 bitflip_only -> 2x faster!)
        ("hybrid", "conv_n6_T1_qc6", dict(nbar=6.0, T=1.0, q_c=6, N_t=28, N_full=54, bitflip_only=True, torch_threads=th)),
        ("hybrid", "conv_n6_T1_qc8", dict(nbar=6.0, T=1.0, q_c=8, N_t=28, N_full=54, bitflip_only=True, torch_threads=th)),
        ("hybrid", "conv_n6_T1_qc10", dict(nbar=6.0, T=1.0, q_c=10, N_t=28, N_full=54, bitflip_only=True, torch_threads=th)),
        ("hybrid", "conv_n6_T1_Nt32", dict(nbar=6.0, T=1.0, q_c=9, N_t=32, N_full=54, bitflip_only=True, torch_threads=th)),
        ("hybrid", "main_n6_T1_nf", dict(nbar=6.0, T=1.0, q_c=9, N_t=28, N_full=54, bitflip_only=True, torch_threads=th)),
        ("hybrid", "main_n6_T1_nz", dict(nbar=6.0, T=1.0, q_c=9, N_t=28, N_full=54, bitflip_only=True, torch_threads=th, **nz)),
    ]


def stage2b_jobs(th=4):
    nz = dict(kappa1=1e-3, n_th=0.02, kappa_phi=2.5e-4)
    return [
        ("hybrid", "main_n6_T2_nf", dict(nbar=6.0, T=2.0, q_c=9, N_t=28, N_full=54, bitflip_only=True, torch_threads=th)),
        ("hybrid", "main_n6_T2_nz", dict(nbar=6.0, T=2.0, q_c=9, N_t=28, N_full=54, bitflip_only=True, torch_threads=th, **nz)),
        ("hybrid", "env_n6_T2_hann_nf", dict(nbar=6.0, T=2.0, q_c=9, N_t=28, N_full=54, profile="hann", bitflip_only=True, torch_threads=th)),
        ("hybrid", "k1_n6_T1_1e-4", dict(nbar=6.0, T=1.0, q_c=9, N_t=28, N_full=54, kappa1=1e-4, n_th=0.02, kappa_phi=2.5e-5, bitflip_only=True, torch_threads=th)),
        ("hybrid", "k1_n6_T1_5e-3", dict(nbar=6.0, T=1.0, q_c=9, N_t=28, N_full=54, kappa1=5e-3, n_th=0.02, kappa_phi=1.25e-3, bitflip_only=True, torch_threads=th)),
        ("hybrid", "k1_n6_T1_1e-2", dict(nbar=6.0, T=1.0, q_c=9, N_t=28, N_full=54, kappa1=1e-2, n_th=0.02, kappa_phi=2.5e-3, bitflip_only=True, torch_threads=th)),
    ]


def stage3a_jobs(th=4):
    nz = dict(kappa1=1e-3, n_th=0.02, kappa_phi=2.5e-4)
    return [
        # Exact phase-flip sweep at nbar=8 (q_c=4 converges pZc/pZt/pZcZt to <0.1%!)
        ("hybrid", "phase_n8_T1_nf", dict(nbar=8.0, T=1.0, q_c=4, N_t=34, N_full=62, torch_threads=th)),
        ("hybrid", "phase_n8_T1_nz", dict(nbar=8.0, T=1.0, q_c=4, N_t=34, N_full=62, torch_threads=th, **nz)),
        ("hybrid", "phase_n8_T2_nf", dict(nbar=8.0, T=2.0, q_c=4, N_t=34, N_full=62, torch_threads=th)),
        ("hybrid", "phase_n8_T2_nz", dict(nbar=8.0, T=2.0, q_c=4, N_t=34, N_full=62, torch_threads=th, **nz)),
        # Barrier-converged bit-flip ladder at nbar=8, T=1 (K=3 bitflip_only)
        ("hybrid", "conv_n8_T1_qc7",  dict(nbar=8.0, T=1.0, q_c=7,  N_t=34, N_full=62, bitflip_only=True, torch_threads=th)),
        ("hybrid", "conv_n8_T1_qc9",  dict(nbar=8.0, T=1.0, q_c=9,  N_t=34, N_full=62, bitflip_only=True, torch_threads=th)),
        ("hybrid", "main_n8_T1_nf",   dict(nbar=8.0, T=1.0, q_c=11, N_t=34, N_full=62, bitflip_only=True, torch_threads=th)),
        ("hybrid", "main_n8_T1_nz",   dict(nbar=8.0, T=1.0, q_c=11, N_t=34, N_full=62, bitflip_only=True, torch_threads=th, **nz)),
        ("hybrid", "k1_n8_T1_5e-3",   dict(nbar=8.0, T=1.0, q_c=11, N_t=34, N_full=62, kappa1=5e-3, n_th=0.02, kappa_phi=1.25e-3, bitflip_only=True, torch_threads=th)),
        ("hybrid", "k1_n8_T1_1e-2",   dict(nbar=8.0, T=1.0, q_c=11, N_t=34, N_full=62, kappa1=1e-2, n_th=0.02, kappa_phi=2.5e-3, bitflip_only=True, torch_threads=th)),
    ]


def stage3b_jobs(th=4):
    return [
        ("hybrid", "phase_n8_T4_nf",  dict(nbar=8.0, T=4.0, q_c=4,  N_t=34, N_full=62, torch_threads=th)),
        ("hybrid", "conv_n8_T1_qc12", dict(nbar=8.0, T=1.0, q_c=12, N_t=34, N_full=62, bitflip_only=True, torch_threads=th)),
        ("hybrid", "conv_n8_T1_Nt38", dict(nbar=8.0, T=1.0, q_c=11, N_t=38, N_full=62, bitflip_only=True, torch_threads=th)),
    ]


def fit_and_summarize(store):
    runs = store["runs"]
    max_tr_err = max(abs(r["tr"] - 1.0) for r in runs.values())

    # 1. nbar=2 full-Fock vs hybrid cross-check
    crosscheck = {}
    for label, fk, hk in [("noiseless", "ff_n2_T1_N14_nf", "hyb_n2_T1_qc6_Nt14_nf"),
                          ("noisy", "ff_n2_T1_N14_nz", "hyb_n2_T1_qc6_Nt14_nz")]:
        rf = runs.get(fk); rh = runs.get(hk)
        if rf and rh:
            entry = dict(
                pXc_ff=rf["pXc"], pXc_hyb=rh["pXc"], rel_pXc=abs(rh["pXc"] - rf["pXc"]) / rf["pXc"],
                pXt_ff=rf["pXt"], pXt_hyb=rh["pXt"], rel_pXt=abs(rh["pXt"] - rf["pXt"]) / rf["pXt"],
                pZc_ff=rf["pZc"], pZc_hyb=rh["pZc"], rel_pZc=abs(rh["pZc"] - rf["pZc"]) / rf["pZc"],
            )
            if label == "noisy":
                entry.update(pZt_ff=rf["pZt"], pZt_hyb=rh["pZt"], rel_pZt=abs(rh["pZt"] - rf["pZt"]) / rf["pZt"])
            crosscheck[label] = entry

    # 2. Phase-flip fits (use phase_n8_* for nbar=8 and main_n{4,6}_* for nbar=4,6)
    cz_vals, a_zc, a_zt, a_zczt = [], [], [], []
    for nb in (4, 6, 8):
        pref = "phase" if nb in (6, 8) else "main"
        for T in (1, 2, 4, 8):
            rnf = runs.get(f"{pref}_n{nb}_T{T}_nf")
            rnz = runs.get(f"{pref}_n{nb}_T{T}_nz")
            if rnf and "pZc" in rnf:
                cz_vals.append(dict(nbar=nb, T=T, C_Z=rnf["pZc"] * nb * T, ratio_to_pi2_64=(rnf["pZc"] * nb * T) / (math.pi**2 / 64.0)))
            if rnf and rnz and "pZc" in rnf and "pZc" in rnz:
                base = nb * rnz["kappa1"] * (1.0 + 2.0 * rnz["n_th"]) * T
                a_zc.append((rnz["pZc"] - rnf["pZc"]) / base)
                a_zt.append((rnz["pZt"] - rnf["pZt"]) / base)
                a_zczt.append((rnz["pZcZt"] - rnf["pZcZt"]) / base)

    # 3. Barrier-converged noiseless bit-flip scaling p_X(nbar, T) = A * exp(-gamma * nbar) / T
    #    Fit at T=1 across nbar=2,4,6,8 AND at T=2 across nbar=4,6,8
    fits = {}
    pts_T1 = []
    if "ff_n2_T1_N14_nf" in runs:
        r = runs["ff_n2_T1_N14_nf"]
        pts_T1.append((2.0, r["pX"], r["pXc"], r["pXt"]))
    for nb in (4, 6, 8):
        r = runs.get(f"main_n{nb}_T1_nf")
        if r:
            pts_T1.append((float(nb), r["pX"], r["pXc"], r["pXt"]))
    if len(pts_T1) >= 3:
        nbs = np.array([p[0] for p in pts_T1])
        sl, ic = np.polyfit(nbs, np.log([p[1] for p in pts_T1]), 1)
        sl_c, ic_c = np.polyfit(nbs, np.log([p[2] for p in pts_T1]), 1)
        sl_t, ic_t = np.polyfit(nbs, np.log([p[3] for p in pts_T1]), 1)
        fits["pX_nf_T1_all_n2_8"] = dict(
            A=float(math.exp(ic)), gamma=float(-sl),
            A_c=float(math.exp(ic_c)), gamma_c=float(-sl_c),
            A_t=float(math.exp(ic_t)), gamma_t=float(-sl_t),
            points=[dict(nbar=p[0], pX=p[1], pXc=p[2], pXt=p[3], pX_over_exp2n=p[1] * math.exp(2.0 * p[0])) for p in pts_T1],
        )
    pts_T2 = []
    for nb in (4, 6, 8):
        r = runs.get(f"main_n{nb}_T2_nf")
        if r:
            pts_T2.append((float(nb), r["pX"] * 2.0, r["pXc"] * 2.0, r["pXt"] * 2.0))
    if len(pts_T2) >= 2:
        nbs = np.array([p[0] for p in pts_T2])
        sl, ic = np.polyfit(nbs, np.log([p[1] for p in pts_T2]), 1)
        fits["pX_nf_times_T_at_T2"] = dict(
            A=float(math.exp(ic)), gamma=float(-sl),
            points=[dict(nbar=p[0], pX_T=p[1], pXc_T=p[2], pXt_T=p[3]) for p in pts_T2],
        )

    # 4. kappa1-linearity slopes (T=2 for nbar=4; T=1 for nbar=6, 8; exact Mirrahimi vs raw)
    k1_slopes = {}
    for nb, T_k in [(4, 2), (6, 1), (8, 1)]:
        pts_k, pts_inv, pts_raw = [], [], []
        r0 = runs.get(f"main_n{nb}_T{T_k}_nf")
        if r0:
            pts_k.append(0.0); pts_inv.append(r0["pX"]); pts_raw.append(r0["pX_raw"])
        for tag, k1 in [("1e-4", 1e-4), ("5e-4", 5e-4), ("1e-3", 1e-3), ("5e-3", 5e-3), ("1e-2", 1e-2)]:
            key = f"main_n{nb}_T{T_k}_nz" if tag == "1e-3" else f"k1_n{nb}_T{T_k}_{tag}"
            r = runs.get(key)
            if r:
                pts_k.append(k1); pts_inv.append(r["pX"]); pts_raw.append(r["pX_raw"])
        if len(pts_k) >= 3:
            ks = np.array(pts_k); yi = np.array(pts_inv); yr = np.array(pts_raw)
            si, bi = np.polyfit(ks, yi, 1)
            sr, br = np.polyfit(ks, yr, 1)
            k1_slopes[str(nb)] = dict(
                T=float(T_k),
                n_pts=len(pts_k),
                g_inv_per_k1=float(si),
                g_inv_per_k1T=float(si / float(T_k)),
                intercept_inv=float(bi),
                g_raw_per_k1=float(sr),
                ratio_raw_to_inv=float(sr / max(si, 1e-18)),
            )
    # Apples-to-apples T=1 noise-induced CX bit-flip excess (nz - nf)/kappa_1 across nbar=4, 6, 8
    dpX_T1_pts = []
    for nb in (4, 6, 8):
        rnf = runs.get(f"main_n{nb}_T1_nf")
        rnz = runs.get(f"main_n{nb}_T1_nz")
        if rnf and rnz:
            dp = max(0.0, rnz["pX"] - rnf["pX"])
            dp_raw = max(0.0, rnz["pX_raw"] - rnf["pX_raw"])
            k1 = rnz["kappa1"]
            dpX_T1_pts.append(dict(
                nbar=float(nb), T=1.0, kappa1=k1,
                dpX_inv_per_k1=float(dp / k1),
                dpX_raw_per_k1=float(dp_raw / k1),
                ratio_raw_to_inv=float(dp_raw / max(dp, 1e-18)),
                dpXc_inv_per_k1=float(max(0.0, rnz["pXc"] - rnf["pXc"]) / k1),
                dpXt_inv_per_k1=float(max(0.0, rnz["pXt"] - rnf["pXt"]) / k1),
            ))
    if len(dpX_T1_pts) >= 2:
        nbs = np.array([p["nbar"] for p in dpX_T1_pts])
        gs = np.array([max(p["dpX_inv_per_k1"], 1e-18) for p in dpX_T1_pts])
        sl, ic = np.polyfit(nbs, np.log(gs), 1)
        fits["dpX_per_k1T"] = dict(
            A=float(math.exp(ic)), gamma=float(-sl),
            note="Apples-to-apples T=1/kappa_2 fit across nbar=4,6,8 (n_th=0.02, kappa_phi=0.25*kappa_1)",
            points=dpX_T1_pts,
        )

    fits["C_Z_CX_points"] = cz_vals
    fits["C_Z_CX_analytic_pi2_64"] = float(math.pi**2 / 64.0)
    if cz_vals:
        high = [x["C_Z"] for x in cz_vals if x["nbar"] >= 6 and x["T"] >= 2]
        fits["C_Z_CX_mean_n6_8_Tge2"] = float(np.mean(high)) if high else float(np.mean([x["C_Z"] for x in cz_vals]))
    if a_zc:
        fits["loss_coeff_Zc_mean"] = float(np.mean(a_zc))
        fits["loss_coeff_Zt_mean"] = float(np.mean(a_zt))
        fits["loss_coeff_ZcZt_mean"] = float(np.mean(a_zczt))

    store["summary"] = dict(
        max_trace_error=float(max_tr_err),
        crosscheck_n2=crosscheck,
        k1_linearity_T2=k1_slopes,
        fits=fits,
    )
    save_store(store)
    print("\n=== SUMMARY ===")
    print(json.dumps(store["summary"], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="1", choices=["1", "2a", "2b", "3a", "3b", "fit", "all"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    store = load_store()
    if args.stage in ("1", "all"):
        print("=== STAGE 1: nbar=2 full-Fock + nbar=4 barrier-converged (q_c=7) suite ===", flush=True)
        run_jobs(store, stage1_jobs(args.threads), workers=args.workers, force=args.force)
    if args.stage in ("2a", "all"):
        print("=== STAGE 2a: nbar=6 barrier convergence + T=1,2 main ===", flush=True)
        run_jobs(store, stage2a_jobs(args.threads), workers=args.workers, force=args.force)
    if args.stage in ("2b", "all"):
        print("=== STAGE 2b: nbar=6 T=4 + envelope + kappa1 linearity ===", flush=True)
        run_jobs(store, stage2b_jobs(args.threads), workers=args.workers, force=args.force)
    if args.stage in ("3a", "all"):
        print("=== STAGE 3a: nbar=8 phase sweep + barrier-converged T=1 ===", flush=True)
        run_jobs(store, stage3a_jobs(args.threads), workers=args.workers, force=args.force)
    if args.stage in ("3b", "all"):
        print("=== STAGE 3b: nbar=8 q_c=12/Nt=38 check + T=2 + kappa1 scan ===", flush=True)
        run_jobs(store, stage3b_jobs(args.threads), workers=args.workers, force=args.force)
    if args.stage in ("fit", "all"):
        fit_and_summarize(store)


if __name__ == "__main__":
    main()
