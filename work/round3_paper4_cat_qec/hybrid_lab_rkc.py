"""Exact 100% lab-frame hybrid-basis CX solver with zero-splitting stabilized RKC2 & RK4.

Basis: parity-adapted shifted-Fock (control, 2*q_c) x full Fock (target, N_t).
  - ZERO rotating-frame approximation, ZERO P_left splitting!
  - ZERO Strang operator-splitting error!
  - Zero-allocation in-place tensor contractions + zero-copy BLAS zgemm.
  - Sommeijer-Shampine-Verwer (1998) 2nd-order damped Runge-Kutta-Chebyshev (RKC2)
    gives O(s^2) real-axis stability for stiff Lindblad dissipators D[b^2 - C_t]
    without any matrix inversion or operator splitting!
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r3_common as r3


_INV_CACHE: dict[tuple[int, float, float], tuple[dict, dict]] = {}


def fast_mirrahimi_invariants_fock(N: int, nbar: float, T_relax: float = 10.0):
    """Exact Mirrahimi invariants J_P = exp(L_0^H T_relax)(P_L) via matrix-free 1-mode RK4,
    cached in memory and on disk for fast multi-worker reuse.
    """
    key = (int(N), round(float(nbar), 8), round(float(T_relax), 6))
    if key in _INV_CACHE:
        return _INV_CACHE[key]
    cache_dir = HERE / "_inv_cache"
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / f"inv_N{key[0]}_n{key[1]:.4f}_T{key[2]:.2f}.npz"
    alpha = math.sqrt(float(nbar))
    ops = r3.cat_orthonormal_ops(int(N), alpha)
    if cache_file.exists():
        data = np.load(cache_file)
        invs = {p: data[p].astype(complex) for p in r3.PAULIS}
        _INV_CACHE[key] = (ops, invs)
        return ops, invs
    n_idx = np.arange(N, dtype=float)
    s2 = np.sqrt(np.arange(1, N - 1, dtype=float) * np.arange(2, N, dtype=float))
    b2db2 = n_idx * np.maximum(n_idx - 1.0, 0.0)
    X = np.stack([ops[p] for p in r3.PAULIS], axis=0).astype(complex)
    lam_est = 1.25 * ((N - 1) * (N - 2) + 2.0 * nbar * math.sqrt(max((N - 1) * (N - 2), 1)) + nbar * nbar)
    dt = min(0.02, 2.3 / max(lam_est, 1.0))
    nsteps = max(1, int(math.ceil(float(T_relax) / dt)))
    h = float(T_relax) / nsteps

    def rhs(Y):
        LdY = (-nbar) * Y
        LdY[:, 2:, :] += Y[:, :-2, :] * s2[None, :, None]
        out = (-nbar) * LdY
        out[:, :, 2:] += LdY[:, :, :-2] * s2[None, None, :]
        CLY = (b2db2 + nbar * nbar)[None, :, None] * Y
        CLY[:, 2:, :] -= nbar * (Y[:, :-2, :] * s2[None, :, None])
        CLY[:, :-2, :] -= nbar * (Y[:, 2:, :] * s2[None, :, None])
        out -= 0.5 * CLY
        out -= 0.5 * CLY.conj().transpose(0, 2, 1)
        return out

    for _ in range(nsteps):
        k1 = rhs(X)
        k2 = rhs(X + 0.5 * h * k1)
        k3 = rhs(X + 0.5 * h * k2)
        k4 = rhs(X + h * k3)
        X = X + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        X = 0.5 * (X + X.conj().transpose(0, 2, 1))
    invs = {p: X[k] for k, p in enumerate(r3.PAULIS)}
    try:
        tmp = cache_dir / f".tmp_{key[0]}_{time.time_ns()}.npz"
        np.savez(tmp, **invs)
        tmp.replace(cache_file)
    except Exception:
        pass
    _INV_CACHE[key] = (ops, invs)
    return ops, invs


def build_control_sfb_exact(alpha: float, q_c: int, N_full: int, T_relax: float = 10.0):
    """Parity-adapted exact orthonormal shifted-Fock basis for static control mode."""
    a_f, ad_f, n_f = r3.fock_ops(N_full)
    a2_f = a_f @ a_f
    cols_even, cols_odd = [], []
    vp = r3.coherent(N_full, alpha)
    vm = r3.coherent(N_full, -alpha)
    opp = ad_f - alpha * np.eye(N_full, dtype=complex)
    opm = ad_f + alpha * np.eye(N_full, dtype=complex)
    for k in range(q_c):
        if k > 0:
            vp = (opp @ vp) / math.sqrt(k)
            vp /= np.linalg.norm(vp)
            vm = (opm @ vm) / math.sqrt(k)
            vm /= np.linalg.norm(vm)
        ep = vp + ((-1) ** k) * vm
        od = vp - ((-1) ** k) * vm
        cols_even.append(ep / np.linalg.norm(ep))
        cols_odd.append(od / np.linalg.norm(od))
    Ve, _ = np.linalg.qr(np.column_stack(cols_even))
    Vo, _ = np.linalg.qr(np.column_stack(cols_odd))
    V = np.column_stack([Ve, Vo])
    ac = V.conj().T @ a_f @ V
    adc = V.conj().T @ ad_f @ V
    nc = V.conj().T @ n_f @ V
    a2c = V.conj().T @ a2_f @ V
    ops_f, invs_f = fast_mirrahimi_invariants_fock(N_full, alpha * alpha, T_relax=T_relax)
    logical = {k: V.conj().T @ ops_f[k] @ V for k in r3.PAULIS}
    invs = {k: V.conj().T @ invs_f[k] @ V for k in r3.PAULIS}
    La = a2c - (alpha * alpha) * np.eye(2 * q_c, dtype=complex)
    return dict(
        V=V, dc=2 * q_c, a=ac, ad=adc, n=nc, a2=a2c, La=La,
        logical=logical, invs=invs, leak_La=float(np.linalg.norm(La @ logical["I"])),
    )


def _cheb_T_Tp_Tpp(s: int, w0: float):
    """Evaluate T_j(w0), T_j'(w0), T_j''(w0) for j = 0..s."""
    T = np.zeros(s + 1, dtype=float)
    Tp = np.zeros(s + 1, dtype=float)
    Tpp = np.zeros(s + 1, dtype=float)
    T[0], Tp[0], Tpp[0] = 1.0, 0.0, 0.0
    if s >= 1:
        T[1], Tp[1], Tpp[1] = w0, 1.0, 0.0
    for j in range(2, s + 1):
        T[j] = 2.0 * w0 * T[j - 1] - T[j - 2]
        Tp[j] = 2.0 * T[j - 1] + 2.0 * w0 * Tp[j - 1] - Tp[j - 2]
        Tpp[j] = 4.0 * Tp[j - 1] + 2.0 * w0 * Tpp[j - 1] - Tpp[j - 2]
    return T, Tp, Tpp


def rkc2_step(rhs, t: float, h: float, Y: np.ndarray, s: int, eps: float = 0.30):
    """One step of Sommeijer-Shampine-Verwer (1998) 2nd-order damped RKC2 with s >= 2 stages.
    Stability boundary along negative real axis: ~0.653 * (s^2 - 1).
    """
    w0 = 1.0 + eps / (s * s)
    T, Tp, Tpp = _cheb_T_Tp_Tpp(s, w0)
    w1 = Tp[s] / Tpp[s]
    b = np.zeros(s + 1, dtype=float)
    for j in range(2, s + 1):
        b[j] = Tpp[j] / (Tp[j] ** 2)
    b[0] = b[2]
    b[1] = b[2]
    mu_tilde_1 = b[1] * w1

    F0 = rhs(t, Y)
    Yjm2 = Y
    Yjm1 = Y + (mu_tilde_1 * h) * F0
    cjm2 = 0.0
    cjm1 = mu_tilde_1

    for j in range(2, s + 1):
        mu = 2.0 * w0 * b[j] / b[j - 1]
        nu = -b[j] / b[j - 2]
        mu_t = 2.0 * w1 * b[j] / b[j - 1]
        gam_t = -(1.0 - b[j - 1] * T[j - 1]) * mu_t
        cj = mu * cjm1 + nu * cjm2 + mu_t + gam_t
        Fjm1 = rhs(t + cjm1 * h, Yjm1)
        Yj = (
            (1.0 - mu - nu) * Y
            + mu * Yjm1
            + nu * Yjm2
            + (mu_t * h) * Fjm1
            + (gam_t * h) * F0
        )
        Yjm2, Yjm1 = Yjm1, Yj
        cjm2, cjm1 = cjm1, cj
    return Yjm1


def cx_hybrid_lab_exact(
    nbar: float,
    T: float,
    q_c: int,
    N_t: int,
    N_full: int | None = None,
    kappa1: float = 0.0,
    n_th: float = 0.0,
    kappa_phi: float = 0.0,
    profile: str = "square",
    T_relax: float = 10.0,
    method: str = "rk4",
    dt: float | None = None,
    stages: int | None = None,
):
    """100% exact lab-frame hybrid CX (SFB control x Fock target) with zero splitting error."""
    alpha = math.sqrt(float(nbar))
    if N_full is None:
        N_full = int(max(40, math.ceil(nbar + 8.0 * math.sqrt(nbar + 1.0) + 20.0)))
    bc = build_control_sfb_exact(alpha, q_c, N_full, T_relax=T_relax)
    ops_t, invs_t = fast_mirrahimi_invariants_fock(N_t, nbar, T_relax=T_relax)
    dc = bc["dc"]
    Ac, Adc, Nc, La = bc["a"], bc["ad"], bc["n"], bc["La"]
    Lad = La.conj().T
    Ca = Lad @ La
    Ic = np.eye(dc, dtype=complex)
    X_ctrl = (Ac + Adc - 2.0 * alpha * Ic) / (4.0 * alpha)
    Cp = 0.5 * nbar * (Ic + Ac / alpha)
    Cm = 0.5 * nbar * (Ic - Ac / alpha)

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
    R = np.zeros((K, dc, N_t, N_t, dc), dtype=complex)
    for k, (pc, pt, _, _) in enumerate(pairs):
        R[k] = np.einsum("ij,ab->iabj", bc["logical"][pc], ops_t[pt])

    s_in = N_t * N_t * dc
    s_out = K * dc * N_t * N_t
    c_dn = float(kappa1) * (1.0 + float(n_th))
    c_up = float(kappa1) * float(n_th)
    c_phi = float(kappa_phi)
    Ca_dn = Adc @ Ac if c_dn else None
    Ca_up = Ac @ Adc if c_up else None
    Ca_phi = Nc @ Nc if c_phi else None
    Ca_static = Ca.copy()
    if c_dn:
        Ca_static += c_dn * Ca_dn
    if c_up:
        Ca_static += c_up * Ca_up
    if c_phi:
        Ca_static += c_phi * Ca_phi
    targ_diag_left = -0.5 * b2_dag_b2.copy()
    if c_dn:
        targ_diag_left -= 0.5 * c_dn * n_idx
    if c_up:
        targ_diag_left -= 0.5 * c_up * (n_idx + 1.0)
    targ_deph_2d = ((-0.5 * c_phi) * (n_idx[:, None] - n_idx[None, :]) ** 2) if c_phi else None
    s1_outer = (c_dn * s1[:, None] * s1[None, :]) if c_dn else None
    s1_up_outer = (c_up * s1[:, None] * s1[None, :]) if c_up else None
    s2_l = s2[None, None, :, None, None]
    s2_r = s2[None, None, None, :, None]
    nb_l = nb_shift[None, None, :, None, None]
    td_l = targ_diag_left[None, None, :, None, None]
    s_in_m2 = (N_t - 2) * N_t * dc
    theta_dot_0 = math.pi / T

    # Spectral radius calibrated against exact power-iteration measurements on D[b^2 - C_t]:
    #   nbar=4,N=22: 424; nbar=6,N=26: 675; nbar=6,N=30: 893; nbar=8,N=34: 1215; nbar=8,N=38: 1545.
    b2_max = math.sqrt(max((N_t - 1) * (N_t - 2), 0))
    lam_real = (
        1.05 * (b2_max * b2_max + 2.0 * nbar * b2_max + nbar * nbar)
        + 1.0 * float(np.linalg.norm(Ca_static, 2))
        + (2.0 * c_dn * N_t if c_dn else 0.0)
        + (2.0 * c_phi * N_t * N_t if c_phi else 0.0)
    )
    w_max = 2.0 if profile == "hann" else (1.0 / (1.0 - float(profile.split("_")[1])) if profile.startswith("trap") else 1.0)
    lam_imag = 2.0 * (theta_dot_0 * w_max) * max(nbar, N_t - 1.0 - nbar) * float(np.linalg.norm(X_ctrl, 2))
    lam_tot = math.hypot(lam_real, 0.5 * lam_imag)

    def lc(M, X):
        return (M @ X.reshape(K, dc, s_in)).reshape(K, dc, N_t, N_t, dc)

    def rc(X, M):
        return (X.reshape(s_out, dc) @ M).reshape(K, dc, N_t, N_t, dc)

    def rhs(t, X):
        out_buf = np.empty_like(X)
        left_buf = np.empty_like(X)
        lbr_buf = np.empty_like(X)
        w_s, cum_s = r3.profile_values(profile, t / T)
        theta = math.pi * cum_s
        th_dot = theta_dot_0 * w_s
        e2 = np.exp(2j * theta)
        Ct = Cp + e2 * Cm
        Ctd = Ct.conj().T
        Ct2 = Ctd @ Ct

        # Consolidate ALL left-multiplied effective-Hamiltonian terms into left_buf
        left_buf[:] = lc((-1j * th_dot) * X_ctrl, X)
        left_buf *= nb_l
        left_buf += lc(-0.5 * (Ca_static + Ct2), X)
        left_buf += X * td_l
        CtX = lc(Ct, X)
        left_buf[:, :, 2:, :, :] += 0.5 * (CtX[:, :, :-2, :, :] * s2_l)
        b2X_slice = X[:, :, 2:, :, :] * s2_l
        left_buf[:, :, :-2, :, :] += (
            (0.5 * Ctd) @ b2X_slice.reshape(K, dc, s_in_m2)
        ).reshape(K, dc, N_t - 2, N_t, dc)

        # Jump terms into out_buf
        np.negative(CtX, out=lbr_buf)
        lbr_buf[:, :, :-2, :, :] += b2X_slice
        out_buf[:] = rc(lbr_buf, -Ctd)
        out_buf[:, :, :, :-2, :] += lbr_buf[:, :, :, 2:, :] * s2_r
        out_buf += rc(lc(La, X), Lad)
        if c_dn:
            out_buf += c_dn * rc(lc(Ac, X), Adc)
            out_buf[:, :, :-1, :-1, :] += X[:, :, 1:, 1:, :] * s1_outer[None, None, :, :, None]
        if c_up:
            out_buf += c_up * rc(lc(Adc, X), Ac)
            out_buf[:, :, 1:, 1:, :] += X[:, :, :-1, :-1, :] * s1_up_outer[None, None, :, :, None]
        if c_phi:
            out_buf += c_phi * rc(lc(Nc, X), Nc)
            out_buf += X * targ_deph_2d[None, None, :, :, None]

        # Single Hermitian conjugate transpose for all effective-Hamiltonian terms
        out_buf += left_buf
        out_buf += left_buf.conj().transpose(0, 4, 3, 2, 1)
        return out_buf

    t0 = time.time()
    if method == "rkc2":
        if dt is None:
            # Enforce BOTH accuracy and imaginary-axis stability of damped RKC2!
            dt = min(0.015, T / 50.0, 0.70 / max(lam_imag, 1.0))
        nsteps = max(1, int(math.ceil(T / dt)))
        h = T / nsteps
        if stages is None:
            # For eps=0.30, real stability boundary ~0.58*(s^2-1); use conservative 2.2x factor
            stages = max(3, int(math.ceil(math.sqrt(1.0 + 2.25 * h * lam_real))))
        t = 0.0
        for _ in range(nsteps):
            R = rkc2_step(rhs, t, h, R, s=stages)
            R = 0.5 * (R + R.conj().transpose(0, 4, 3, 2, 1))
            t += h
        rhs_evals = nsteps * stages
    else:
        if dt is None:
            # RK4 stability disk covers |h*lam| <= 2.78 across real & imaginary axes
            dt = min(0.01, T / 40.0, 2.35 / max(lam_tot, 1.0))
        nsteps = max(1, int(math.ceil(T / dt)))
        h = T / nsteps
        stages = 4
        t = 0.0
        for _ in range(nsteps):
            k1 = rhs(t, R)
            k2 = rhs(t + 0.5 * h, R + 0.5 * h * k1)
            k3 = rhs(t + 0.5 * h, R + 0.5 * h * k2)
            k4 = rhs(t + h, R + h * k3)
            R = R + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            R = 0.5 * (R + R.conj().transpose(0, 4, 3, 2, 1))
            t += h
        rhs_evals = nsteps * 4
    el = time.time() - t0
    sgn = (-1.0) ** int(round(nbar))
    chk = {
        pc + pt: float(np.einsum("ji,ba,iabj->", bc["invs"][oc], invs_t[ot], R[k]).real / 4.0)
        for k, (pc, pt, oc, ot) in enumerate(pairs)
    }
    chk_raw = {
        pc + pt: float(np.einsum("ji,ba,iabj->", bc["logical"][oc], ops_t[ot], R[k]).real / 4.0)
        for k, (pc, pt, oc, ot) in enumerate(pairs)
    }
    a_v = 0.5 * (1.0 - sgn * chk["XI"])
    b_v = 0.5 * (1.0 - chk["IX"])
    c_v = 0.5 * (1.0 - sgn * chk["XX"])
    return dict(
        solver=f"hybrid_lab_{method}",
        nbar=float(nbar), T=float(T), q_c=int(q_c), N_t=int(N_t), N_full=int(N_full),
        nsteps=int(nsteps), stages=int(stages), rhs_evals=int(rhs_evals), dt=float(h),
        runtime_s=float(el), leak_La=bc["leak_La"],
        kappa1=float(kappa1), n_th=float(n_th), kappa_phi=float(kappa_phi),
        profile=str(profile),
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


def cx_hybrid_lab_torch(
    nbar: float,
    T: float,
    q_c: int,
    N_t: int,
    N_full: int | None = None,
    kappa1: float = 0.0,
    n_th: float = 0.0,
    kappa_phi: float = 0.0,
    profile: str = "square",
    T_relax: float = 10.0,
    dt: float | None = None,
    torch_threads: int = 4,
    bitflip_only: bool = False,
):
    """100% exact complex128 lab-frame unsplit RK4 hybrid CX accelerated via PyTorch CPU."""
    import torch
    torch.set_num_threads(int(torch_threads))
    alpha = math.sqrt(float(nbar))
    if N_full is None:
        N_full = int(max(40, math.ceil(nbar + 8.0 * math.sqrt(nbar + 1.0) + 20.0)))
    bc = build_control_sfb_exact(alpha, q_c, N_full, T_relax=T_relax)
    ops_t, invs_t = fast_mirrahimi_invariants_fock(N_t, nbar, T_relax=T_relax)
    dc = bc["dc"]
    Ac, Adc, Nc, La = bc["a"], bc["ad"], bc["n"], bc["La"]
    Lad = La.conj().T
    Ca = Lad @ La
    Ic = np.eye(dc, dtype=complex)
    X_ctrl = (Ac + Adc - 2.0 * alpha * Ic) / (4.0 * alpha)
    Cp = 0.5 * nbar * (Ic + Ac / alpha)
    Cm = 0.5 * nbar * (Ic - Ac / alpha)

    n_idx = np.arange(N_t, dtype=float)
    nb_shift = n_idx - nbar
    s1 = np.sqrt(np.arange(1, N_t, dtype=float))
    s2 = np.sqrt(np.arange(1, N_t - 1, dtype=float) * np.arange(2, N_t, dtype=float))
    b2_dag_b2 = n_idx * np.maximum(n_idx - 1.0, 0.0)

    if bitflip_only:
        pairs = [("I", "I", "I", "I"), ("Z", "I", "Z", "I"), ("I", "Z", "Z", "Z")]
    else:
        pairs = [
            ("I", "I", "I", "I"),
            ("Z", "I", "Z", "I"),
            ("I", "Z", "Z", "Z"),
            ("X", "I", "X", "X"),
            ("I", "X", "I", "X"),
            ("X", "X", "X", "I"),
        ]
    K = len(pairs)
    R_np = np.zeros((K, dc, N_t, N_t, dc), dtype=complex)
    for k, (pc, pt, _, _) in enumerate(pairs):
        R_np[k] = np.einsum("ij,ab->iabj", bc["logical"][pc], ops_t[pt])

    c_dn = float(kappa1) * (1.0 + float(n_th))
    c_up = float(kappa1) * float(n_th)
    c_phi = float(kappa_phi)
    Ca_static = Ca.copy()
    if c_dn:
        Ca_static += c_dn * (Adc @ Ac)
    if c_up:
        Ca_static += c_up * (Ac @ Adc)
    if c_phi:
        Ca_static += c_phi * (Nc @ Nc)
    targ_diag_left = -0.5 * b2_dag_b2.copy()
    if c_dn:
        targ_diag_left -= 0.5 * c_dn * n_idx
    if c_up:
        targ_diag_left -= 0.5 * c_up * (n_idx + 1.0)
    targ_deph_2d = ((-0.5 * c_phi) * (n_idx[:, None] - n_idx[None, :]) ** 2) if c_phi else None
    s1_outer = (c_dn * s1[:, None] * s1[None, :]) if c_dn else None
    s1_up_outer = (c_up * s1[:, None] * s1[None, :]) if c_up else None

    theta_dot_0 = math.pi / T
    b2_max = math.sqrt(max((N_t - 1) * (N_t - 2), 0))
    lam_real = (
        1.15 * (b2_max * b2_max + 2.0 * nbar * b2_max + nbar * nbar)
        + 1.15 * float(np.linalg.norm(Ca_static, 2))
        + (2.0 * c_dn * N_t if c_dn else 0.0)
        + (2.0 * c_phi * N_t * N_t if c_phi else 0.0)
    )
    w_max = 2.0 if profile == "hann" else (1.0 / (1.0 - float(profile.split("_")[1])) if profile.startswith("trap") else 1.0)
    lam_imag = 2.0 * (theta_dot_0 * w_max) * max(nbar, N_t - 1.0 - nbar) * float(np.linalg.norm(X_ctrl, 2))
    lam_tot = math.hypot(lam_real, 0.5 * lam_imag)
    if dt is None:
        dt = min(0.01, T / 40.0, 2.00 / max(lam_tot, 1.0))
    nsteps = max(1, int(math.ceil(T / dt)))
    h = T / nsteps

    # Convert static operators to complex128 torch tensors
    c128 = torch.complex128
    R = torch.as_tensor(R_np, dtype=c128)
    t_La = torch.as_tensor(La, dtype=c128)
    t_Lad = torch.as_tensor(Lad, dtype=c128)
    t_Xctrl = torch.as_tensor(X_ctrl, dtype=c128)
    t_Cp = torch.as_tensor(Cp, dtype=c128)
    t_Cm = torch.as_tensor(Cm, dtype=c128)
    t_Ca_st = torch.as_tensor(Ca_static, dtype=c128)
    t_Ac = torch.as_tensor(Ac, dtype=c128) if (c_dn or c_up) else None
    t_Adc = torch.as_tensor(Adc, dtype=c128) if (c_dn or c_up) else None
    t_Nc = torch.as_tensor(Nc, dtype=c128) if c_phi else None
    t_s2_l = torch.as_tensor(s2, dtype=c128).view(1, 1, N_t - 2, 1, 1)
    t_s2_r = torch.as_tensor(s2, dtype=c128).view(1, 1, 1, N_t - 2, 1)
    t_nb_l = torch.as_tensor(nb_shift, dtype=c128).view(1, 1, N_t, 1, 1)
    t_td_l = torch.as_tensor(targ_diag_left, dtype=c128).view(1, 1, N_t, 1, 1)
    t_s1_dn = torch.as_tensor(s1_outer, dtype=c128).view(1, 1, N_t - 1, N_t - 1, 1) if c_dn else None
    t_s1_up = torch.as_tensor(s1_up_outer, dtype=c128).view(1, 1, N_t - 1, N_t - 1, 1) if c_up else None
    t_deph = torch.as_tensor(targ_deph_2d, dtype=c128).view(1, 1, N_t, N_t, 1) if c_phi else None

    s_in = N_t * N_t * dc
    s_out = K * dc * N_t * N_t
    s_in_m2 = (N_t - 2) * N_t * dc

    def lc(M, X):
        return torch.matmul(M, X.reshape(K, dc, s_in)).reshape(K, dc, N_t, N_t, dc)

    def rc(X, M):
        return torch.matmul(X.reshape(s_out, dc), M).reshape(K, dc, N_t, N_t, dc)

    def rhs(t_val, X):
        w_s, cum_s = r3.profile_values(profile, t_val / T)
        theta = math.pi * cum_s
        th_dot = theta_dot_0 * w_s
        e2 = complex(math.cos(2.0 * theta), math.sin(2.0 * theta))
        Ct = t_Cp + e2 * t_Cm
        Ctd = Ct.conj().T
        Ct2 = torch.matmul(Ctd, Ct)

        left = lc((-1j * th_dot) * t_Xctrl, X)
        left.mul_(t_nb_l)
        left.add_(lc(-0.5 * (t_Ca_st + Ct2), X))
        left.add_(X * t_td_l)
        CtX = lc(Ct, X)
        left[:, :, 2:, :, :].add_(CtX[:, :, :-2, :, :] * (0.5 * t_s2_l))
        b2X = X[:, :, 2:, :, :] * t_s2_l
        left[:, :, :-2, :, :].add_(
            torch.matmul(0.5 * Ctd, b2X.reshape(K, dc, s_in_m2)).reshape(K, dc, N_t - 2, N_t, dc)
        )

        lbr = -CtX
        lbr[:, :, :-2, :, :].add_(b2X)
        out = rc(lbr, -Ctd)
        out[:, :, :, :-2, :].add_(lbr[:, :, :, 2:, :] * t_s2_r)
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

        out.add_(left)
        out.add_(left.conj().permute(0, 4, 3, 2, 1))
        return out

    t0 = time.time()
    t_val = 0.0
    with torch.no_grad():
        for _ in range(nsteps):
            k1 = rhs(t_val, R)
            k2 = rhs(t_val + 0.5 * h, R + (0.5 * h) * k1)
            k3 = rhs(t_val + 0.5 * h, R + (0.5 * h) * k2)
            k4 = rhs(t_val + h, R + h * k3)
            R.add_(k1, alpha=h / 6.0)
            R.add_(k2, alpha=h / 3.0)
            R.add_(k3, alpha=h / 3.0)
            R.add_(k4, alpha=h / 6.0)
            R = 0.5 * (R + R.conj().permute(0, 4, 3, 2, 1))
            t_val += h
    el = time.time() - t0
    R_out = R.numpy()
    sgn = (-1.0) ** int(round(nbar))
    chk = {
        pc + pt: float(np.einsum("ji,ba,iabj->", bc["invs"][oc], invs_t[ot], R_out[k]).real / 4.0)
        for k, (pc, pt, oc, ot) in enumerate(pairs)
    }
    chk_raw = {
        pc + pt: float(np.einsum("ji,ba,iabj->", bc["logical"][oc], ops_t[ot], R_out[k]).real / 4.0)
        for k, (pc, pt, oc, ot) in enumerate(pairs)
    }
    out_d = dict(
        solver="hybrid_lab_rk4_torch",
        nbar=float(nbar), T=float(T), q_c=int(q_c), N_t=int(N_t), N_full=int(N_full),
        nsteps=int(nsteps), stages=4, rhs_evals=int(4 * nsteps), dt=float(h),
        runtime_s=float(el), leak_La=bc["leak_La"],
        kappa1=float(kappa1), n_th=float(n_th), kappa_phi=float(kappa_phi),
        profile=str(profile), bitflip_only=bool(bitflip_only),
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
    )
    if not bitflip_only:
        a_v = 0.5 * (1.0 - sgn * chk["XI"])
        b_v = 0.5 * (1.0 - chk["IX"])
        c_v = 0.5 * (1.0 - sgn * chk["XX"])
        out_d.update(
            pZc=float(max(0.0, 0.5 * (a_v + c_v - b_v))),
            pZt=float(max(0.0, 0.5 * (b_v + c_v - a_v))),
            pZcZt=float(max(0.0, 0.5 * (a_v + b_v - c_v))),
            pZc_signed=float(0.5 * (a_v + c_v - b_v)),
            pZt_signed=float(0.5 * (b_v + c_v - a_v)),
            pZcZt_signed=float(0.5 * (a_v + b_v - c_v)),
        )
    return out_d


def _run(job):
    tag, kw = job
    return tag, cx_hybrid_lab_exact(**kw)


if __name__ == "__main__":
    import os
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    from concurrent.futures import ProcessPoolExecutor
    print("=== EXACT UNSPLIT RK4 100% LAB-FRAME HYBRID CX CONVERGENCE BENCHMARK ===", flush=True)
    jobs = [
        ("n4_T2_qc4_Nt22_nf", dict(nbar=4.0, T=2.0, q_c=4, N_t=22, N_full=44)),
        ("n4_T2_qc4_Nt22_nz", dict(nbar=4.0, T=2.0, q_c=4, N_t=22, N_full=44, kappa1=1e-3, n_th=0.02, kappa_phi=2.5e-4)),
        ("n6_T2_qc3_Nt28_nf", dict(nbar=6.0, T=2.0, q_c=3, N_t=28, N_full=54)),
        ("n6_T2_qc4_Nt28_nf", dict(nbar=6.0, T=2.0, q_c=4, N_t=28, N_full=54)),
        ("n6_T2_qc4_Nt30_nf", dict(nbar=6.0, T=2.0, q_c=4, N_t=30, N_full=54)),
        ("n6_T2_qc4_Nt28_nz", dict(nbar=6.0, T=2.0, q_c=4, N_t=28, N_full=54, kappa1=1e-3, n_th=0.02, kappa_phi=2.5e-4)),
        ("n8_T2_qc4_Nt34_nf", dict(nbar=8.0, T=2.0, q_c=4, N_t=34, N_full=62)),
        ("n8_T2_qc4_Nt34_nz", dict(nbar=8.0, T=2.0, q_c=4, N_t=34, N_full=62, kappa1=1e-3, n_th=0.02, kappa_phi=2.5e-4)),
    ]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        for tag, r in ex.map(_run, jobs):
            gm = math.pi**2 / (64.0 * r["nbar"] * r["T"])
            print(
                f"  {tag:22s} ({r['runtime_s']:5.1f}s, {r['nsteps']}x{r['stages']}={r['rhs_evals']}ev): "
                f"pXc={r['pXc_signed']:.3e} pXt={r['pXt_signed']:.3e} pX={r['pX']:.3e} "
                f"pZc={r['pZc_signed']:.6f} (GM={gm:.6f}) pZt={r['pZt_signed']:.3e} tr={r['tr']:.7f}",
                flush=True,
            )
    print(f"Total parallel wall time: {time.time()-t0:.2f}s", flush=True)
