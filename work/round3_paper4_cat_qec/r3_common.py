"""Shared numerical machinery for Round-3 cat-qubit CX and FT architecture study.

Remediated PI-audit implementation:
  * Exact orthonormal cat logical basis |0_L>, |1_L> = (|C_+> +/- |C_->)/sqrt(2)
    (zero e^{-4 nbar} basis-overlap bias).
  * Exact Mirrahimi-invariant readout J_P = exp(L_stab^H T_relax)(P_L) with
    L_stab = D[a^2 - nbar], mathematically identical to post-gate noiseless
    stabilization ring-down exp(L_stab T_relax) without discarding leakage.
  * Exact 100% lab-frame 2-mode Fock CX solver via sparse 4-CSR superoperator
    decomposition L_lab(t) = L_static + theta_dot(t) L_H + e^{2i theta} L_+ + e^{-2i theta} L_-.
  * Symmetric Lowdin full-left-well shifted-Fock rotating-frame CX solver with
    explicit commutator diagnostics and consistent control-frame options.

Conventions:
  * kappa_2 = 1 unless stated otherwise.
  * L0 = D[a^2 - nbar] + kappa_1(1+n_th) D[a] + kappa_1 n_th D[a^dag] + kappa_phi D[n].
  * row-major vectorization: vec(A X B^T) = kron(A, B) vec(X).
"""

from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parent
CHAT_ROOT = ROOT.parent.parent
TOPIC5 = CHAT_ROOT / "work" / "topic5_bosonic_qec"
ROUND2 = CHAT_ROOT / "work" / "round2_cat_gate_shaping"
for p in (str(TOPIC5), str(ROUND2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cat_liouvillian as cl  # noqa: E402

PAULIS = ("I", "X", "Y", "Z")


def fock_ops(N: int):
    a = sp.diags(np.sqrt(np.arange(1, N, dtype=float)), 1, format="csr")
    adag = a.T.tocsr()
    n = sp.diags(np.arange(N, dtype=float), 0, format="csr")
    return a.toarray().astype(complex), adag.toarray().astype(complex), n.toarray().astype(complex)


def coherent(N: int, alpha: complex):
    alpha = complex(alpha)
    coeffs = np.array(
        [alpha**j / math.sqrt(math.factorial(j)) for j in range(N)], dtype=complex
    )
    return coeffs / np.linalg.norm(coeffs)


def cat_orthonormal_ops(N: int, alpha: float):
    """Exact orthonormal logical Pauli operators from |C_+>, |C_->."""
    p = coherent(N, alpha)
    m = coherent(N, -alpha)
    cp = (p + m) / np.linalg.norm(p + m)
    cm = (p - m) / np.linalg.norm(p - m)
    e0 = (cp + cm) / math.sqrt(2.0)
    e1 = (cp - cm) / math.sqrt(2.0)
    I = np.outer(e0, e0.conj()) + np.outer(e1, e1.conj())
    X = np.outer(e0, e1.conj()) + np.outer(e1, e0.conj())
    Y = -1j * (np.outer(e0, e1.conj()) - np.outer(e1, e0.conj()))
    Z = np.outer(e0, e0.conj()) - np.outer(e1, e1.conj())
    return {
        "I": I.astype(complex),
        "X": X.astype(complex),
        "Y": Y.astype(complex),
        "Z": Z.astype(complex),
        "e0": e0.astype(complex),
        "e1": e1.astype(complex),
        "cp": cp.astype(complex),
        "cm": cm.astype(complex),
        "p": p.astype(complex),
        "m": m.astype(complex),
    }


@lru_cache(maxsize=64)
def _cached_mirrahimi_fock(N: int, nbar_key: float, T_relax_key: float):
    nbar = float(nbar_key)
    alpha = math.sqrt(nbar)
    ops = cat_orthonormal_ops(N, alpha)
    L_stab = cl.build_liouvillian(
        N, nbar, K=0.0, kappa2=1.0, kappa1=0.0, n_th=0.0, kappa_phi=0.0
    )
    L_adj = L_stab.conj().T.tocsr()
    invs = {}
    for k in PAULIS:
        v = expm_multiply(
            L_adj,
            ops[k].reshape(-1),
            start=0.0,
            stop=float(T_relax_key),
            num=2,
            endpoint=True,
        )[-1]
        J = v.reshape(N, N)
        invs[k] = 0.5 * (J + J.conj().T)
    return ops, invs


def mirrahimi_invariants_fock(N: int, nbar: float, T_relax: float = 10.0):
    """Exact conserved observables J_P = exp(L_stab^H T_relax)(P_L) in Fock space."""
    return _cached_mirrahimi_fock(int(N), round(float(nbar), 12), round(float(T_relax), 12))


def profile_values(profile: str, s: float):
    """Normalized pulse envelope w(s) and cumulative integral cum(s) on s in [0,1]."""
    if profile == "square":
        return 1.0, s
    if profile == "hann":
        w = 2.0 * math.sin(math.pi * s) ** 2
        cum = s - math.sin(2.0 * math.pi * s) / (2.0 * math.pi)
        return w, cum
    if profile.startswith("trap"):
        tau = float(profile.split("_")[1])
        if s < tau:
            w = 0.5 * (1.0 - math.cos(math.pi * s / tau))
            cum = 0.5 * s - (tau / (2.0 * math.pi)) * math.sin(math.pi * s / tau)
        elif s > 1.0 - tau:
            u = 1.0 - s
            w = 0.5 * (1.0 - math.cos(math.pi * u / tau))
            cum = (1.0 - tau) - (0.5 * u - (tau / (2.0 * math.pi)) * math.sin(math.pi * u / tau))
        else:
            w = 1.0
            cum = 0.5 * tau + (s - tau)
        return w / (1.0 - tau), cum / (1.0 - tau)
    raise ValueError(f"unknown profile {profile}")


def rk4_master_batch(rho0, rhs, t_end, dt):
    """Fixed-step RK4 for a batch of density matrices or state vectors."""
    nsteps = max(1, int(math.ceil(float(t_end) / float(dt))))
    h = float(t_end) / nsteps
    rho = np.array(rho0, dtype=complex, copy=True)
    t = 0.0
    for _ in range(nsteps):
        k1 = rhs(t, rho)
        k2 = rhs(t + 0.5 * h, rho + 0.5 * h * k1)
        k3 = rhs(t + 0.5 * h, rho + 0.5 * h * k2)
        k4 = rhs(t + h, rho + h * k3)
        rho += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += h
    return rho


def _batch_dissipator(L, R):
    """Apply D[L] to Hermitian batch R of shape (K, d, d) exploiting (CR)^H = R C."""
    LR = L @ R
    CR = (L.conj().T @ L) @ R
    return LR @ L.conj().T - 0.5 * (CR + CR.conj().transpose(0, 2, 1))


def ptm_from_batch(rho_out, obs):
    """PTM R_ij = Tr[obs_i E(P_j)] / 2 for single-mode Hermitian basis."""
    out = np.zeros((4, 4), dtype=float)
    for i, pi in enumerate(PAULIS):
        Li = obs[pi]
        for j in range(4):
            out[i, j] = float(np.trace(Li @ rho_out[j]).real / 2.0)
    return out


def relative_pauli_errors_single(ptm, ideal_diag):
    R = np.array(ptm, dtype=float)
    ideal = np.diag(ideal_diag)
    T = R @ ideal.T
    p_x = 0.5 * (1.0 - T[3, 3])
    p_z = 0.5 * (1.0 - T[1, 1])
    return T, float(p_x), float(p_z)


def target_x_gate(
    nbar: float,
    T: float,
    N: int = 32,
    tracking: bool = True,
    kappa1: float = 0.0,
    n_th: float = 0.0,
    kappa_phi: float = 0.0,
    T_relax: float = 10.0,
):
    """One-mode rotating-pump X(pi) gate with exact Mirrahimi-invariant readout."""
    ops, invs = mirrahimi_invariants_fock(N, nbar, T_relax=T_relax)
    inputs = np.stack([ops[p] for p in PAULIS], axis=0)
    theta_dot = math.pi / T
    _, _, n_sp, _, _ = cl.fock_operators(N)
    if tracking:
        H_rot = sp.csr_matrix((N, N), dtype=complex)
    else:
        H_rot = (theta_dot * (n_sp - nbar * sp.eye(N, format="csr"))).tocsr()
    L = cl.build_liouvillian(
        N,
        nbar,
        K=0.0,
        kappa2=1.0,
        kappa1=kappa1,
        n_th=n_th,
        kappa_phi=kappa_phi,
        H_drive=H_rot,
    )
    rho_out = expm_multiply(
        L,
        inputs.reshape(4, N * N).T,
        start=0.0,
        stop=float(T),
        num=2,
        endpoint=True,
    )[-1].T.reshape(4, N, N)
    parity = np.diag([(-1.0) ** j for j in range(N)]).astype(complex)
    rho_out = parity @ rho_out @ parity.conj().T

    ptm_inv = ptm_from_batch(rho_out, invs)
    ptm_raw = ptm_from_batch(rho_out, ops)
    Trel, p_x, p_z = relative_pauli_errors_single(ptm_inv, [1.0, 1.0, -1.0, -1.0])
    _, p_x_raw, p_z_raw = relative_pauli_errors_single(ptm_raw, [1.0, 1.0, -1.0, -1.0])
    return dict(
        nbar=float(nbar),
        N=int(N),
        T=float(T),
        tracking=bool(tracking),
        kappa1=float(kappa1),
        n_th=float(n_th),
        kappa_phi=float(kappa_phi),
        ptm=ptm_inv.tolist(),
        relative_ptm=Trel.tolist(),
        p_X=float(max(0.0, p_x)),
        p_Z=float(max(0.0, p_z)),
        p_X_signed=float(p_x),
        p_Z_signed=float(p_z),
        p_X_raw=float(p_x_raw),
        p_Z_raw=float(p_z_raw),
        code_survival_raw=float(ptm_raw[0, 0]),
        trace_inv=float(ptm_inv[0, 0]),
        R_XX=float(ptm_inv[1, 1]),
        R_YY=float(ptm_inv[2, 2]),
        R_ZZ=float(ptm_inv[3, 3]),
        F_avg=float((np.trace(np.diag([1.0, 1.0, -1.0, -1.0]) @ ptm_inv) + 2.0) / 6.0),
    )


# ---------------------------------------------------------------------------
# Exact 100% lab-frame 2-mode Fock CX solver (4-CSR sparse superoperator)
# ---------------------------------------------------------------------------
def _super_comm(H_sp: sp.csr_matrix) -> sp.csr_matrix:
    D = H_sp.shape[0]
    I_D = sp.eye(D, format="csr", dtype=complex)
    return (-1j * (sp.kron(H_sp, I_D, format="csr") - sp.kron(I_D, H_sp.T, format="csr"))).tocsr()


def _super_diss(L_sp: sp.csr_matrix) -> sp.csr_matrix:
    D = L_sp.shape[0]
    I_D = sp.eye(D, format="csr", dtype=complex)
    C = (L_sp.conj().T @ L_sp).tocsr()
    return (
        sp.kron(L_sp, L_sp.conj(), format="csr")
        - 0.5 * (sp.kron(C, I_D, format="csr") + sp.kron(I_D, C.T, format="csr"))
    ).tocsr()


def _super_cross_diss(L1: sp.csr_matrix, L0: sp.csr_matrix) -> sp.csr_matrix:
    """Coefficient of e^{+2i theta} in D[L0 + e^{+2i theta} L1]:
    L1 rho L0^dag - 0.5 (L0^dag L1 rho + rho L0^dag L1).
    """
    D = L0.shape[0]
    I_D = sp.eye(D, format="csr", dtype=complex)
    C01 = (L0.conj().T @ L1).tocsr()
    return (
        sp.kron(L1, L0.conj(), format="csr")
        - 0.5 * (sp.kron(C01, I_D, format="csr") + sp.kron(I_D, C01.T, format="csr"))
    ).tocsr()


def build_lab_cx_superoperators(
    nbar: float,
    N: int,
    kappa1: float = 0.0,
    n_th: float = 0.0,
    kappa_phi: float = 0.0,
):
    """Build exact lab-frame 2-mode CX sparse superoperator components:
    L_lab(t) = L_static + theta_dot(t) L_H + e^{+2i theta} L_plus + e^{-2i theta} L_minus.
    """
    alpha = math.sqrt(float(nbar))
    a1, ad1, n1, a2_1, _ = cl.fock_operators(N)
    I1 = sp.eye(N, format="csr", dtype=complex)
    I_D = sp.eye(N * N, format="csr", dtype=complex)

    A = sp.kron(a1, I1, format="csr").astype(complex)
    Ad = sp.kron(ad1, I1, format="csr").astype(complex)
    Nc = sp.kron(n1, I1, format="csr").astype(complex)
    A2 = sp.kron(a2_1, I1, format="csr").astype(complex)

    B = sp.kron(I1, a1, format="csr").astype(complex)
    Bd = sp.kron(I1, ad1, format="csr").astype(complex)
    Nb = sp.kron(I1, n1, format="csr").astype(complex)
    B2 = sp.kron(I1, a2_1, format="csr").astype(complex)

    La = (A2 - nbar * I_D).tocsr()
    L0 = (B2 - 0.5 * nbar * I_D - 0.5 * alpha * A).tocsr()
    L1 = (-0.5 * nbar * I_D + 0.5 * alpha * A).tocsr()
    H_unit = ((1.0 / (4.0 * alpha)) * (A + Ad - 2.0 * alpha * I_D) @ (Nb - nbar * I_D)).tocsr()

    L_static = (_super_diss(La) + _super_diss(L0) + _super_diss(L1)).tocsr()
    L_plus = _super_cross_diss(L1, L0)
    L_minus = _super_cross_diss(L0, L1)
    L_H = _super_comm(H_unit)

    c_dn = float(kappa1) * (1.0 + float(n_th))
    c_up = float(kappa1) * float(n_th)
    c_phi = float(kappa_phi)
    if c_dn:
        L_static = (L_static + c_dn * (_super_diss(A) + _super_diss(B))).tocsr()
    if c_up:
        L_static = (L_static + c_up * (_super_diss(Ad) + _super_diss(Bd))).tocsr()
    if c_phi:
        L_static = (L_static + c_phi * (_super_diss(Nc) + _super_diss(Nb))).tocsr()
    return L_static, L_H, L_plus, L_minus


def cx_gate_lab_frame(
    nbar: float,
    T: float,
    N: int,
    kappa1: float = 0.0,
    n_th: float = 0.0,
    kappa_phi: float = 0.0,
    dt: float | None = None,
    profile: str = "square",
    T_relax: float = 10.0,
):
    """Exact 100% lab-frame 2-mode Fock CX simulation with Mirrahimi-invariant readout."""
    L_static, L_H, L_plus, L_minus = build_lab_cx_superoperators(
        nbar, N, kappa1=kappa1, n_th=n_th, kappa_phi=kappa_phi
    )
    ops, invs = mirrahimi_invariants_fock(N, nbar, T_relax=T_relax)
    # Ideal CNOT conjugation: (input_c, input_t) -> (out_c, out_t)
    # H_CX = (theta_dot/(4alpha))(a+ad-2alpha)(b^dag b - nbar) also imparts a known
    # deterministic control Z phase exp(-i pi nbar P_-) = Z_c^{nbar} (+1 for even nbar,
    # -1 for odd integer nbar).
    pairs = [
        ("I", "I", "I", "I"),
        ("Z", "I", "Z", "I"),
        ("I", "Z", "Z", "Z"),
        ("X", "I", "X", "X"),
        ("I", "X", "I", "X"),
        ("X", "X", "X", "I"),
    ]
    D = N * N
    Y0 = np.column_stack([np.kron(ops[pc], ops[pt]).reshape(-1) for pc, pt, _, _ in pairs])

    if dt is None:
        # Safe RK4 stability step: max real eigenvalue of 2-mode D[a^2-nbar] ~ 2*(N-1)*(N-2) + 2*nbar^2
        lam_est = 2.0 * (N - 1) * (N - 2) + 2.0 * nbar * nbar + 2.0 * (kappa1 * (1.0 + 2.0 * n_th) * N + kappa_phi * N * N)
        dt = min(0.01, 2.0 / max(lam_est, 1.0))

    theta_dot_0 = math.pi / T
    if profile == "square":
        L_base = (L_static + theta_dot_0 * L_H).tocsr()

        def rhs(t, Y):
            e2 = np.exp(2j * theta_dot_0 * t)
            return L_base.dot(Y) + e2 * L_plus.dot(Y) + np.conj(e2) * L_minus.dot(Y)
    else:
        def rhs(t, Y):
            w_s, cum_s = profile_values(profile, t / T)
            e2 = np.exp(2j * math.pi * cum_s)
            return (
                L_static.dot(Y)
                + (theta_dot_0 * w_s) * L_H.dot(Y)
                + e2 * L_plus.dot(Y)
                + np.conj(e2) * L_minus.dot(Y)
            )

    Y_out = rk4_master_batch(Y0, rhs, T, dt)
    # Check Hermiticity on vectorized outputs
    rho_mats = Y_out.T.reshape(len(pairs), D, D)
    herm_err = float(
        np.max(np.linalg.norm(rho_mats - np.conj(rho_mats.transpose(0, 2, 1)), axis=(1, 2)))
    )

    sgn = (-1.0) ** int(round(nbar)) if abs(nbar - round(nbar)) < 1e-9 else 1.0

    def extract(obs_dict):
        chk = {}
        for idx, (pc, pt, oc, ot) in enumerate(pairs):
            Q = np.kron(obs_dict[oc], obs_dict[ot])
            # For Hermitian Q: Tr[Q rho] = vec(Q)^H vec(rho)
            val = float(np.vdot(Q.reshape(-1), Y_out[:, idx]).real / 4.0)
            chk[pc + pt] = val
        xi = sgn * chk["XI"]
        ix = chk["IX"]
        xx = sgn * chk["XX"]
        a_v = 0.5 * (1.0 - xi)
        b_v = 0.5 * (1.0 - ix)
        c_v = 0.5 * (1.0 - xx)
        p_Xc = 0.5 * (1.0 - chk["ZI"])
        p_Xt = 0.5 * (1.0 - chk["IZ"])
        p_Zc = 0.5 * (a_v + c_v - b_v)
        p_Zt = 0.5 * (b_v + c_v - a_v)
        p_ZcZt = 0.5 * (a_v + b_v - c_v)
        return dict(
            checks=chk,
            p_Xc=float(max(0.0, p_Xc)),
            p_Xt=float(max(0.0, p_Xt)),
            p_X=float(max(0.0, 0.5 * (p_Xc + p_Xt))),
            p_Xc_signed=float(p_Xc),
            p_Xt_signed=float(p_Xt),
            p_Zc=float(max(0.0, p_Zc)),
            p_Zt=float(max(0.0, p_Zt)),
            p_ZcZt=float(max(0.0, p_ZcZt)),
            p_Zc_signed=float(p_Zc),
            p_Zt_signed=float(p_Zt),
            p_ZcZt_signed=float(p_ZcZt),
            p_Z=float(max(0.0, p_Zc) + max(0.0, p_Zt) + max(0.0, p_ZcZt)),
        )

    inv_res = extract(invs)
    raw_res = extract(ops)
    return dict(
        solver="lab_frame_exact",
        nbar=float(nbar),
        T=float(T),
        N=int(N),
        dim=int(D),
        dt=float(dt),
        profile=str(profile),
        T_relax=float(T_relax),
        kappa1=float(kappa1),
        n_th=float(n_th),
        kappa_phi=float(kappa_phi),
        max_hermiticity_error=herm_err,
        trace_inv=float(inv_res["checks"]["II"]),
        code_survival_raw=float(raw_res["checks"]["II"]),
        checks=inv_res["checks"],
        p_Xc=inv_res["p_Xc"],
        p_Xt=inv_res["p_Xt"],
        p_X=inv_res["p_X"],
        p_Zc=inv_res["p_Zc"],
        p_Zt=inv_res["p_Zt"],
        p_ZcZt=inv_res["p_ZcZt"],
        p_Z=inv_res["p_Z"],
        p_Xc_signed=inv_res["p_Xc_signed"],
        p_Xt_signed=inv_res["p_Xt_signed"],
        p_Zc_signed=inv_res["p_Zc_signed"],
        p_Zt_signed=inv_res["p_Zt_signed"],
        p_ZcZt_signed=inv_res["p_ZcZt_signed"],
        raw=raw_res,
    )


# ---------------------------------------------------------------------------
# Symmetric Lowdin full-left-well shifted-Fock rotating-frame CX solver
# ---------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _cached_lowdin_basis(alpha_key: float, q: int, N_full: int, T_relax_key: float):
    alpha = float(alpha_key)
    nbar = alpha * alpha
    a_full, ad_full, n_full = fock_ops(N_full)
    I_full = np.eye(N_full, dtype=complex)

    cols_p, cols_m = [], []
    for sign, bucket in ((+1.0, cols_p), (-1.0, cols_m)):
        v = coherent(N_full, sign * alpha)
        op = ad_full - (sign * alpha) * I_full
        bucket.append(v)
        for k in range(1, q):
            v = (op @ v) / math.sqrt(k)
            v = v / np.linalg.norm(v)
            bucket.append(v)
    M = np.column_stack(cols_p + cols_m)  # N_full x 2q
    S = M.conj().T @ M
    evals, evecs = la.eigh(S)
    min_eig = float(evals[0])
    S_inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.conj().T
    V = M @ S_inv_sqrt

    ops = {
        "a": V.conj().T @ a_full @ V,
        "adag": V.conj().T @ ad_full @ V,
        "n": V.conj().T @ n_full @ V,
        "a2": V.conj().T @ (a_full @ a_full) @ V,
    }
    ops["adag2"] = ops["a2"].conj().T

    # Exact orthonormal logical basis projected into V
    full_ops, full_invs = mirrahimi_invariants_fock(N_full, nbar, T_relax=float(T_relax_key))
    cp = V.conj().T @ full_ops["cp"]
    cp = cp / np.linalg.norm(cp)
    cm = V.conj().T @ full_ops["cm"]
    cm = cm - cp * np.vdot(cp, cm)
    cm = cm / np.linalg.norm(cm)
    e0 = (cp + cm) / math.sqrt(2.0)
    e1 = (cp - cm) / math.sqrt(2.0)
    logical = {
        "I": np.outer(e0, e0.conj()) + np.outer(e1, e1.conj()),
        "X": np.outer(e0, e1.conj()) + np.outer(e1, e0.conj()),
        "Y": -1j * (np.outer(e0, e1.conj()) - np.outer(e1, e0.conj())),
        "Z": np.outer(e0, e0.conj()) - np.outer(e1, e1.conj()),
        "e0": e0,
        "e1": e1,
    }

    # Full right-well and left-well projectors in symmetric Lowdin basis
    P_right = np.diag([1.0] * q + [0.0] * q).astype(complex)
    P_left = np.diag([0.0] * q + [1.0] * q).astype(complex)

    # Exact projected Mirrahimi invariants from full Fock space AND in-subspace ring-down
    d = 2 * q
    invs_full_proj = {}
    for k in PAULIS:
        J = V.conj().T @ full_invs[k] @ V
        invs_full_proj[k] = 0.5 * (J + J.conj().T)

    La_sub = ops["a2"] - nbar * np.eye(d, dtype=complex)
    Ca_sub = La_sub.conj().T @ La_sub
    Id = np.eye(d, dtype=complex)
    L_stab_sub = np.kron(La_sub, La_sub.conj()) - 0.5 * (np.kron(Ca_sub, Id) + np.kron(Id, Ca_sub.T))
    expL_adj = la.expm(L_stab_sub.conj().T * float(T_relax_key))
    invs_sub = {}
    for k in PAULIS:
        J = (expL_adj @ logical[k].reshape(-1)).reshape(d, d)
        invs_sub[k] = 0.5 * (J + J.conj().T)

    comm_Pl_La = float(np.linalg.norm(P_left @ La_sub - La_sub @ P_left))
    comm_Pl_a = float(np.linalg.norm(P_left @ ops["a"] - ops["a"] @ P_left))
    return dict(
        V=V,
        q=q,
        dim=d,
        min_eig=min_eig,
        ops=ops,
        logical=logical,
        invs=invs_full_proj,
        invs_sub=invs_sub,
        P_right=P_right,
        P_left=P_left,
        comm_Pl_La=comm_Pl_La,
        comm_Pl_a=comm_Pl_a,
    )


def make_shifted_basis(alpha: float, q: int, N_full: int, T_relax: float = 10.0):
    return _cached_lowdin_basis(round(float(alpha), 12), int(q), int(N_full), round(float(T_relax), 12))


def cx_gate_rotating(
    nbar: float,
    T: float,
    q_c: int = 3,
    q_t: int = 5,
    N_full: int | None = None,
    kappa1: float = 0.0,
    n_th: float = 0.0,
    kappa_phi: float = 0.0,
    kappa_phi_control: float | None = None,
    kappa_phi_target: float | None = None,
    dt: float = 0.005,
    profile: str = "square",
    T_relax: float = 10.0,
    control_frame_mode: str = "sfb_consistent",
):
    """Two-mode bias-preserving CX in the symmetric Lowdin full-left-well rotating frame.

    Frame: U(t) = P_right x I_b + P_left x exp(i theta(t) (n_b - nbar)), where
    P_left projects onto the FULL left well (all q_c displaced-Fock levels around -alpha).

    control_frame_mode:
      - "sfb_consistent": uses well-diagonal control annihilation operator
        A_diag = P_right A P_right + P_left A P_left in the frame-coupled target jump
        L_b(t) and compensation Hamiltonian H_rot(t) so that [U(t), A_diag] = 0 exactly
        and L_b(t) annihilates all four code states with zero spurious commutator jump,
        while keeping full Lowdin control stabilization L_a = A^2 - nbar, noise operators,
        and full Lowdin target operators (capturing exact target + control tunneling).
      - "full_lowdin": uses unsplit Lowdin A in L_b and H_rot (valid when ||[P_left, L_a]|| << 1).
      - "well_diag_control": well-diagonal control operators everywhere (pure Chamberland SFB
        control limit; isolates target bit-flips and control phase error).
    """
    alpha = math.sqrt(float(nbar))
    if N_full is None:
        N_full = int(max(44, math.ceil(nbar + 9.0 * math.sqrt(nbar + 1.0) + 28.0)))
    bc = make_shifted_basis(alpha, q_c, N_full, T_relax=T_relax)
    bt = make_shifted_basis(alpha, q_t, N_full, T_relax=T_relax)
    dc, dt_ = bc["dim"], bt["dim"]
    d = dc * dt_
    Ic = np.eye(dc, dtype=complex)
    It = np.eye(dt_, dtype=complex)
    I = np.eye(d, dtype=complex)

    kc = lambda X: np.kron(X, It)
    kt = lambda X: np.kron(Ic, X)

    Pr_c, Pl_c = bc["P_right"], bc["P_left"]
    def well_diag(X):
        return Pr_c @ X @ Pr_c + Pl_c @ X @ Pl_c

    A_full = kc(bc["ops"]["a"])
    Ad_full = kc(bc["ops"]["adag"])
    Nc_full = kc(bc["ops"]["n"])
    A2_full = kc(bc["ops"]["a2"])

    A_diag = kc(well_diag(bc["ops"]["a"]))
    Ad_diag = kc(well_diag(bc["ops"]["adag"]))
    Nc_diag = kc(well_diag(bc["ops"]["n"]))
    A2_diag = kc(well_diag(bc["ops"]["a2"]))

    B = kt(bt["ops"]["a"])
    Bdag = kt(bt["ops"]["adag"])
    Nb = kt(bt["ops"]["n"])
    B2 = kt(bt["ops"]["a2"])

    Pplus = kc(Pr_c)
    Pminus = kc(Pl_c)

    if control_frame_mode == "full_lowdin":
        A_lb, A_h, Ad_h = A_full, A_full, Ad_full
        La = A2_full - nbar * I
        A_noise, Ad_noise, Nc_noise = A_full, Ad_full, Nc_full
    elif control_frame_mode == "sfb_consistent":
        A_lb, A_h, Ad_h = A_diag, A_diag, Ad_diag
        La = A2_full - nbar * I
        A_noise, Ad_noise, Nc_noise = A_full, Ad_full, Nc_full
    elif control_frame_mode == "well_diag_control":
        A_lb, A_h, Ad_h = A_diag, A_diag, Ad_diag
        La = A2_diag - nbar * I
        A_noise, Ad_noise, Nc_noise = A_diag, Ad_diag, Nc_diag
    else:
        raise ValueError(f"unknown control_frame_mode {control_frame_mode}")

    C_a2 = La.conj().T @ La
    H_unit = (1.0 / (4.0 * alpha)) * (A_h + Ad_h - 2.0 * alpha * I) @ (Nb - nbar * I) + Pminus @ (Nb - nbar * I)

    c2_loss = float(kappa1) * (1.0 + float(n_th))
    c_up = float(kappa1) * float(n_th)
    c_phi = float(kappa_phi)
    c_phi_c = c_phi if kappa_phi_control is None else float(kappa_phi_control)
    c_phi_t = c_phi if kappa_phi_target is None else float(kappa_phi_target)

    keys = [("I", "I"), ("Z", "I"), ("I", "Z"), ("X", "I"), ("I", "X"), ("X", "X")]
    inputs = np.stack([np.kron(bc["logical"][pc], bt["logical"][pt]) for pc, pt in keys], axis=0)
    theta_dot_0 = math.pi / T

    def rhs(t, R):
        w_s, cum_s = profile_values(profile, t / T)
        theta = math.pi * cum_s
        theta_dot = theta_dot_0 * w_s
        H_now = theta_dot * H_unit
        e1 = np.exp(1j * theta)
        e2 = np.exp(2j * theta)
        Lb = (Pplus + e2 * Pminus) @ B2 - 0.5 * nbar * ((I + A_lb / alpha) + e2 * (I - A_lb / alpha))

        HR = H_now @ R
        out = -1j * (HR - HR.conj().transpose(0, 2, 1))
        LR = La @ R
        CaR = C_a2 @ R
        out += LR @ La.conj().T - 0.5 * (CaR + CaR.conj().transpose(0, 2, 1))
        out += _batch_dissipator(Lb, R)
        if c2_loss:
            out += c2_loss * _batch_dissipator(A_noise, R)
            out += c2_loss * _batch_dissipator((Pplus + e1 * Pminus) @ B, R)
        if c_up:
            out += c_up * _batch_dissipator(Ad_noise, R)
            out += c_up * _batch_dissipator((Pplus + np.conj(e1) * Pminus) @ Bdag, R)
        if c_phi_c:
            out += c_phi_c * _batch_dissipator(Nc_noise, R)
        if c_phi_t:
            out += c_phi_t * _batch_dissipator(Nb, R)
        return out

    rho_out = rk4_master_batch(inputs, rhs, T, dt)
    herm_err = float(
        np.max(np.linalg.norm(rho_out - np.conj(rho_out.transpose(0, 2, 1)), axis=(1, 2)))
    )

    def extract(obs_c, obs_t):
        chk = {}
        for idx, (pc, pt) in enumerate(keys):
            Q = np.kron(obs_c[pc], obs_t[pt])
            chk[pc + pt] = float(np.trace(Q @ rho_out[idx]).real / 4.0)
        a_v = 0.5 * (1.0 - chk["XI"])
        b_v = 0.5 * (1.0 - chk["IX"])
        c_v = 0.5 * (1.0 - chk["XX"])
        p_Xc = 0.5 * (1.0 - chk["ZI"])
        p_Xt = 0.5 * (1.0 - chk["IZ"])
        p_Zc = 0.5 * (a_v + c_v - b_v)
        p_Zt = 0.5 * (b_v + c_v - a_v)
        p_ZcZt = 0.5 * (a_v + b_v - c_v)
        return dict(
            checks=chk,
            p_Xc=float(max(0.0, p_Xc)),
            p_Xt=float(max(0.0, p_Xt)),
            p_X=float(max(0.0, 0.5 * (p_Xc + p_Xt))),
            p_Xc_signed=float(p_Xc),
            p_Xt_signed=float(p_Xt),
            p_Zc=float(max(0.0, p_Zc)),
            p_Zt=float(max(0.0, p_Zt)),
            p_ZcZt=float(max(0.0, p_ZcZt)),
            p_Zc_signed=float(p_Zc),
            p_Zt_signed=float(p_Zt),
            p_ZcZt_signed=float(p_ZcZt),
            p_Z=float(max(0.0, p_Zc) + max(0.0, p_Zt) + max(0.0, p_ZcZt)),
        )

    inv_res = extract(bc["invs"], bt["invs"])
    inv_sub_res = extract(bc["invs_sub"], bt["invs_sub"])
    raw_res = extract(bc["logical"], bt["logical"])
    return dict(
        solver=f"shifted_fock_{control_frame_mode}",
        control_frame_mode=str(control_frame_mode),
        nbar=float(nbar),
        T=float(T),
        q_c=int(q_c),
        q_t=int(q_t),
        N_full=int(N_full),
        dim=int(d),
        dt=float(dt),
        profile=str(profile),
        T_relax=float(T_relax),
        min_eig_c=float(bc["min_eig"]),
        min_eig_t=float(bt["min_eig"]),
        comm_Pl_La=float(bc["comm_Pl_La"]),
        comm_Pl_a=float(bc["comm_Pl_a"]),
        max_hermiticity_error=herm_err,
        kappa1=float(kappa1),
        n_th=float(n_th),
        kappa_phi=float(kappa_phi),
        trace_inv=float(inv_res["checks"]["II"]),
        code_survival_raw=float(raw_res["checks"]["II"]),
        checks=inv_res["checks"],
        T_Zc=inv_res["checks"]["ZI"],
        T_Zt=inv_res["checks"]["IZ"],
        T_Xc=inv_res["checks"]["XI"],
        T_Xt=inv_res["checks"]["IX"],
        T_XcXt=inv_res["checks"]["XX"],
        p_Xc=inv_res["p_Xc"],
        p_Xt=inv_res["p_Xt"],
        p_X=inv_res["p_X"],
        p_Zc=inv_res["p_Zc"],
        p_Zt=inv_res["p_Zt"],
        p_ZcZt=inv_res["p_ZcZt"],
        p_Z=inv_res["p_Z"],
        p_Xc_signed=inv_res["p_Xc_signed"],
        p_Xt_signed=inv_res["p_Xt_signed"],
        p_Zc_signed=inv_res["p_Zc_signed"],
        p_Zt_signed=inv_res["p_Zt_signed"],
        p_ZcZt_signed=inv_res["p_ZcZt_signed"],
        invs_sub_p_X=inv_sub_res["p_X"],
        invs_sub_p_Zc=inv_sub_res["p_Zc"],
        raw=raw_res,
    )


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


if __name__ == "__main__":
    print("r3_common smoke test", flush=True)
    r = target_x_gate(4.0, 8.0, N=28, tracking=True)
    print("target_x_gate tracking=True:", r["p_X"], r["p_Z"], r["F_avg"], flush=True)
