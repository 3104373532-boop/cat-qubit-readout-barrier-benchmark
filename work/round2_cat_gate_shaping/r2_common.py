"""Shared machinery for Round-2 cat-qubit Z(pi) gate shaping / DRAG study.

Reuses the verified Fock-space operators, logical code-space basis and
Liouvillian conventions of ``work/topic5_bosonic_qec/cat_liouvillian.py``.

Conventions (identical to Round-1)
----------------------------------
* kappa2 = 1 units.
* ``vec(rho) = rho.reshape(-1)`` (row-major / row-stacking), so that
  ``kron(A, B) vec(X) = vec(A X B^T)``.
* L0 = -i[H_conf, .] + kappa2 D[a^2 - nbar] + kappa1(1+n_th) D[a]
        + kappa1 n_th D[a^dag] + kappa_phi D[n],
  with H_conf = -K (a^dag^2 - nbar)(a^2 - nbar).
* Logical basis |0_L> = |alpha>, |1_L> = |-alpha>, |+_X> = |C_+>.
* PTM R_ij = Tr[P_i E(P_j)] / 2, ideal target diag(1,-1,-1,1).
  p_X = (1 - R_ZZ)/2,  p_Z = (1 + R_XX)/2 (Round-1 definitions).
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parent
TOPIC5 = ROOT.parent / "topic5_bosonic_qec"
if str(TOPIC5) not in sys.path:
    sys.path.insert(0, str(TOPIC5))

import cat_liouvillian as cl  # noqa: E402

PAULIS = ("I", "X", "Y", "Z")
TARGET_PTM = np.diag([1.0, -1.0, -1.0, 1.0])


# --------------------------------------------------------------------------
# truncation / contexts
# --------------------------------------------------------------------------
def gate_truncation(nbar):
    """Round-1 gate truncation rule (N=26 at nbar=4, N=30 at 6, N=33 at 8)."""
    return int(max(22, math.ceil(nbar + 4.2 * math.sqrt(nbar + 1.0) + 12.0)))


def build_context(N, nbar, K=0.0, kappa2=1.0, kappa1=0.0, n_th=0.0, kappa_phi=0.0):
    """Build all static objects for one (N, nbar, noise) parameter point."""
    alpha = math.sqrt(nbar)
    a, adag, n, a2, adag2 = cl.fock_operators(N)
    L0 = cl.build_liouvillian(
        N, nbar, K=K, kappa2=kappa2, kappa1=kappa1, n_th=n_th, kappa_phi=kappa_phi
    )
    logical = cl.logical_operators(N, alpha)
    Y0 = np.column_stack([logical[k].reshape(-1) for k in PAULIS]).astype(complex)
    ctx = dict(
        N=int(N),
        nbar=float(nbar),
        alpha=float(alpha),
        K=float(K),
        kappa2=float(kappa2),
        kappa1=float(kappa1),
        n_th=float(n_th),
        kappa_phi=float(kappa_phi),
        a=a,
        adag=adag,
        n=n,
        a2=a2,
        adag2=adag2,
        L0=L0,
        L0d=L0.toarray(),
        logical=logical,
        Y0=Y0,
    )
    return ctx


def ctx_key(ctx):
    return (
        ctx["N"],
        round(ctx["nbar"], 8),
        round(ctx["K"], 12),
        round(ctx["kappa1"], 14),
        round(ctx["n_th"], 12),
        round(ctx["kappa_phi"], 14),
    )


# --------------------------------------------------------------------------
# PTM extraction
# --------------------------------------------------------------------------
def ptm_from_out(out, logical, N):
    ptm = np.zeros((4, 4), dtype=complex)
    for i, pi in enumerate(PAULIS):
        Li = logical[pi]
        for j in range(4):
            rho = out[:, j].reshape(N, N)
            ptm[i, j] = np.trace(Li @ rho) / 2.0
    return ptm


def gate_summary(ptm, T=None):
    """Extract Round-1 compatible error metrics plus coherent/incoherent split."""
    r = ptm.real
    p_x = 0.5 * (1.0 - r[3, 3])
    p_z = 0.5 * (1.0 + r[1, 1])
    theta = math.atan2(r[2, 1], r[1, 1])
    delta = abs(abs(theta) - math.pi)
    lam = math.hypot(r[1, 1], r[2, 1])  # coherence amplitude of (X,Y) block
    p_z_coh = 0.5 * (1.0 - math.cos(delta))
    p_z_incoh = 0.5 * (1.0 - lam)
    fid = float((np.trace(TARGET_PTM @ r) + 2.0) / 6.0)
    # exact Pauli-channel probabilities for a unital channel
    p_I = 0.25 * (1.0 + r[1, 1] + r[2, 2] + r[3, 3])
    p_X = 0.25 * (1.0 + r[1, 1] - r[2, 2] - r[3, 3])
    p_Y = 0.25 * (1.0 - r[1, 1] + r[2, 2] - r[3, 3])
    p_Z = 0.25 * (1.0 - r[1, 1] - r[2, 2] + r[3, 3])
    out = dict(
        T_gate=None if T is None else float(T),
        F_avg=float(fid),
        p_X_gate=float(p_x),
        p_Z_gate=float(p_z),
        p_Z_coherent=float(p_z_coh),
        p_Z_incoherent=float(p_z_incoh),
        theta_actual_rad=float(theta),
        angle_error_rad=float(delta),
        coherence_amplitude=float(lam),
        R_XX=float(r[1, 1]),
        R_YY=float(r[2, 2]),
        R_ZZ=float(r[3, 3]),
        R_XY=float(r[1, 2]),
        R_YX=float(r[2, 1]),
        p_I_pauli=float(p_I),
        p_X_pauli=float(p_X),
        p_Y_pauli=float(p_Y),
        p_Z_pauli=float(p_Z),
        trace_preservation_deviation=float(np.linalg.norm(r[0] - np.array([1.0, 0.0, 0.0, 0.0]))),
        unitality_deviation=float(np.linalg.norm(r[1:, 0])),
    )
    return out


# --------------------------------------------------------------------------
# Pulse shapes (normalised so that mean_{[0,1]} w = 1)
#   eps(t) = eps_bar * w(t/T),  eps_bar = pi/(4 alpha T)
#   so that  int_0^T 4 alpha eps(t) dt = pi  (exact Z(pi) area).
# --------------------------------------------------------------------------
def shape_value(kind, s):
    s = np.asarray(s, dtype=float)
    if kind == "square":
        return np.ones_like(s)
    if kind == "hann":
        return 2.0 * np.sin(np.pi * s) ** 2
    if kind == "blackman":
        return (
            0.42 - 0.5 * np.cos(2.0 * np.pi * s) + 0.08 * np.cos(4.0 * np.pi * s)
        ) / 0.42
    if kind == "sin4":
        return (8.0 / 3.0) * np.sin(np.pi * s) ** 4
    if kind == "sin6":
        return (16.0 / 5.0) * np.sin(np.pi * s) ** 6
    if kind.startswith("trap"):
        # trapezoid: cosine ramps of width tau at both edges
        tau = float(kind.split("_")[1])
        raw = np.ones_like(s)
        lo = s < tau
        hi = s > 1.0 - tau
        raw[lo] = 0.5 * (1.0 - np.cos(np.pi * s[lo] / tau))
        raw[hi] = 0.5 * (1.0 - np.cos(np.pi * (1.0 - s[hi]) / tau))
        return raw / (1.0 - tau)
    raise ValueError(f"unknown shape {kind}")


def shape_deriv(kind, s):
    """d/ds of the normalised shape w(s)."""
    s = np.asarray(s, dtype=float)
    if kind == "square":
        return np.zeros_like(s)
    if kind == "hann":
        return 2.0 * np.pi * np.sin(2.0 * np.pi * s)
    if kind == "blackman":
        return (np.pi * np.sin(2.0 * np.pi * s) - 0.16 * 2.0 * np.pi * np.sin(4.0 * np.pi * s)) / 0.42
    if kind == "sin4":
        return (32.0 * np.pi / 3.0) * np.sin(np.pi * s) ** 3 * np.cos(np.pi * s)
    if kind == "sin6":
        return (16.0 / 5.0) * 6.0 * np.sin(np.pi * s) ** 5 * np.cos(np.pi * s) * np.pi
    if kind.startswith("trap"):
        tau = float(kind.split("_")[1])
        out = np.zeros_like(s)
        lo = s < tau
        hi = s > 1.0 - tau
        out[lo] = 0.5 * np.pi * np.sin(np.pi * s[lo] / tau) / tau
        out[hi] = -0.5 * np.pi * np.sin(np.pi * (1.0 - s[hi]) / tau) / tau
        return out / (1.0 - tau)
    raise ValueError(f"unknown shape {kind}")


def shape_rms(kind):
    """sqrt(mean_{[0,1]} w(s)^2) -- controls the eps^2 integrals."""
    s = np.linspace(0.0, 1.0, 20001)
    w = shape_value(kind, s)
    return float(math.sqrt(np.trapezoid(w**2, s)))


# --------------------------------------------------------------------------
# Exact propagation for a *time independent* generator
# --------------------------------------------------------------------------
def drive_superoperator(ctx, H_drive):
    return cl._apply_liouvillian(H_drive, [], ctx["N"])


def propagate_static(ctx, H_drive, T):
    """Exact exp((L0 + L_drive) T) applied to the 4 logical Pauli operators."""
    L = (ctx["L0"] + drive_superoperator(ctx, H_drive)).toarray()
    P = expm(L * float(T))
    return P @ ctx["Y0"]


def simulate_square(ctx, eps_z, T):
    """Square pulse H = eps_z (a + a^dag) held for T; exact dense expm."""
    H = (eps_z * (ctx["a"] + ctx["adag"])).tocsr()
    out = propagate_static(ctx, H, T)
    return out


# --------------------------------------------------------------------------
# Strang splitting integrator for time-dependent drives
# --------------------------------------------------------------------------
_EHALF_CACHE = {}


def get_ehalf(ctx, dt):
    key = ctx_key(ctx) + (round(float(dt), 12),)
    if key not in _EHALF_CACHE:
        _EHALF_CACHE[key] = expm(ctx["L0d"] * (float(dt) / 2.0))
    return _EHALF_CACHE[key]


def propagate_splitting(ctx, T, nsteps, g_mid, h_mid):
    """Strang splitting: e^{L0 dt/2} e^{-i H dt} e^{L0 dt/2} per step.

    H(t) = g(t) (a + a^dag) + h(t) i (a^dag - a).
    The drive step is exact:  exp(-i H dt) = D(beta), beta = dt (h - i g).
    """
    dt = float(T) / nsteps
    Ehalf = get_ehalf(ctx, dt)
    N = ctx["N"]
    a_d = ctx["a"].toarray()
    adag_d = ctx["adag"].toarray()
    rho = ctx["Y0"].reshape(N, N, 4).copy()
    for m in range(nsteps):
        rho = (Ehalf @ rho.reshape(N * N, 4)).reshape(N, N, 4)
        beta = dt * (h_mid[m] - 1j * g_mid[m])
        if abs(beta) > 0.0:
            U = expm(beta * adag_d - np.conj(beta) * a_d)
            rho = np.einsum("ij,jlm,kl->ikm", U, rho, U.conj())
        rho = (Ehalf @ rho.reshape(N * N, 4)).reshape(N, N, 4)
    return rho.reshape(N * N, 4)


def pulse_grids(kind, T, nsteps, alpha, beta_drag=0.0, lambda_perp=0.0, area=math.pi):
    """Midpoint grids g_mid, h_mid for eps(t) = eps_bar w(t/T).

    eps_bar = area / (4 alpha T), i.e. exact Z(rotation=area) area.
    h(t) = beta_drag * d eps/dt + lambda_perp * eps(t)
    """
    dt = float(T) / nsteps
    s = (np.arange(nsteps) + 0.5) / nsteps
    w = shape_value(kind, s)
    eps = (area / (4.0 * alpha * T)) * w
    if beta_drag != 0.0 or lambda_perp != 0.0:
        dw = shape_deriv(kind, s)
        deps_dt = (area / (4.0 * alpha * T)) * dw / T
        h = beta_drag * deps_dt + lambda_perp * eps
    else:
        h = np.zeros(nsteps)
    return eps, h


def simulate_pulse(
    ctx,
    kind,
    T,
    nsteps,
    beta_drag=0.0,
    lambda_perp=0.0,
    area=math.pi,
):
    """One Strang-splitting pulse simulation; returns PTM summary dict."""
    eps, h = pulse_grids(
        kind, T, nsteps, ctx["alpha"], beta_drag=beta_drag, lambda_perp=lambda_perp, area=area
    )
    out = propagate_splitting(ctx, T, nsteps, eps, h)
    ptm = ptm_from_out(out, ctx["logical"], ctx["N"])
    return gate_summary(ptm, T=T)


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------
def fit_inverse_powers(T_values, y_values, powers=(1, 2, 3)):
    """Least-squares fit y = sum_k c_k / T^k."""
    T = np.asarray(T_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    design = np.column_stack([T ** (-p) for p in powers])
    coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ coeffs
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return dict(
        powers=list(powers),
        coeffs=[float(c) for c in coeffs],
        r2=float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0,
        rel_residuals=[float((p - v) / max(abs(v), 1e-300)) for p, v in zip(pred, y)],
    )


def _json_default(o):
    if isinstance(o, complex):
        return {"re": float(o.real), "im": float(o.imag)}
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def save_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, default=_json_default), encoding="utf-8"
    )


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
