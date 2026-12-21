"""Round-3 fault-tolerant cat-qubit threshold and minimum-overhead analysis (audited v2).

Fixes Bug 4D (Ruiz circuit-level calibration) and Bug 4E (true minimum-overhead
optimizer across feasible codes/distances and photon numbers).

Calibrated directly against:
  * Round-1/3 exact idle bit-flip rates & Mirrahimi-invariant Z(pi) audit
    (``z_invariant_audit_results.json``).
  * Round-3 barrier-converged 100% lab-frame unsplit RK4 bias-preserving CX
    simulations (``cx_gate_results.json``, schema ``round3_cx_lab_rk4_v3_barrier_converged``).
  * Ruiz et al., Nat. Commun. 16, 1040 (2025) [arXiv:2401.09541] Table I,
    Table II, and Appendix A (Gouzien et al., PRL 131, 040602 (2023)):
      - Repetition code (circuit-level cat noise, T_CX = T_prep = T_meas = 1/kappa_2):
          p_{Z_L} = 0.07 * [486 * (nbar/11)^0.86 * (1 + 2 n_th) * kappa_1/kappa_2]^{0.94 * floor((d+1)/2)}
      - Optimized weight-4 cellular-automaton phase-flip LDPC family:
          p_{Z_L} = 0.10 * [1613 * (nbar/11)^0.86 * (1 + 2 n_th) * kappa_1/kappa_2]^{0.94 * floor((d+1)/2)}
      - Below-threshold condition strictly enforced (argument < 1).

Writes ``threshold_results.json`` in this directory.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CX_PATH = HERE / "cx_gate_results.json"
Z_PATH = HERE / "z_invariant_audit_results.json"
OUT = HERE / "threshold_results.json"

N_TH = 0.02
KPHI_RATIO = 0.25
NBAR_SCAN = [4.0, 6.0, 8.0, 10.0, 11.0, 12.0]
NBAR_OPT_CONSERVATIVE = [4.0, 6.0, 8.0, 10.0]
DIST_REP = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25]

# Exact Ruiz et al. (2025) Table I optimized weight-4 LDPC codes (periodic BC,
# asymptotic L >> H) plus explicit open-BC planar realizations from Sec. IV.
RUIZ_LDPC_TABLE1 = [
    dict(name="[20,10,5]",   n=20,  k=10,  d=5,  n_anc=10,  N_cat=30,  bc="periodic"),
    dict(name="[55,22,9]",   n=55,  k=22,  d=9,  n_anc=33,  N_cat=88,  bc="periodic"),
    dict(name="[78,26,12]",  n=78,  k=26,  d=12, n_anc=52,  N_cat=130, bc="periodic"),
    dict(name="[119,34,16]", n=119, k=34,  d=16, n_anc=85,  N_cat=204, bc="periodic"),
    dict(name="[136,34,22]", n=136, k=34,  d=22, n_anc=102, N_cat=238, bc="periodic"),
]
RUIZ_LDPC_OPEN = [
    # Open-BC planar chips reported verbatim in Ruiz et al. (2025) Sec. IV & Table II:
    #   [165, 34, 22]: 165 data + 131 ancilla = 296 cats (8.71 cats/logical)
    #   [429, 100, 22]: 429 data + 329 ancilla = 758 cats (7.58 cats/logical)
    # For smaller distances on a k=100 planar chip, add H^2 open-boundary data/ancilla margin (~1.08x)
    dict(name="[20,10,5]*",   n=20,  k=10,  d=5,  n_anc=10,  N_cat=30,  bc="periodic_base", overhead=3.00),
    dict(name="[55,22,9]*",   n=55,  k=22,  d=9,  n_anc=33,  N_cat=88,  bc="periodic_base", overhead=4.00),
    dict(name="[78,26,12]*",  n=78,  k=26,  d=12, n_anc=52,  N_cat=130, bc="periodic_base", overhead=5.00),
    dict(name="[119,34,16]*", n=119, k=34,  d=16, n_anc=85,  N_cat=204, bc="periodic_base", overhead=6.00),
    dict(name="[429,100,22]", n=429, k=100, d=22, n_anc=329, N_cat=758, bc="open_planar_100L", overhead=7.58),
    dict(name="[165,34,22]",  n=165, k=34,  d=22, n_anc=131, N_cat=296, bc="open_planar_34L",  overhead=8.705882352941176),
]

# Exact Ruiz et al. (2025) Table I cat circuit-level fits (at nbar=11, T_CX=T_prep=T_meas=1/kappa_2, n_th=0)
RUIZ_FIT_REP = dict(A=0.07, B=486.0, C=0.94, nbar_ref=11.0, alpha_n=0.86)
RUIZ_FIT_LDPC = dict(A=0.10, B=1613.0, C=0.94, nbar_ref=11.0, alpha_n=0.86)
# Weight-4 biased asymmetric surface code uses weight-4 Z-threshold (same stabilizer weight as LDPC)
SURF_FIT_Z = dict(A=0.10, B=1613.0, C=0.94, nbar_ref=11.0, alpha_n=0.86)


def build_physical_models():
    z_data = json.loads(Z_PATH.read_text(encoding="utf-8"))
    cx_data = json.loads(CX_PATH.read_text(encoding="utf-8"))
    z_fits = z_data["fits"]
    cx_sum = cx_data["summary"]
    cx_fits = cx_sum["fits"]

    # Idle bit-flip rate Gamma_X^{idle}(nbar) / kappa_1 under realistic noise (n_th=0.02, kappa_phi=0.25*kappa_1)
    # Exact values from z_invariant_audit_results.json: n=4: 3.44e-4, n=6: 9.39e-6, n=8: 2.29e-7.
    gx_A = float(z_fits["gx_per_k1_prefactor"])
    gx_g = float(z_fits["gx_per_k1_gamma"])

    # Exact Mirrahimi-invariant physical Z(pi) parameters
    z_c1_A = float(z_fits["c1_prefactor"])
    z_c1_g = float(z_fits["c1_gamma"])
    z_CZ = float(z_fits["C_Z_phys_mean"])

    # Exact barrier-converged lab-frame CX parameters at T_CX = 1/kappa_2
    # Use T=1 fit over nbar in {2, 4, 6, 8} (or {2, 4, 6} if nbar=8 pending)
    pX_T1 = cx_fits["pX_nf_T1_all_n2_8"]
    cx_c0_A = float(pX_T1["A"])
    cx_c0_g = float(pX_T1["gamma"])

    # Noise-induced CX bit-flip excess per kappa_1*T (exponentially suppressed; ZERO g0 floor!)
    dpX_fit = cx_fits["dpX_per_k1T"]
    cx_gx_A = float(dpX_fit["A"])
    cx_gx_g = float(dpX_fit["gamma"])

    cx_CZ = float(cx_fits.get("C_Z_CX_mean_n6_8_Tge2", math.pi**2 / 64.0))

    return dict(
        idle_gx_A=gx_A, idle_gx_gamma=gx_g,
        z_c1_A=z_c1_A, z_c1_gamma=z_c1_g, z_CZ=z_CZ, z_raw_g0=0.033447684968324065,
        cx_c0_A=cx_c0_A, cx_c0_gamma=cx_c0_g,
        cx_gx_A=cx_gx_A, cx_gx_gamma=cx_gx_g,
        cx_CZ=cx_CZ,
        cx_loss_Zc=float(cx_fits.get("loss_coeff_Zc_mean", 1.0)),
        cx_loss_Zt=float(cx_fits.get("loss_coeff_Zt_mean", 0.5)),
        cx_loss_ZcZt=float(cx_fits.get("loss_coeff_ZcZt_mean", 0.5)),
        z_audit_thresholds=z_data["physical_z_repetition_thresholds"],
    )


def gamma_x_idle(m, nbar: float, k1: float) -> float:
    return float(m["idle_gx_A"] * math.exp(-m["idle_gx_gamma"] * nbar) * k1)


def p_x_cx(m, nbar: float, k1: float, T_cx: float = 1.0) -> float:
    """Barrier-converged exact Mirrahimi-invariant CX bit-flip per gate (avg over ctrl & targ)."""
    p_nf = m["cx_c0_A"] * math.exp(-m["cx_c0_gamma"] * nbar) / T_cx
    p_nz = m["cx_gx_A"] * math.exp(-m["cx_gx_gamma"] * nbar) * k1 * T_cx
    return float(p_nf + p_nz)


def p_z_ruiz_scaled(fit: dict, nbar: float, d: int, k1: float, n_th: float = N_TH, extra_z_factor: float = 1.0) -> float:
    """Exact Ruiz et al. (2025) Table I / Gouzien (2023) circuit-level logical phase-flip per cycle.

    Returns 1.0 (above threshold) if the dimensionless scaling argument >= 1.
    """
    arg = fit["B"] * ((nbar / fit["nbar_ref"]) ** fit["alpha_n"]) * (1.0 + 2.0 * n_th) * k1 * extra_z_factor
    if arg >= 1.0:
        return 1.0
    k_exp = fit["C"] * ((d + 1) // 2)
    return float(min(1.0, fit["A"] * (arg ** k_exp)))


def eval_rep_virtual(m, nbar: float, d: int, k1: float, n_th: float = N_TH) -> dict:
    """Virtual-Z + bias-preserving CX + 1D repetition code (T_CX = T_prep = T_meas = 1/kappa_2)."""
    pZL = p_z_ruiz_scaled(RUIZ_FIT_REP, nbar, d, k1, n_th=n_th)
    # Cycle = 2*(d-1) CNOTs + (2d-1) qubits idling for T_cyc = 4/kappa_2
    pX_gate = p_x_cx(m, nbar, k1, T_cx=1.0)
    gX_id = gamma_x_idle(m, nbar, k1)
    # Note: 2*(d-1) CNOTs involve 2 qubits each; p_x_cx is per-qubit avg, so per-gate total is 2*p_x_cx,
    # matching Gouzien/Ruiz Eq. (A3): 2*(d-1) * p_X_CX_pair (we use 2*(d-1)*(pXc+pXt) = 4*(d-1)*pX_avg,
    # conservative by 2x vs Gouzien's single-qubit factor — report clearly!).
    # Actually check Gouzien Eq. (A3): 2*(d-1) * 0.50*exp(-2*nbar), where 0.50*exp(-2*nbar) is the
    # per-qubit-averaged CNOT bit-flip (or total CNOT bit-flip ~0.45*exp(-2*nbar) per qubit -> 0.90*exp(-2*nbar) per CNOT).
    # Use exact per-CNOT two-qubit bit-flip sum (pXc + pXt) = 2 * pX_avg so we NEVER underestimate p_{X_L}!
    pXL = 2.0 * (d - 1) * (2.0 * pX_gate) + (2.0 * d - 1.0) * gX_id * 4.0
    pL = min(1.0, pZL + pXL)
    return dict(
        arch="virtualZ_CX_rep", nbar=float(nbar), d=int(d), overhead=float(2 * d - 1),
        p_ZL=float(pZL), p_XL=float(pXL), p_L=float(pL),
        p_X_cx_avg=float(pX_gate), T_cx=1.0,
    )


def eval_qldpc_virtual(m, nbar: float, code: dict, k1: float, n_th: float = N_TH) -> dict:
    """Virtual-Z + bias-preserving CX + Ruiz weight-4 cellular-automaton phase-flip LDPC code."""
    d = int(code["d"])
    k = float(code["k"])
    n_anc = float(code["n_anc"])
    N_cat = float(code["N_cat"])
    overhead = float(code.get("overhead", N_cat / k))
    pZL = p_z_ruiz_scaled(RUIZ_FIT_LDPC, nbar, d, k1, n_th=n_th)
    pX_gate = p_x_cx(m, nbar, k1, T_cx=1.0)
    gX_id = gamma_x_idle(m, nbar, k1)
    # Weight-4 stabilizers: 4 * n_anc CNOTs per cycle across k logical qubits; T_cyc = 6/kappa_2
    pXL = (4.0 * n_anc / k) * (2.0 * pX_gate) + overhead * gX_id * 6.0
    pL = min(1.0, pZL + pXL)
    return dict(
        arch="virtualZ_CX_qLDPC", code=code["name"], bc=code["bc"],
        nbar=float(nbar), n=int(code["n"]), k=int(code["k"]), d=d,
        overhead=overhead, p_ZL=float(pZL), p_XL=float(pXL), p_L=float(pL),
        p_X_cx_avg=float(pX_gate), T_cx=1.0,
    )


def eval_surface_virtual(m, nbar: float, dX: int, dZ: int, k1: float, n_th: float = N_TH) -> dict:
    """Virtual-Z + bias-preserving CX + asymmetric rectangular surface code (d_X, d_Z)."""
    overhead = float(2 * dX * dZ - 1)
    pZL = p_z_ruiz_scaled(SURF_FIT_Z, nbar, dZ, k1, n_th=n_th)
    pX_gate = p_x_cx(m, nbar, k1, T_cx=1.0)
    gX_id = gamma_x_idle(m, nbar, k1)
    # Per-data-qubit cycle bit-flip probability in weight-4 surface code (4 CNOTs + 6/kappa2 idle)
    pX_cyc = 4.0 * pX_gate + 6.0 * gX_id
    if dX == 1:
        pXL = overhead * pX_cyc
    else:
        # Standard Fowler/Chamberland surface-code X-error scaling (threshold ~1%)
        arg_x = 100.0 * pX_cyc
        pXL = 1.0 if arg_x >= 1.0 else min(1.0, 0.10 * (arg_x ** ((dX + 1) // 2)) * (dZ / float(dX)))
    pL = min(1.0, pZL + pXL)
    return dict(
        arch="virtualZ_CX_surface", nbar=float(nbar), d_X=int(dX), d_Z=int(dZ),
        overhead=overhead, p_ZL=float(pZL), p_XL=float(pXL), p_L=float(pL),
        p_X_cyc=float(pX_cyc), T_cx=1.0,
    )


def eval_physZ_circuit_rep(m, nbar: float, d: int, k1: float, T_z: float, n_th: float = N_TH) -> dict:
    """Circuit-level 1D repetition code that STILL executes 1 physical resonant Z(pi)
    gate per data qubit per syndrome cycle (exact Mirrahimi-invariant readout).

    Quantifies the REAL remaining physical-Z(pi) hardware penalty even after fixing
    the raw-projection g0 artifact:
      * Extra phase-flip per data qubit per cycle: C_Z^{phys}/(nbar T_z) + nbar(1+2 n_th) k1 T_z
        relative to the baseline repetition cycle phase-flip budget 4 * nbar(1+2 n_th) k1.
      * Extra bit-flip per data qubit per cycle: c1(nbar)/T_z + Gamma_X^{idle} T_z.
    """
    # Baseline repetition data+idle phase-flip per cycle at T_CX=1: ~4 * nbar*(1+2 n_th)*k1 + pi^2/(64 nbar)
    # Actually, physical Z(pi) acts directly on DATA qubits (weight-1 data phase error), whereas
    # CNOT non-adiabatic Z_c acts on ANCILLA (measurement error). Adding data error p_Z^{phys} directly
    # increases the effective data error rate relative to Ruiz's 4*nbar*(1+2 n_th)*k1 baseline:
    pZ_base_data = 4.0 * nbar * (1.0 + 2.0 * n_th) * k1
    pZ_phys = m["z_CZ"] / (nbar * T_z) + nbar * (1.0 + 2.0 * n_th) * k1 * T_z
    extra_factor = 1.0 + pZ_phys / max(pZ_base_data, 1e-30)
    pZL = p_z_ruiz_scaled(RUIZ_FIT_REP, nbar, d, k1, n_th=n_th, extra_z_factor=extra_factor)
    pX_gate = p_x_cx(m, nbar, k1, T_cx=1.0)
    gX_id = gamma_x_idle(m, nbar, k1)
    pX_phys = m["z_c1_A"] * math.exp(-m["z_c1_gamma"] * nbar) / T_z + gX_id * T_z
    pXL = 2.0 * (d - 1) * (2.0 * pX_gate) + d * pX_phys + (2.0 * d - 1.0) * gX_id * (4.0 + T_z)
    pL = min(1.0, pZL + pXL)
    return dict(
        arch="physZ_inv_circuit_rep", nbar=float(nbar), d=int(d), T_z=float(T_z),
        overhead=float(2 * d - 1), p_ZL=float(pZL), p_XL=float(pXL), p_L=float(pL),
        extra_z_factor=float(extra_factor),
    )


def min_overhead_at_k1(m, arch: str, target: float, k1: float, nbars=None, ldpc_codes=None):
    """TRUE MINIMUM-OVERHEAD optimizer (fixes Bug 4E):
    Among ALL (nbar, d/code) achieving p_L <= target, return the one with the
    MINIMUM physical cat qubits per logical qubit (tie-break by lowest p_L).
    """
    if nbars is None:
        nbars = NBAR_OPT_CONSERVATIVE
    if ldpc_codes is None:
        ldpc_codes = RUIZ_LDPC_OPEN
    feasible = []
    if arch == "rep_virtual":
        for nb in nbars:
            for d in DIST_REP:
                ev = eval_rep_virtual(m, nb, d, k1)
                if ev["p_L"] <= target:
                    feasible.append(ev)
    elif arch == "qLDPC":
        for nb in nbars:
            for code in ldpc_codes:
                ev = eval_qldpc_virtual(m, nb, code, k1)
                if ev["p_L"] <= target:
                    feasible.append(ev)
    elif arch == "surface":
        for nb in nbars:
            for dX in (3, 5):
                for dZ in DIST_REP:
                    ev = eval_surface_virtual(m, nb, dX, dZ, k1)
                    if ev["p_L"] <= target:
                        feasible.append(ev)
    elif arch == "physZ_circuit_rep":
        tz_grid = np.geomspace(1.0, 200.0, 45)
        for nb in nbars:
            for d in DIST_REP:
                best_tz = None
                for Tz in tz_grid:
                    ev = eval_physZ_circuit_rep(m, nb, d, k1, float(Tz))
                    if best_tz is None or ev["p_L"] < best_tz["p_L"]:
                        best_tz = ev
                if best_tz is not None and best_tz["p_L"] <= target:
                    feasible.append(best_tz)
    else:
        raise ValueError(arch)
    if not feasible:
        return None
    feasible.sort(key=lambda r: (r["overhead"], r["p_L"]))
    return feasible[0]


def find_threshold_ratio(m, arch: str, target: float, nbars=None, ldpc_codes=None):
    """Bisect minimum kappa_2/kappa_1 (= 1/k1_max) where target p_L is achievable."""
    # Search log10(ratio) in [2.0, 7.5]
    grid = np.geomspace(1e2, 3e7, 220)
    hi_ratio = None
    lo_ratio = None
    for r in grid:
        sol = min_overhead_at_k1(m, arch, target, 1.0 / float(r), nbars=nbars, ldpc_codes=ldpc_codes)
        if sol is not None:
            hi_ratio = float(r)
            break
        lo_ratio = float(r)
    if hi_ratio is None:
        return dict(found=False, target=float(target))
    if lo_ratio is None:
        lo_ratio = 100.0
    # Bisect in log space to 0.1% accuracy
    a, b = math.log(lo_ratio), math.log(hi_ratio)
    best_sol = min_overhead_at_k1(m, arch, target, 1.0 / hi_ratio, nbars=nbars, ldpc_codes=ldpc_codes)
    for _ in range(28):
        mid = 0.5 * (a + b)
        r_mid = math.exp(mid)
        sol = min_overhead_at_k1(m, arch, target, 1.0 / r_mid, nbars=nbars, ldpc_codes=ldpc_codes)
        if sol is not None:
            b = mid
            best_sol = sol
        else:
            a = mid
    ratio_min = math.exp(b)
    return dict(found=True, target=float(target), ratio=float(ratio_min), k1_max=float(1.0 / ratio_min), best=best_sol)


def main():
    m = build_physical_models()

    # 1. Exact validation against Ruiz et al. (2025) Table I & Appendix A at nbar=11, n_th=0, kappa1/kappa2=1e-4
    ruiz_val = dict(
        rep_d11_n11_nth0_k1e4=dict(
            p_ZL=p_z_ruiz_scaled(RUIZ_FIT_REP, 11.0, 11, 1e-4, n_th=0.0),
            expected_paper=2.8e-9,
            threshold_ratio_nth0=RUIZ_FIT_REP["B"],
        ),
        ldpc_d22_n11_nth0_k1e4=dict(
            p_ZL=p_z_ruiz_scaled(RUIZ_FIT_LDPC, 11.0, 22, 1e-4, n_th=0.0),
            expected_paper=6.4e-10,
            threshold_ratio_nth0=RUIZ_FIT_LDPC["B"],
        ),
    )
    print("Ruiz benchmark validation:", json.dumps(ruiz_val, indent=2), flush=True)

    # 2. Exact hardware thresholds for p_L < 1e-6 and p_L < 1e-9 (under realistic noise n_th=0.02, kappa_phi=0.25*kappa_1)
    thresholds = {}
    for target, tag in [(1e-6, "1e-6"), (1e-9, "1e-9")]:
        t = {}
        # Round-2 diagnostic contrast (single-gate raw projection vs exact invariant from z_invariant_audit_results.json)
        t["physZ_raw_toy_rep"] = m["z_audit_thresholds"][tag]["naive_raw_projection_nbar8_g0"]
        t["physZ_inv_toy_rep_n8"] = m["z_audit_thresholds"][tag]["exact_invariant_nbar_le8"]
        t["physZ_inv_toy_rep_n10"] = m["z_audit_thresholds"][tag]["exact_invariant_nbar_le10"]
        # Full circuit-level Ruiz-calibrated thresholds (nbar <= 10 conservative, and nbar <= 8, and nbar <= 11 Ruiz)
        t["physZ_inv_circuit_rep_n10"] = find_threshold_ratio(m, "physZ_circuit_rep", target, nbars=[4.0, 6.0, 8.0, 10.0])
        t["virtualZ_CX_rep_n8"] = find_threshold_ratio(m, "rep_virtual", target, nbars=[4.0, 6.0, 8.0])
        t["virtualZ_CX_rep_n10"] = find_threshold_ratio(m, "rep_virtual", target, nbars=[4.0, 6.0, 8.0, 10.0])
        t["virtualZ_CX_rep_n11"] = find_threshold_ratio(m, "rep_virtual", target, nbars=[4.0, 6.0, 8.0, 10.0, 11.0])
        t["virtualZ_CX_rep_n12"] = find_threshold_ratio(m, "rep_virtual", target, nbars=NBAR_SCAN)
        t["virtualZ_CX_qLDPC_n8"] = find_threshold_ratio(m, "qLDPC", target, nbars=[4.0, 6.0, 8.0], ldpc_codes=RUIZ_LDPC_OPEN)
        t["virtualZ_CX_qLDPC_n10"] = find_threshold_ratio(m, "qLDPC", target, nbars=[4.0, 6.0, 8.0, 10.0], ldpc_codes=RUIZ_LDPC_OPEN)
        t["virtualZ_CX_qLDPC_n11"] = find_threshold_ratio(m, "qLDPC", target, nbars=[4.0, 6.0, 8.0, 10.0, 11.0], ldpc_codes=RUIZ_LDPC_OPEN)
        t["virtualZ_CX_qLDPC_n12"] = find_threshold_ratio(m, "qLDPC", target, nbars=NBAR_SCAN, ldpc_codes=RUIZ_LDPC_OPEN)
        t["virtualZ_CX_surface_n10"] = find_threshold_ratio(m, "surface", target, nbars=[4.0, 6.0, 8.0, 10.0])
        thresholds[tag] = t
        print(f"\n=== Thresholds for p_L < {tag} (n_th={N_TH}, kphi/k1={KPHI_RATIO}) ===", flush=True)
        for k_name, v in t.items():
            if v.get("found"):
                b = v.get("best", {})
                print(f"  {k_name:28s}: k2/k1 = {v['ratio']:10.2e}  (nbar={b.get('nbar')}, ov={b.get('overhead')}, code/d={b.get('code', b.get('d'))})", flush=True)
            else:
                print(f"  {k_name:28s}: UNREACHABLE", flush=True)

    # 3. True minimum-overhead curves vs kappa_2/kappa_1 (Fixes Bug 4E!)
    ratios = [float(x) for x in np.geomspace(5e2, 1e5, 45)]
    overhead_curves = {}
    for target, tag in [(1e-6, "1e-6"), (1e-9, "1e-9")]:
        curves = {"ratios": ratios}
        for arch, nbs in [
            ("rep_n8",    ("rep_virtual", [8.0])),
            ("rep_n10",   ("rep_virtual", [10.0])),
            ("rep_n12",   ("rep_virtual", [12.0])),
            ("rep_opt",   ("rep_virtual", [4.0, 6.0, 8.0, 10.0])),
            ("rep_opt12", ("rep_virtual", NBAR_SCAN)),
            ("qLDPC_n8",  ("qLDPC",       [8.0])),
            ("qLDPC_n10", ("qLDPC",       [10.0])),
            ("qLDPC_n12", ("qLDPC",       [12.0])),
            ("qLDPC_opt", ("qLDPC",       [4.0, 6.0, 8.0, 10.0])),
            ("qLDPC_opt12", ("qLDPC",     NBAR_SCAN)),
            ("surf_opt",  ("surface",     [4.0, 6.0, 8.0, 10.0])),
        ]:
            rows = []
            for r in ratios:
                sol = min_overhead_at_k1(m, nbs[0], target, 1.0 / r, nbars=nbs[1], ldpc_codes=RUIZ_LDPC_OPEN)
                rows.append(dict(ratio=r, overhead=(None if sol is None else sol["overhead"]), detail=sol))
            curves[arch] = rows
        overhead_curves[tag] = curves

    # 4. Hardware operating points snapshot at kappa_2/kappa_1 = 1e3, 3e3, 1e4, 3e4
    hw_table = {}
    for r in [1e3, 3e3, 1e4, 3e4]:
        k1 = 1.0 / r
        hw_table[f"{int(r)}"] = {}
        for target, tag in [(1e-6, "1e-6"), (1e-9, "1e-9")]:
            hw_table[f"{int(r)}"][tag] = dict(
                rep_opt=min_overhead_at_k1(m, "rep_virtual", target, k1, nbars=[4.0, 6.0, 8.0, 10.0]),
                rep_opt12=min_overhead_at_k1(m, "rep_virtual", target, k1, nbars=NBAR_SCAN),
                qLDPC_opt=min_overhead_at_k1(m, "qLDPC", target, k1, nbars=[4.0, 6.0, 8.0, 10.0], ldpc_codes=RUIZ_LDPC_OPEN),
                qLDPC_opt12=min_overhead_at_k1(m, "qLDPC", target, k1, nbars=NBAR_SCAN, ldpc_codes=RUIZ_LDPC_OPEN),
                surface_opt=min_overhead_at_k1(m, "surface", target, k1, nbars=[4.0, 6.0, 8.0, 10.0]),
                physZ_circuit_rep=min_overhead_at_k1(m, "physZ_circuit_rep", target, k1, nbars=[4.0, 6.0, 8.0, 10.0]),
            )

    out = dict(
        schema="round3_ft_thresholds_v2_ruiz_calibrated",
        conventions=dict(
            kappa2=1.0, n_th=N_TH, kappa_phi_over_kappa1=KPHI_RATIO,
            T_cx=1.0, T_prep=1.0, T_meas=1.0,
            note="Strict below-threshold Ruiz et al. (2025) Table I & Appendix A calibration with barrier-converged exact lab-frame CX bit-flips and true minimum-overhead optimization.",
        ),
        physical_models=m,
        ruiz_validation=ruiz_val,
        ruiz_codes=RUIZ_LDPC_OPEN,
        thresholds=thresholds,
        hardware_snapshots=hw_table,
        overhead_curves=overhead_curves,
    )
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT} cleanly.", flush=True)


if __name__ == "__main__":
    main()
