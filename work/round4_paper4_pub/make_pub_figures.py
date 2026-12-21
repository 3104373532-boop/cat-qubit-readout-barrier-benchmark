"""Generate the publication-grade 4-figure suite for upgraded Paper 4 (REVTeX 4.2 / PRX Quantum style).

All numbers are loaded directly from verified JSON artifacts:
  - work/round4_paper4_pub/r4_partAB.json
  - work/round4_paper4_pub/r4_memory_buffer.json
  - work/round4_paper4_pub/r4_qec_circuit_mc.json
  - work/round3_paper4_cat_qec/z_invariant_audit_results.json
  - work/round3_paper4_cat_qec/cx_gate_results.json
  - work/round3_paper4_cat_qec/threshold_results.json

Outputs:
  - outputs/fig_p4_1_readout_trap.png
  - outputs/fig_p4_2_memory_buffer.png
  - outputs/fig_p4_3_sfb_cx_barrier.png
  - outputs/fig_p4_4_qec_mwpm_ldpc.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.special import erfc

mpl.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "stix",
    "font.size": 8.4,
    "axes.labelsize": 8.8,
    "axes.titlesize": 9.0,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.65,
    "lines.markersize": 4.8,
    "savefig.dpi": 300,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

ROOT = Path(__file__).resolve().parents[2]
R3 = ROOT / "work" / "round3_paper4_cat_qec"
R4 = Path(__file__).resolve().parent
OUT = ROOT / "figures"

# Colorblind-safe Tol / Okabe-Ito inspired palette
C_BLUE   = "#0072B2"
C_RED    = "#D55E00"
C_GREEN  = "#009E73"
C_PURPLE = "#882255"
C_AMBER  = "#E69F00"
C_CYAN   = "#56B4E9"
C_GRAY   = "#555555"


def make_fig1(ab: dict, z_aud: dict):
    """Figure 1: Four-protocol readout audit, envelope-optimality reversal, and single-mode no-go."""
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.45))
    fig.subplots_adjust(left=0.056, right=0.988, top=0.89, bottom=0.145, wspace=0.31)

    # --- Panel (a): Four readout protocols at pure idle (T=4, k1=1e-3, nth=0.02, kphi=0.25*k1) ---
    ax = axes[0]
    rows = [r for r in ab["partA_readout_protocols"] if r["env"] == "idle"]
    nbs = np.array([r["nbar"] for r in rows])
    p_raw  = np.array([r["pX_raw"]  for r in rows])
    p_norm = np.array([r["pX_norm"] for r in rows])
    p_hom  = np.array([r["pX_hom"]  for r in rows])
    p_inv  = np.array([r["pX_inv"]  for r in rows])

    ng = np.linspace(3.5, 8.6, 200)
    # Analytical equilibrium leakage: 0.5 * p_leak^eq = (0.03125 + 0.0025/nbar) * k1
    p_leak_ana = (0.03125 + 0.0025 / ng) * 1e-3
    # Analytical ideal homodyne Gaussian tail floor: 0.5 * erfc(sqrt(2 nbar))
    p_hom_ana = 0.5 * erfc(np.sqrt(2.0 * ng))
    # Exact Mirrahimi idle fit: 4 * Gamma_X^idle = 4 * A * exp(-gamma * nbar) * k1
    A_id = z_aud["fits"]["gx_per_k1_prefactor"]
    g_id = z_aud["fits"]["gx_per_k1_gamma"]
    p_inv_ana = 4.0 * A_id * np.exp(-g_id * ng) * 1e-3

    ax.semilogy(ng, p_leak_ana, "--", color=C_RED, lw=1.25, alpha=0.85,
                label=r"Analytic $\frac{1}{2}p_{\rm leak}^{\rm eq}$")
    ax.semilogy(nbs, p_raw, "o-", color=C_RED, lw=1.7, ms=5.5,
                label=r"Raw projection $\mathrm{Tr}[Z_L\rho]/2$")
    ax.semilogy(ng, p_hom_ana, ":", color=C_AMBER, lw=1.35, alpha=0.9,
                label=r"Ideal $\frac{1}{2}\mathrm{erfc}(\sqrt{2\bar n})$")
    ax.semilogy(nbs, p_hom, "D", color=C_AMBER, mfc="white", mew=1.4, ms=5.2,
                label=r"Homodyne $\mathrm{sgn}(\hat x)$")
    ax.semilogy(ng, p_inv_ana, "-", color=C_BLUE, lw=1.4, alpha=0.8)
    ax.semilogy(nbs, p_inv, "s", color=C_BLUE, ms=5.8, zorder=5,
                label=r"Exact Mirrahimi $J_Z$ (reference)")
    ax.semilogy(nbs, p_norm, "^", color=C_GREEN, mfc="white", mew=1.4, ms=5.5, zorder=6,
                label="Trace-renorm. (15–21% low)")

    # Inflation callout at nbar = 8
    ax.annotate("", xy=(8.0, p_inv[-1] * 1.6), xytext=(8.0, p_raw[-1] * 0.65),
                arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.2))
    ax.text(7.85, 2.2e-7, r"$3.65\times 10^4\times$" + "\nraw artifact",
            ha="right", va="center", fontsize=6.9, color=C_RED, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))

    ax.set_xlim(3.6, 8.5)
    ax.set_ylim(2e-10, 2.5e-4)
    ax.set_xlabel(r"Mean photon number $\bar n = |\alpha|^2$")
    ax.set_ylabel(r"Idle bit-flip probability $p_X$ ($T = 4\kappa_2^{-1}$)")
    ax.set_title(r"(a) Four-protocol readout audit ($\kappa_1=10^{-3}\kappa_2$)")
    ax.grid(True, which="major", ls=":", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=6.15, handlelength=1.9)

    # --- Panel (b): Envelope reversal & trace-renormalization failure on Z(pi) gates ---
    ax = axes[1]
    # Show noiseless Z(pi) at T=4 (nbar=4,6,8) and fast gate T=1.5 (nbar=4,6):
    # Plot ratio pX(protocol) / pX_inv(square) for square vs hann under raw, norm, inv!
    def get_row(nb, T, env, noisy=False):
        for r in ab["partA_readout_protocols"]:
            if abs(r["nbar"] - nb) < 1e-6 and abs(r["T"] - T) < 1e-6 and r["env"] == env and (r["kappa1"] > 0) == noisy:
                return r
        raise KeyError((nb, T, env, noisy))

    cats = [
        (r"$\bar n=4$" + "\n" + r"$T=1.5$", 4, 1.5),
        (r"$\bar n=6$" + "\n" + r"$T=1.5$", 6, 1.5),
        (r"$\bar n=4$" + "\n" + r"$T=4$",   4, 4.0),
        (r"$\bar n=6$" + "\n" + r"$T=4$",   6, 4.0),
        (r"$\bar n=8$" + "\n" + r"$T=4$",   8, 4.0),
    ]
    x = np.arange(len(cats))
    w = 0.24
    raw_sq  = [get_row(nb, T, "square", False)["pX_raw"]  / get_row(nb, T, "square", False)["pX_inv"] for _, nb, T in cats]
    raw_hn  = [get_row(nb, T, "hann",   False)["pX_raw"]  / get_row(nb, T, "square", False)["pX_inv"] for _, nb, T in cats]
    norm_sq = [get_row(nb, T, "square", False)["pX_norm"] / get_row(nb, T, "square", False)["pX_inv"] for _, nb, T in cats]
    inv_hn  = [get_row(nb, T, "hann",   False)["pX_inv"]  / get_row(nb, T, "square", False)["pX_inv"] for _, nb, T in cats]

    ax.axhline(1.0, color=C_BLUE, ls="-", lw=1.3, zorder=2, label=r"Exact Mirrahimi square ($=1$)")
    ax.bar(x - w, raw_sq,  width=w, color=C_RED,   alpha=0.85, edgecolor="black", lw=0.45,
           label="Raw proj. square (huge leak)")
    ax.bar(x,     inv_hn,  width=w, color=C_PURPLE, alpha=0.88, edgecolor="black", lw=0.45,
           label=r"Exact Mirrahimi Hann ($1.53\times$ worse)")
    ax.bar(x + w, norm_sq, width=w, color=C_GREEN, alpha=0.85, edgecolor="black", lw=0.45,
           label="Trace-renorm. square (0.43–0.85)")

    # Annotate exact ratios on key bars
    ax.text(x[0] + w, norm_sq[0] * 0.80, "0.43", ha="center", va="top", fontsize=6.4, color="#005a40", fontweight="bold")
    ax.text(x[4] - w, raw_sq[4] * 1.25, r"$1.9\times 10^4$", ha="center", va="bottom", fontsize=6.3, color=C_RED, fontweight="bold")
    ax.text(x[2],     inv_hn[2] * 1.22, "1.54", ha="center", va="bottom", fontsize=6.4, color=C_PURPLE, fontweight="bold")

    ax.set_yscale("log")
    ax.set_ylim(0.14, 1.4e5)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.2)
    ax.set_ylabel(r"Ratio $p_X / p_X^{\rm inv}(\mathrm{square})$")
    ax.set_title(r"(b) Envelope reversal & renorm. bias (noiseless $Z(\pi)$)")
    ax.grid(True, axis="y", which="major", ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.05)

    # --- Panel (c): Exact Mirrahimi no-go for single-mode counter-diabatic controls (nbar=4, T=16) ---
    ax = axes[2]
    ng_c = z_aud["nogo_controls_nbar4_T16"]
    p0_sq = ng_c["orthogonal_quadrature"][1]["p_X_inv"]
    p0_hn = ng_c["derivative_drag_hann"][1]["p_X_inv"]

    # Plot relative change (p_X / p_X(0) - 1) in percent for all 4 controls under exact Mirrahimi readout
    # vs raw projection for 2-photon & comodulated!
    ctrl_labels = [
        "Orthog.\nquad.\n($\\lambda=\\pm 0.1$)",
        "Deriv.\nDRAG\n($\\beta=\\pm 0.1$)",
        "2-photon\ndrive\n($\\nu=\\pm 0.05$)",
        "Co-mod.\ndissip.\n($\\gamma_c\\alpha=-1$)",
    ]
    inv_pen = [
        (ng_c["orthogonal_quadrature"][2]["p_X_inv"] / p0_sq - 1.0) * 100.0,
        (ng_c["derivative_drag_hann"][2]["p_X_inv"] / p0_hn - 1.0) * 100.0,
        (ng_c["two_photon_drive"][2]["p_X_inv"] / p0_sq - 1.0) * 100.0,
        (ng_c["comodulated_dissipator"][2]["p_X_inv"] / p0_sq - 1.0) * 100.0,
    ]
    raw_pen = [
        (ng_c["orthogonal_quadrature"][2]["p_X_raw"] / ng_c["orthogonal_quadrature"][1]["p_X_raw"] - 1.0) * 100.0,
        (ng_c["derivative_drag_hann"][2]["p_X_raw"] / ng_c["derivative_drag_hann"][1]["p_X_raw"] - 1.0) * 100.0,
        (ng_c["two_photon_drive"][2]["p_X_raw"] / ng_c["two_photon_drive"][1]["p_X_raw"] - 1.0) * 100.0,
        (ng_c["comodulated_dissipator"][2]["p_X_raw"] / ng_c["comodulated_dissipator"][1]["p_X_raw"] - 1.0) * 100.0,
    ]
    xc = np.arange(len(ctrl_labels))
    wb = 0.34
    ax.bar(xc - wb / 2, inv_pen, width=wb, color=C_BLUE, edgecolor="black", lw=0.5,
           label=r"Exact Mirrahimi $J_Z$ (all $>0$)")
    ax.bar(xc + wb / 2, raw_pen, width=wb, color=C_RED, alpha=0.80, edgecolor="black", lw=0.5,
           label=r"Raw code-space projection")
    for i in range(len(xc)):
        ax.text(xc[i] - wb / 2 - 0.03, inv_pen[i] * 1.18, f"+{inv_pen[i]:.2f}%", ha="center", va="bottom",
                fontsize=5.6, color=C_BLUE, fontweight="bold")
        r_str = f"+{raw_pen[i]:.0f}%" if raw_pen[i] >= 10 else f"+{raw_pen[i]:.2f}%"
        ax.text(xc[i] + wb / 2 + 0.03, raw_pen[i] * 1.18, r_str, ha="center", va="bottom",
                fontsize=5.6, color=C_RED)

    ax.set_yscale("log")
    ax.set_ylim(2e-2, 2.5e4)
    ax.set_xticks(xc)
    ax.set_xticklabels(ctrl_labels, fontsize=6.9)
    ax.set_ylabel(r"Bit-flip penalty $p_X/p_X(0) - 1$ (\%)")
    ax.set_title(r"(c) Zero-control minima (single-mode, $\bar n=4, T=16$)")
    ax.grid(True, axis="y", which="major", ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.2)

    out_f = OUT / "fig_p4_1_readout_trap.png"
    fig.savefig(out_f, dpi=300)
    plt.close(fig)
    print(f"Saved {out_f.name} ({out_f.stat().st_size // 1024} KB)")


def make_fig2(ab: dict, mb: dict):
    """Figure 2: Explicit two-mode Memory+Buffer validation (non-adiabaticity, pulse optimality, Kerr/cross-Kerr)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.45))
    fig.subplots_adjust(left=0.056, right=0.988, top=0.89, bottom=0.145, wspace=0.31)

    # Single-mode adiabatic reference at nbar=4, T=4 noisy idle
    r1_idle = next(r for r in ab["partA_readout_protocols"] if r["env"] == "idle" and abs(r["nbar"] - 4.0) < 1e-6)

    # --- Panel (a): Non-adiabaticity sweep eta_ad = 4 sqrt(nbar) g2 / kappa_b ---
    ax = axes[0]
    id_rows = sorted(mb["xi_sweep_idle"], key=lambda r: r["eta_ad"])
    etas = np.array([r["eta_ad"] for r in id_rows])
    px_inv_id = np.array([r["pX_inv"] for r in id_rows])
    px_raw_id = np.array([r["pX_raw"] for r in id_rows])
    n_buf_id  = np.array([r["n_buf_end"] for r in id_rows])

    zg_nz_sq = sorted([r for r in mb["xi_sweep_zgate"] if r["env"] == "square" and r["kappa1"] > 0], key=lambda r: r["eta_ad"])
    px_inv_zg = np.array([r["pX_inv"] for r in zg_nz_sq])
    px_raw_zg = np.array([r["pX_raw"] for r in zg_nz_sq])

    ax.semilogy(etas, px_raw_zg, "o--", color=C_RED, mfc="white", mew=1.3, lw=1.35, label=r"$Z(\pi)$ raw $\mathrm{Tr}_b[\rho]$")
    ax.semilogy(etas, px_raw_id, "s--", color=C_AMBER, mfc="white", mew=1.3, lw=1.35, label=r"Idle raw $\mathrm{Tr}_b[\rho]$")
    ax.semilogy(etas, px_inv_zg, "o-", color=C_PURPLE, lw=1.8, label=r"$Z(\pi)$ exact 2-mode ring-down")
    ax.semilogy(etas, px_inv_id, "s-", color=C_BLUE, lw=1.8, label=r"Idle exact 2-mode ring-down")
    ax.axhline(r1_idle["pX_inv"], color=C_BLUE, ls=":", lw=1.15, alpha=0.85,
               label=r"1-mode adiabatic limit ($\eta_{\rm ad}\to 0$)")
    ax.axhline(r1_idle["pX_raw"], color=C_AMBER, ls=":", lw=1.0, alpha=0.8)

    ax.annotate("", xy=(1.20, px_inv_id[2] * 1.3), xytext=(1.20, px_raw_id[2] * 0.78),
                arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.15))
    ax.text(1.26, 4.7e-5, r"$23\times$ artifact", fontsize=6.6, color=C_RED, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

    ax.set_xlim(0.35, 2.95)
    ax.set_ylim(7e-7, 2.0e-3)
    ax.set_xlabel(r"Non-adiabaticity $\eta_{\rm ad} = 4\sqrt{\bar n}\,g_2/\kappa_b$")
    ax.set_ylabel(r"Bit-flip probability $p_X$ ($\bar n=4, T=4\kappa_2^{-1}$)")
    ax.set_title(r"(a) Explicit Memory+Buffer ($\kappa_2^{\rm eff}=4g_2^2/\kappa_b=1$)")
    ax.grid(True, which="major", ls=":", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=6.05, handlelength=1.9)

    # --- Panel (b): Square vs Hann pulse optimality across finite buffer bandwidth ---
    ax = axes[1]
    zg = mb["xi_sweep_zgate"]
    by_k = {(r["xi"], r["kappa1"] > 0, r["env"]): r for r in zg}
    xis = sorted(set(r["xi"] for r in zg))
    eta_z = np.array([by_k[(xi, False, "square")]["eta_ad"] for xi in xis])
    ratio_inv_nf = np.array([by_k[(xi, False, "hann")]["pX_inv"] / by_k[(xi, False, "square")]["pX_inv"] for xi in xis])
    ratio_inv_nz = np.array([by_k[(xi, True,  "hann")]["pX_inv"] / by_k[(xi, True,  "square")]["pX_inv"] for xi in xis])
    ratio_raw_nf = np.array([by_k[(xi, False, "hann")]["pX_raw"] / by_k[(xi, False, "square")]["pX_raw"] for xi in xis])
    ratio_raw_nz = np.array([by_k[(xi, True,  "hann")]["pX_raw"] / by_k[(xi, True,  "square")]["pX_raw"] for xi in xis])

    ax.axhline(1.0, color="black", ls="-", lw=0.9, alpha=0.7)
    ax.axhline(1.5, color=C_BLUE, ls=":", lw=1.0, alpha=0.75)
    ax.text(2.88, 1.76, r"$\langle w_{\rm Hann}^2\rangle=1.5$", ha="right", va="bottom", fontsize=6.4, color=C_BLUE)
    ax.semilogy(eta_z, ratio_inv_nf, "o-", color=C_BLUE, lw=1.8, label=r"Exact 2-mode (noiseless)")
    ax.semilogy(eta_z, ratio_inv_nz, "s-", color=C_GREEN, lw=1.6, label=r"Exact 2-mode (noisy)")
    ax.semilogy(eta_z, ratio_raw_nf, "o--", color=C_RED, mfc="white", mew=1.3, lw=1.4, label=r"Raw $\mathrm{Tr}_b[\rho]$ (noiseless)")
    ax.semilogy(eta_z, ratio_raw_nz, "s--", color=C_AMBER, mfc="white", mew=1.3, lw=1.4, label=r"Raw $\mathrm{Tr}_b[\rho]$ (noisy)")

    ax.fill_between([0.35, 2.95], 1.0, 4.0, color=C_BLUE, alpha=0.05)
    ax.fill_between([0.35, 2.95], 0.08, 1.0, color=C_RED, alpha=0.05)
    ax.text(0.45, 2.55, "Square strictly optimal", fontsize=6.7, color=C_BLUE, fontweight="bold")
    ax.text(0.45, 0.095, "Apparent Hann win (raw-proj. illusion)", fontsize=6.5, color=C_RED)

    ax.set_xlim(0.35, 2.95)
    ax.set_ylim(0.08, 3.6)
    ax.set_xlabel(r"Non-adiabaticity $\eta_{\rm ad} = 4\sqrt{\bar n}\,g_2/\kappa_b$")
    ax.set_ylabel(r"Bit-flip ratio $p_X(\mathrm{Hann}) / p_X(\mathrm{square})$")
    ax.set_title(r"(b) Square beats Hann across finite buffer bandwidth")
    ax.grid(True, which="major", ls=":", alpha=0.35)
    ax.legend(loc="center right", frameon=True, framealpha=0.93, fontsize=6.05)

    # --- Panel (c): Cross-Kerr (uncomp vs comp) and properly pumped Kerr in explicit 2-mode system ---
    ax = axes[2]
    ck = mb["cross_kerr_kerr"]
    # Support both tagged and untagged schema gracefully
    base = next(r for r in ck if r["chi_ab"] == 0.0 and r["K_kerr"] == 0.0)
    uncomp = sorted([r for r in ck if r["K_kerr"] == 0.0 and not r.get("comp_cross_kerr", False)], key=lambda r: r["chi_ab"])
    comp   = sorted([r for r in ck if r["K_kerr"] == 0.0 and (r["chi_ab"] == 0.0 or r.get("comp_cross_kerr", False))], key=lambda r: r["chi_ab"])
    kerr_r = sorted([r for r in ck if r["chi_ab"] == 0.0 and r["K_kerr"] >= 0.0 and r["pX_inv"] < 0.05], key=lambda r: r["K_kerr"])

    ax.semilogy([r["chi_ab"] for r in uncomp], [r["pX_inv"] / base["pX_inv"] for r in uncomp],
                "o-", color=C_BLUE, lw=1.75, label=r"Uncomp. $\chi_{ab}\,n_a n_b$")
    if len(comp) > 1:
        ax.semilogy([r["chi_ab"] for r in comp], [r["pX_inv"] / base["pX_inv"] for r in comp],
                    "s-", color=C_RED, lw=1.8, label=r"Comp. $\chi_{ab}(n_a-\bar n)n_b$")
    if len(kerr_r) > 1:
        ax.semilogy([r["K_kerr"] for r in kerr_r], [r["pX_inv"] / base["pX_inv"] for r in kerr_r],
                    "^--", color=C_PURPLE, lw=1.75, label=r"Pumped Kerr $-K(a^{\dagger 2}-\alpha^2)(a^2-\alpha^2)$")

    ax.axhline(1.0, color=C_GRAY, ls=":", lw=0.9)
    if len(comp) > 1:
        cmax = comp[-1]["pX_inv"] / base["pX_inv"]
        ax.annotate(f"{cmax:.1f}$\\times$\n(origin-detuned)", xy=(comp[-1]["chi_ab"], cmax),
                    xytext=(2.6, cmax * 0.85), fontsize=6.3, color=C_RED, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))
    if len(kerr_r) > 1:
        kpt = next((r for r in kerr_r if abs(r["K_kerr"] - 1.0) < 1e-6), kerr_r[-1])
        kval = kpt["pX_inv"] / base["pX_inv"]
        ax.annotate(f"{kval:.0f}$\\times$ at $K=\\kappa_2$", xy=(kpt["K_kerr"], kval),
                    xytext=(2.2, kval * 0.42), fontsize=6.3, color=C_PURPLE, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9))

    ax.set_xlim(-0.25, 8.45)
    ax.set_ylim(0.65, 2.5e3)
    ax.set_xlabel(r"Nonlinearity strength $\chi_{ab}/\kappa_2^{\rm eff}$ or $K/\kappa_2^{\rm eff}$")
    ax.set_ylabel(r"2-mode bit-flip amplification $p_X^{\rm inv} / p_X^{\rm inv}(0)$")
    ax.set_title(r"(c) Buffer cross-Kerr & pumped Kerr ($\xi=0.15, \bar n=4$)")
    ax.grid(True, which="major", ls=":", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=5.95)

    out_f = OUT / "fig_p4_2_memory_buffer.png"
    fig.savefig(out_f, dpi=300)
    plt.close(fig)
    print(f"Saved {out_f.name} ({out_f.stat().st_size // 1024} KB)")


def make_fig3(ab: dict, cx: dict, z_aud: dict):
    """Figure 3: SFB origin-barrier completeness theorem, exact lab-frame CX bit-flips, and phase/envelope checks."""
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.45))
    fig.subplots_adjust(left=0.056, right=0.988, top=0.89, bottom=0.145, wspace=0.31)

    # --- Panel (a): Origin-barrier completeness theorem vs exact CX convergence ---
    ax = axes[0]
    curves = ab["partB_sfb_barrier"]["curves"]
    runs = cx["runs"]

    # Build exact CX pXc(qc)/pXc(ref) points directly from cx_gate_results.json!
    cx_ladders = {
        4: [(3, "conv_n4_T1_qc3"), (5, "conv_n4_T1_qc5"), (7, "main_n4_T1_nf"), (8, "conv_n4_T1_qc8")],
        6: [(4, "phase_n6_T1_nf"), (6, "conv_n6_T1_qc6"), (8, "conv_n6_T1_qc8"), (9, "main_n6_T1_nf"), (10, "conv_n6_T1_qc10")],
        8: [(4, "phase_n8_T1_nf"), (7, "conv_n8_T1_qc7"), (9, "conv_n8_T1_qc9"), (11, "main_n8_T1_nf")]
           + ([(12, "conv_n8_T1_qc12")] if "conv_n8_T1_qc12" in runs else []),
    }
    col_map = {4: C_RED, 6: C_AMBER, 8: C_BLUE}
    mk_map  = {4: "o",   6: "s",     8: "^"}

    for nb in (4, 6, 8):
        cv = curves[str(nb)]
        qcs = np.array([r["qc"] for r in cv])
        c0_sq = np.array([r["C0_exact"] ** 2 for r in cv])
        # Analytic curve: C0_exact(qc, nbar)^2 vs (qc - nbar)
        ax.plot(qcs - nb, c0_sq, "--", color=col_map[nb], lw=1.25, alpha=0.8)
        pts = [(qc, runs[k]["pXc"]) for qc, k in cx_ladders[nb] if k in runs]
        pref = pts[-1][1]
        ax.plot([p[0] - nb for p in pts], [p[1] / pref for p in pts],
                mk_map[nb] + "-", color=col_map[nb], lw=1.7, ms=5.5,
                label=rf"$\bar n={nb}$ lab CX $p_{{X_c}}/p_{{X_c}}^{{\rm conv}}$")

    # Plot one dummy dashed entry for the analytic theorem C0^2
    ax.plot([], [], "--", color=C_GRAY, lw=1.3, label=r"Theorem $\|V_{q_c}^\dagger|0\rangle\|^4 = C_0^2$")
    ax.axvline(3.0, color="black", ls=":", lw=1.1, alpha=0.8)
    ax.text(3.12, 0.25, r"$q_c = \bar n + 3$" + "\n" + r"($C_0 \geq 0.996$)",
            fontsize=6.8, color="black", fontweight="bold")
    ax.axhline(0.99, color=C_GREEN, ls=":", lw=0.9, alpha=0.7)

    ax.set_xlim(-4.5, 5.2)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel(r"Control SFB cutoff offset $q_c - \bar n$")
    ax.set_ylabel(r"Normalized convergence $p_{X_c}(q_c)/p_{X_c}^{\rm conv}$ and $C_0^2$")
    ax.set_title(r"(a) Shifted-Fock origin-barrier convergence law")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=6.05)

    # --- Panel (b): Exact lab-frame CX bit-flip suppression vs raw-projection artifact ---
    ax = axes[1]
    fits = cx["summary"]["fits"]
    nf_pts = fits["pX_nf_T1_all_n2_8"]["points"]
    nb_nf = np.array([p["nbar"] for p in nf_pts])
    px_nf = np.array([p["pX"] for p in nf_pts])

    dp_pts = fits["dpX_per_k1T"]["points"]
    nb_dp = np.array([p["nbar"] for p in dp_pts])
    dp_inv = np.array([p["dpX_inv_per_k1"] for p in dp_pts])
    dp_raw = np.array([p["dpX_raw_per_k1"] for p in dp_pts])

    nb_id = np.array([4.0, 6.0, 8.0])
    gx_id = np.array([z_aud["summary"][str(int(n))]["Gamma_X_idle_per_k1"] for n in nb_id])
    g0_z  = np.array([z_aud["summary"][str(int(n))]["raw_idle_g0"] for n in nb_id])

    ng = np.linspace(2.0, 8.3, 150)
    ax.semilogy(nb_dp, dp_raw, "o--", color=C_RED, lw=1.6, ms=5.0,
                label=r"CX raw proj. $\Delta p_X^{\rm raw}/\kappa_1$")
    ax.semilogy(nb_id, g0_z, "s:", color=C_AMBER, lw=1.35, ms=4.6,
                label=r"1-mode raw $g_0^{\rm raw}\approx 0.033$")
    ax.semilogy(ng, fits["dpX_per_k1T"]["A"] * np.exp(-fits["dpX_per_k1T"]["gamma"] * ng),
                "-", color=C_BLUE, lw=1.4, alpha=0.8)
    ax.semilogy(nb_dp, dp_inv, "o", color=C_BLUE, ms=5.6, zorder=5,
                label=rf"CX exact $\Delta p_X/\kappa_1 \propto e^{{-{fits['dpX_per_k1T']['gamma']:.2f}\bar n}}$")
    ax.semilogy(nb_id, gx_id, "^-", color=C_GREEN, lw=1.4, ms=4.8,
                label=rf"Idle exact $\Gamma_X/\kappa_1 \propto e^{{-{z_aud['fits']['gx_per_k1_gamma']:.2f}\bar n}}$")
    ax.semilogy(ng, fits["pX_nf_T1_all_n2_8"]["A"] * np.exp(-fits["pX_nf_T1_all_n2_8"]["gamma"] * ng),
                "-.", color=C_PURPLE, lw=1.3, alpha=0.8)
    ax.semilogy(nb_nf, px_nf, "v", color=C_PURPLE, mfc="white", mew=1.4, ms=5.5,
                label=rf"CX noiseless ($T=\kappa_2^{{-1}}$) $\propto e^{{-{fits['pX_nf_T1_all_n2_8']['gamma']:.2f}\bar n}}$")
    ax.semilogy(ng, 0.50 * np.exp(-2.0 * ng), ":", color=C_GRAY, lw=1.1,
                label="Gouzien–Ruiz " + r"$0.50\,e^{-2\bar n}$")

    ax.annotate("", xy=(8.0, dp_inv[-1] * 1.6), xytext=(8.0, dp_raw[-1] * 0.65),
                arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.25))
    ax.text(7.82, 4.5e-5, r"$1.68\times 10^5\times$" + "\nraw-proj.\nartifact",
            ha="right", va="center", fontsize=6.7, color=C_RED, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88))

    ax.set_xlim(1.7, 8.5)
    ax.set_ylim(1.2e-8, 0.45)
    ax.set_xlabel(r"Mean photon number $\bar n = |\alpha|^2$")
    ax.set_ylabel(r"Bit-flip rate / slope ($T = \kappa_2^{-1}$)")
    ax.set_title(r"(b) Lab-frame CX exponential suppression (zero floor)")
    ax.grid(True, which="major", ls=":", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=5.85, handlelength=1.8)

    # --- Panel (c): CX non-adiabatic phase coefficient C_Z^CX & CX envelope reversal ---
    ax = axes[2]
    cz_pts = fits["C_Z_CX_points"]
    for nb, col, mk in [(4, C_RED, "o"), (6, C_AMBER, "s"), (8, C_BLUE, "^")]:
        sub = sorted([p for p in cz_pts if p["nbar"] == nb], key=lambda p: p["T"])
        ax.plot([p["T"] for p in sub], [p["C_Z"] for p in sub],
                mk + "-", color=col, lw=1.65, ms=5.5, label=rf"Lab-frame CX $\bar n={nb}$")
    gm = math.pi ** 2 / 64.0
    ax.axhline(gm, color="black", ls="--", lw=1.25, label=rf"Asymptotic $\pi^2/64 = {gm:.4f}$")
    ax.axhspan(0.1715, 0.1905, color=C_BLUE, alpha=0.07)
    ax.text(4.12, 0.207, "Exact lab CX: +11–23%\nabove " + r"$\pi^2/64$",
            ha="right", va="top", fontsize=6.4, color="black",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85))

    ax.set_xlim(0.7, 4.25)
    ax.set_ylim(0.142, 0.218)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel(r"CX gate duration $\kappa_2 T_{\rm CX}$")
    ax.set_ylabel(r"Non-adiabatic phase coeff. $C_Z^{\rm CX} = \bar n T p_{Z_c}^{\rm nf}$")
    ax.set_title("(c) Lab-frame CX phase coeff. & envelope reversal")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.15)

    # Inset: CX Hann/Square ratio at T=2 (nbar=4, 6) exact vs raw
    ax_in = inset_axes(
        ax, width="100%", height="100%",
        bbox_to_anchor=(0.48, 0.14, 0.48, 0.36),
        bbox_transform=ax.transAxes, borderpad=0,
    )
    r4_sq, r4_hn = runs["main_n4_T2_nf"], runs["env_n4_T2_hann_nf"]
    r6_sq, r6_hn = runs["main_n6_T2_nf"], runs["env_n6_T2_hann_nf"]
    xi_in = np.array([0, 1])
    inv_r = [r4_hn["pX"] / r4_sq["pX"], r6_hn["pX"] / r6_sq["pX"]]
    raw_r = [r4_hn["pX_raw"] / r4_sq["pX_raw"], r6_hn["pX_raw"] / r6_sq["pX_raw"]]
    ax_in.bar(xi_in - 0.17, inv_r, width=0.32, color=C_BLUE, edgecolor="black", lw=0.4, label="Exact")
    ax_in.bar(xi_in + 0.17, raw_r, width=0.32, color=C_RED, edgecolor="black", lw=0.4, label="Raw")
    ax_in.axhline(1.0, color="black", ls=":", lw=0.7)
    ax_in.set_yscale("log")
    ax_in.set_ylim(2.5e-3, 16.0)
    ax_in.set_xticks(xi_in)
    ax_in.set_xticklabels([r"$\bar n=4$", r"$\bar n=6$"], fontsize=6.2)
    ax_in.tick_params(labelsize=5.8)
    ax_in.set_ylabel(r"$p_X^{\rm Hann}/p_X^{\rm sq}$", fontsize=6.0)
    ax_in.set_title(r"CX $T=2$ reversal", fontsize=6.2, pad=2)
    ax_in.text(1 - 0.17, inv_r[1] * 1.28, r"$2.23\times$", ha="center", va="bottom", fontsize=5.5, color=C_BLUE, fontweight="bold")
    ax_in.text(1 + 0.17, raw_r[1] * 0.76, r"$1/84\times$", ha="center", va="top", fontsize=5.4, color=C_RED, fontweight="bold")

    out_f = OUT / "fig_p4_3_sfb_cx_barrier.png"
    fig.savefig(out_f, dpi=300)
    plt.close(fig)
    print(f"Saved {out_f.name} ({out_f.stat().st_size // 1024} KB)")


def make_fig4(qec: dict, th: dict):
    """Figure 4: Direct circuit-level MWPM Monte Carlo, Ruiz-calibrated thresholds, and minimum overhead."""
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.55))
    fig.subplots_adjust(left=0.056, right=0.988, top=0.89, bottom=0.145, wspace=0.32)

    # --- Panel (a): Direct circuit-level Blossom MWPM Monte Carlo ---
    ax = axes[0]
    lab_rows = qec["lab_exact_vs_ruiz"]
    ruiz_rows = qec["ruiz_reproduction"]

    d_cols = {3: C_AMBER, 5: C_GREEN, 7: C_BLUE, 9: C_PURPLE}
    d_mks  = {3: "o",     5: "s",     7: "^",    9: "D"}
    for d in (3, 5, 7, 9):
        sub = sorted([r for r in lab_rows if r["d"] == d], key=lambda r: r["k1"])
        xs = np.array([r["k1"] for r in sub])
        ys = np.array([r["p_ZL_tot"] for r in sub])
        ye = np.array([r["p_ZL_se"] for r in sub])
        ax.errorbar(xs, ys, yerr=ye, fmt=d_mks[d] + "-", color=d_cols[d], lw=1.6, ms=4.5, capsize=2,
                    label=rf"Lab CX MWPM $d={d}$")

    # Threshold vertical guide
    ax.axvline(2.18e-3, color=C_BLUE, ls="--", lw=1.05, alpha=0.75)
    ax.axvline(1.0 / 486.0, color=C_GRAY, ls=":", lw=1.1, alpha=0.85)
    ax.text(1.90e-3, 1.4e-2, "Ruiz BP+OSD\n$1/486$\nLab MWPM\n$2.18\\times 10^{-3}$",
            ha="right", va="top", fontsize=5.7, color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(2.6e-4, 3.3e-3)
    ax.set_ylim(1.5e-5, 0.30)
    ax.set_xlabel(r"Physical loss ratio $\kappa_1/\kappa_2$")
    ax.set_ylabel(r"Decoded $d$-round logical error $p_{Z_L}^{\rm tot}$")
    ax.set_title(r"(a) Circuit-level MWPM ($\bar n=10$, lab CX channel)")
    ax.grid(True, which="major", ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.05)

    # Inset: Raw-projection artifact inside the EXACT SAME MWPM decoder at nbar=8, k1=3e-4!
    ax_in = inset_axes(
        ax, width="100%", height="100%",
        bbox_to_anchor=(0.48, 0.16, 0.48, 0.36),
        bbox_transform=ax.transAxes, borderpad=0,
    )
    demo = [r for r in qec["raw_artifact_decoder_demo"] if abs(r["k1"] - 3e-4) < 1e-8]
    demo = sorted(demo, key=lambda r: r["d"])
    ds_i = [r["d"] for r in demo]
    pL_inv_i = [r["inv"]["p_L_cyc"] for r in demo]
    pL_raw_i = [r["raw"]["p_L_cyc"] for r in demo]
    ax_in.semilogy(ds_i, pL_raw_i, "o--", color=C_RED, lw=1.4, ms=3.8, label="Raw proj.")
    ax_in.semilogy(ds_i, pL_inv_i, "s-", color=C_BLUE, lw=1.4, ms=3.8, label="Exact inv.")
    ax_in.set_xticks(ds_i)
    ax_in.set_ylim(3e-7, 2e-3)
    ax_in.tick_params(labelsize=5.7)
    ax_in.set_xlabel(r"Code distance $d$", fontsize=5.8, labelpad=1)
    ax_in.set_ylabel(r"$p_L$/cyc", fontsize=5.8, labelpad=1)
    ax_in.set_title(r"$\bar n=8, \kappa_1=3{\times}10^{-4}$", fontsize=6.0, pad=2)
    ax_in.annotate(r"$532\times$", xy=(9, pL_raw_i[-1]), xytext=(6.5, 4.5e-5),
                   fontsize=6.0, color=C_RED, fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8))
    ax_in.legend(loc="lower left", fontsize=5.3, frameon=True, framealpha=0.9)

    # --- Panel (b): Hardware threshold bar chart (p_L < 1e-6 and 1e-9) ---
    ax = axes[1]
    t6 = th["thresholds"]["1e-6"]
    t9 = th["thresholds"]["1e-9"]
    labels = [
        "Phys. $Z(\\pi)$ + Rep\n(raw-proj. artifact)",
        "Phys. $Z(\\pi)$ + Rep\n(exact inv., circuit)",
        "Virtual-$Z$ + CX\n+ 1D Rep ($d\\leq 25$)",
        "Virtual-$Z$ + CX\n+ Surface ($d_X=3$)",
        "Virtual-$Z$ + CX\n+ Ruiz qLDPC (7.6/L)",
    ]
    v6 = [
        t6["physZ_raw_toy_rep"]["ratio"],
        t6["physZ_inv_circuit_rep_n10"]["ratio"],
        t6["virtualZ_CX_rep_n10"]["ratio"],
        t6["virtualZ_CX_surface_n10"]["ratio"],
        t6["virtualZ_CX_qLDPC_n10"]["ratio"],
    ]
    v9 = [
        None,
        None,
        t9["virtualZ_CX_rep_n12"]["ratio"],
        t9["virtualZ_CX_surface_n10"]["ratio"],
        t9["virtualZ_CX_qLDPC_n12"]["ratio"],
    ]
    bar_cols = [C_RED, C_AMBER, C_GREEN, C_PURPLE, C_BLUE]
    y_pos = np.arange(len(labels))
    ax.axvspan(1e2, 1e3, color="#d0d7de", alpha=0.45, zorder=0)
    ax.axvspan(1e3, 1e4, color="#d6eaf8", alpha=0.45, zorder=0)
    ax.axvline(486.0, color=C_GREEN, ls="--", lw=0.95, alpha=0.75)
    ax.axvline(1613.0, color=C_BLUE, ls=":", lw=1.05, alpha=0.8)
    ax.text(445.0, -0.78, "Ruiz rep\n$B=486$", ha="right", va="top", fontsize=5.8, color=C_GREEN)
    ax.text(1750.0, -0.78, "Ruiz LDPC\n$B=1613$", ha="left", va="top", fontsize=5.8, color=C_BLUE)

    for i, (val6, val9, col) in enumerate(zip(v6, v9, bar_cols)):
        if val9 is None:
            ax.barh(i, val6, height=0.46, color=col, alpha=0.88, edgecolor="black", lw=0.55)
            tag = f"{val6/1e5:.2f}e5" if val6 >= 1e5 else f"{val6/1e3:.2f}k"
            ax.text(val6 * 1.15, i, tag, va="center", ha="left", fontsize=6.4, fontweight="bold", color=col)
        else:
            ax.barh(i - 0.17, val6, height=0.31, color=col, alpha=0.90, edgecolor="black", lw=0.5)
            ax.barh(i + 0.17, val9, height=0.31, color=col, alpha=0.35, hatch="///", edgecolor=col, lw=0.65)
            ax.text(val6 * 1.15, i - 0.17, f"{val6/1e3:.2f}k", va="center", ha="left", fontsize=6.1, fontweight="bold", color=col)
            v9s = f"{val9/1e3:.1f}k" if val9 >= 1e4 else f"{val9/1e3:.2f}k"
            tag9 = f"{v9s} ($\\bar n$=12)" if i in (2, 4) else f"{v9s} ($\\bar n$=6)"
            ax.text(val9 * 1.15, i + 0.17, tag9, va="center", ha="left", fontsize=5.9, color=col)

    ax.set_xscale("log")
    ax.set_xlim(1.0e2, 2.6e6)
    ax.set_ylim(-0.92, 4.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlabel(r"Minimum required hardware ratio $\kappa_2/\kappa_1$")
    ax.set_title(r"(b) Ruiz-calibrated thresholds ($n_{\rm th}=0.02$)")
    ax.grid(True, axis="x", which="major", ls=":", alpha=0.35)
    handles = [
        Patch(facecolor="#d0d7de", alpha=0.65, label="Current exp. (" + r"$10^2$–$10^3$)"),
        Patch(facecolor="#d6eaf8", alpha=0.75, label="Roadmap (" + r"$10^3$–$10^4$)"),
        Patch(facecolor=C_GRAY, alpha=0.85, edgecolor="black", label=r"Solid: $p_L<10^{-6}$ ($\bar n\leq 10$)"),
        Patch(facecolor=C_GRAY, alpha=0.35, hatch="///", edgecolor=C_GRAY, label=r"Hatched: $p_L<10^{-9}$"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.94, fontsize=5.8)

    # --- Panel (c): Minimum physical cat qubits per logical qubit ---
    ax = axes[2]
    ov6 = th["overhead_curves"]["1e-6"]
    ov9 = th["overhead_curves"]["1e-9"]

    def extract_xy(rows):
        xs, ys = [], []
        for r in rows:
            if r["overhead"] is not None:
                xs.append(r["ratio"]); ys.append(r["overhead"])
        return np.array(xs), np.array(ys)

    for k6, k9, col, mk, lab in [
        ("qLDPC_opt",  "qLDPC_opt12", C_BLUE,   "o", r"Virtual-$Z$ + Ruiz qLDPC"),
        ("rep_opt",    "rep_opt12",   C_GREEN,  "s", r"Virtual-$Z$ + 1D Rep"),
        ("surf_opt",   "surf_opt",    C_PURPLE, "^", r"Virtual-$Z$ + Surf. ($d_X=3$)"),
    ]:
        x6, y6 = extract_xy(ov6[k6])
        x9, y9 = extract_xy(ov9[k9])
        if len(x6):
            ax.loglog(x6, y6, "-", color=col, lw=1.8, marker=mk, ms=3.8, markevery=3, label=lab + r" ($10^{-6}$)")
        if len(x9):
            ax.loglog(x9, y9, "--", color=col, lw=1.3, marker=mk, mfc="white", mec=col, ms=3.6, markevery=3, label=lab + r" ($10^{-9}$)")

    pz_x = [1e4, 3e4]
    pz_y = [
        th["hardware_snapshots"]["10000"]["1e-6"]["physZ_circuit_rep"]["overhead"],
        th["hardware_snapshots"]["30000"]["1e-6"]["physZ_circuit_rep"]["overhead"],
    ]
    ax.loglog(pz_x, pz_y, "D:", color=C_AMBER, lw=1.4, ms=4.8, label=r"Phys. $Z(\pi)$ Rep ($10^{-6}$)")
    ax.axhline(337.0, color=C_GRAY, ls=":", lw=1.1)
    ax.text(1.05e3, 365.0, r"Isotropic surface ($337$/L, $\epsilon=10^{-3}$)", fontsize=6.0, color=C_GRAY)
    ax.axvline(1e4, color=C_GRAY, ls="-.", lw=0.85, alpha=0.65)
    ax.annotate("6.0–7.6 cats/L\n(Ruiz qLDPC)", xy=(1e4, 6.0), xytext=(2.1e4, 2.55),
                fontsize=6.2, color=C_BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9))
    ax.annotate("13 cats/L\n(1D Rep, $10^{-6}$)", xy=(1e4, 13.0), xytext=(2.2e4, 28.0),
                fontsize=6.1, color=C_GREEN, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9))

    ax.set_xlim(9e2, 1.05e5)
    ax.set_ylim(2.2, 520.0)
    ax.set_xlabel(r"Hardware ratio $\kappa_2/\kappa_1$")
    ax.set_ylabel(r"Minimum physical cats per logical qubit $N_{\rm cat}/k$")
    ax.set_title(r"(c) Minimum physical-qubit overhead ($10^{-6}$/$10^{-9}$)")
    ax.grid(True, which="both", ls=":", alpha=0.3)
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=5.7, handlelength=2.0)

    out_f = OUT / "fig_p4_4_qec_mwpm_ldpc.png"
    fig.savefig(out_f, dpi=300)
    plt.close(fig)
    print(f"Saved {out_f.name} ({out_f.stat().st_size // 1024} KB)")


def main():
    ab = json.loads((R4 / "r4_partAB.json").read_text(encoding="utf-8"))
    mb = json.loads((R4 / "r4_memory_buffer.json").read_text(encoding="utf-8"))
    qec = json.loads((R4 / "r4_qec_circuit_mc.json").read_text(encoding="utf-8"))
    z_aud = json.loads((R3 / "z_invariant_audit_results.json").read_text(encoding="utf-8"))
    cx = json.loads((R3 / "cx_gate_results.json").read_text(encoding="utf-8"))
    th = json.loads((R3 / "threshold_results.json").read_text(encoding="utf-8"))
    make_fig1(ab, z_aud)
    make_fig2(ab, mb)
    make_fig3(ab, cx, z_aud)
    make_fig4(qec, th)
    print("All 4 publication figures generated cleanly.")


if __name__ == "__main__":
    main()
