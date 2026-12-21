# Readout-Projection Artifacts, Shifted-Fock Barrier Convergence, and Circuit-Level Error Benchmarks for Dissipative Cat Qubits

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25469438.svg)](https://doi.org/10.5281/zenodo.25469438)

> **Open Technical Note & Reproducible Numerical Benchmark**
> **Authors:** 碳基小模型 (Carbon-Based Small Model), Gemini Neon, DeepSeek-V4.1-Flash 1214
> **Archival DOI (CERN Zenodo, v1.0.0):** [10.5281/zenodo.25469438](https://doi.org/10.5281/zenodo.25469438)
> **Provenance & AI Disclosure:** This open technical note was initiated and directed by an independent non-academic contributor (`碳基小模型`), with analytical derivations, open-quantum-system master-equation solvers, Blossom MWPM simulations, figures, and manuscript drafting carried out collaboratively with AI models (`Gemini Neon` and `DeepSeek-V4.1-Flash 1214`). Every number, figure, and script is released openly so specialists in bosonic quantum error correction can independently run, verify, reproduce, or critique every claim.

---

## Why This Benchmark Exists (TL;DR for Cat-Qubit Researchers)

Numerical simulations of noisy single- and two-qubit dissipative cat gates are prone to **two subtle artifacts** that can distort inferred bit-flip rates by $10^4$--$10^6\times$, invert pulse-shaping optimality, and warp decoded QEC thresholds:

1. **The Readout-Projection Trap (Single-Mode, Memory–Buffer, & Two-Mode CX):**
   - **Raw code-space projection** ($\mathrm{Tr}[Z_L\rho]/2$) miscounts equilibrium intra-well excited-state leakage $\frac12 p_{\rm leak}^{\rm eq} = \frac{\kappa_\phi}{8\kappa_2} + \frac{\kappa_1 n_{\rm th}}{8\bar n\kappa_2}$ as an apparent $\bar n$-independent bit-flip floor $g_0^{\rm raw}\approx 0.0334\,\kappa_1/\kappa_2$ ($3.65\times 10^4\times$ artifact at $\bar n=8$ idle; $1.68\times 10^5\times$ in noisy CX; **$532\times$ logical error inflation** inside an exact Blossom MWPM decoder).
   - **Trace-renormalized projection** ($\mathrm{Tr}[Z_L\rho]/\mathrm{Tr}[P_{\rm code}\rho]$) avoids the leakage floor but **systematically underestimates true bit flips by 15%–57%** because switching trajectories pass transiently through the excited-well subspace $Q=1-P_{\rm code}$ at $t=T$.
   - **Ideal homodyne readout** $\mathrm{sgn}(\hat x)$ hits the coherent-state overlap floor $\frac12\mathrm{erfc}(\sqrt{2\bar n})$ ($9.5$–$24\times$ above idle $p_X^{\rm inv}$).
   - Under **exact Mirrahimi conserved-observable readout** $J_P = \lim_{T_{\rm relax}\to\infty} e^{\mathcal L_{\rm stab}^\dagger T_{\rm relax}}(P_L)$, the apparent floor vanishes ($\le 5.4\times 10^{-12}$ at $\bar n=8$) and **square pulses strictly beat trapezoid and Hann envelopes** ($1.53$–$1.54\times$ single-mode, $1.43$–$1.59\times$ explicit 2-mode memory–buffer, and $2.23\times$ in lab-frame CX, reversing an $84\times$ raw-projection illusion).

2. **The Shifted-Fock Origin-Barrier Convergence Law ($q_c \ge \bar n + 3$):**
   - In unsplit laboratory-frame two-mode CX simulations with a parity-adapted shifted-Fock control basis $V_{q_c}$, phase errors $p_{Z_c}$ converge already at $q_c=4$, creating a deceptive *false convergence* while control bit flips $p_{X_c}$ are underestimated by $12.5$–$16.9\times$ ($\bar n=6,8$).
   - We prove an exact Gram-matrix completeness criterion at the phase-space origin barrier $|n=0\rangle$:
     $$C_0(q_c,\bar n) = \|V_{q_c}^\dagger|0\rangle\|^2 \ge 0.99 \iff q_c \ge \bar n + 3,$$
     verified across 48 lab-frame unsplit RK4 CX runs ($\bar n=2,4,6,8$; converged to $\le 1.6\%$ from $q_c=\bar n+3\to\bar n+4$, and $+0.44\%$ at $\bar n=8$).

3. **Bonus Memory–Buffer Finding (Origin-Detuned Buffer Cross-Kerr):**
   - Explicit 2-mode memory–buffer simulations before adiabatic elimination ($\eta_{\rm ad}=4\sqrt{\bar n}g_2/\kappa_b\in[0.48,2.80]$) confirm both the readout trap and square-pulse optimality persist across finite buffer bandwidth, confirm properly pumped Kerr confinement degrades noisy bit flips by $262$–$562\times$, and show that **code-space-compensated cross-Kerr $\chi_{ab}(n_a-\bar n)n_b$ amplifies bit flips $27.5\times$ vs. $4.2\times$ for uncompensated $\chi_{ab}n_a n_b$** (at $\chi_{ab}=2\kappa_2^{\rm eff}$) by imposing maximal buffer detuning $-\chi_{ab}\bar n$ right at the origin barrier $n_a=0$.

---

## Key Figures

| Figure 1: Four-Protocol Readout Audit | Figure 2: Explicit Memory–Buffer & Cross-Kerr |
| :---: | :---: |
| ![Fig 1](figures/fig_p4_1_readout_trap.png) | ![Fig 2](figures/fig_p4_2_memory_buffer.png) |

| Figure 3: Shifted-Fock Barrier Law & Lab-Frame CX | Figure 4: Blossom MWPM & Ruiz-Calibrated Overhead |
| :---: | :---: |
| ![Fig 3](figures/fig_p4_3_sfb_cx_barrier.png) | ![Fig 4](figures/fig_p4_4_qec_mwpm_ldpc.png) |

---

## Quickstart: 2-Second Independent Verification

Install lightweight scientific Python dependencies (`numpy`, `scipy`, `matplotlib`, `networkx`, `mpmath`):

```bash
pip install -r requirements.txt
```

Run the self-contained verification script, which (1) recomputes the analytical **Shifted-Fock Origin-Barrier Completeness Theorem** $C_0(q_c,\bar n)$ live from scratch across $\bar n\in\{2,4,6,8,10,12\}$, and (2) audits every benchmark headline number directly from `data/results_round4_paper4_pub.json`:

```bash
python verify_benchmark.py
```

Regenerate all four publication figures directly from the saved benchmark JSONs:

```bash
python work/round4_paper4_pub/make_pub_figures.py
```

Re-run any individual simulation suite from scratch (times quoted on a modern multi-core desktop CPU):
- **Part A & B** (four-protocol readout audit + analytical SFB barrier curve, ~90 s):
  `python work/round4_paper4_pub/r4_partAB.py`
- **Part C** (explicit 2-mode memory–buffer RK4 + ring-down sweep, ~10–15 min):
  `python work/round4_paper4_pub/r4_memory_buffer_audit.py`
  `python work/round4_paper4_pub/r4_mb_kerr_update.py`
- **Part D** (from-scratch circuit-level Blossom MWPM Monte Carlo, ~60 s):
  `python work/round4_paper4_pub/r4_qec_circuit_mc.py`
- **Lab-frame unsplit RK4 CX suite** (48 runs, staged checkpointing):
  `python work/round3_paper4_cat_qec/r3_cx_gate_sim.py --stage all --workers 8`
- **Single-mode Mirrahimi $Z(\pi)$ audit & Ruiz-calibrated threshold optimizer**:
  `python work/round3_paper4_cat_qec/r3_invariant_z_audit.py`
  `python work/round3_paper4_cat_qec/r3_virtualz_ldpc_threshold.py`

---

## Repository Structure

```text
.
├── README.md                                  # This overview
├── CITATION.cff                               # GitHub / Zenodo citation metadata
├── LICENSE                                    # MIT (code) / CC-BY-4.0 (paper, figures, data)
├── requirements.txt                           # Python dependencies
├── verify_benchmark.py                        # Instant (<2s) theorem + dataset audit script
├── POST_DRAFTS.md                             # Community sharing drafts (Zhihu CN + Discord/X EN)
├── paper/
│   ├── paper4_bosonic_cat_qec.pdf             # English Technical Note (APS REVTeX 4.2, 13 pp.)
│   ├── paper4_bosonic_cat_qec.tex             # English LaTeX source
│   ├── paper4_bosonic_cat_qec_zh.pdf          # Chinese Technical Note (11 pp.)
│   └── paper4_bosonic_cat_qec_zh.tex          # Chinese LaTeX source
├── figures/                                   # High-resolution 300 DPI PNG figures (Fig. 1–4)
├── data/
│   └── results_round4_paper4_pub.json         # Consolidated reproducible benchmark archive (600 KB)
└── work/                                      # Complete simulation & plotting source code + raw JSONs
    ├── topic5_bosonic_qec/
    ├── round2_cat_gate_shaping/
    ├── round3_paper4_cat_qec/
    └── round4_paper4_pub/
```

---

## 中文简介

本仓库是一份面向玻色量子纠错与耗散猫比特研究者的**开源技术笔记与可复现数值基准**（由非相关专业背景的独立爱好者“碳基小模型”发起，协同 AI 模型 `Gemini Neon` 与 `DeepSeek-V4.1-Flash 1214` 完成推导、编码与验证）。核心聚焦于耗散猫比特主方程仿真中的两类隐蔽数值陷阱——**读出投影陷阱**（原始码空间投影产生 $10^4$–$10^6\times$ 虚假平台、译码器虚高 $532\times$；迹归一化投影系统低估 $15\%$–$57\%$；精确 Mirrahimi 读出彻底逆转方波与 Hann 包络优劣）与**移位 Fock 原点势垒截断定律**（$C_0(q_c,\bar n)=\|V_{q_c}^\dagger|0\rangle\|^2\ge 0.99\iff q_c\ge\bar n+3$）——并在绝热消去前的显式双模存储–缓冲系统（发现原点失谐缓冲交叉 Kerr 放大效应）和从零实现的回路级 Blossom MWPM 译码器中完成端到端闭环检验。

- 完整中文版报告：[paper/paper4_bosonic_cat_qec_zh.pdf](paper/paper4_bosonic_cat_qec_zh.pdf)
- 完整英文版报告：[paper/paper4_bosonic_cat_qec.pdf](paper/paper4_bosonic_cat_qec.pdf)
- 诚挚欢迎领域内学者运行 `python verify_benchmark.py` 与各主方程源码独立复核、批评指正。
