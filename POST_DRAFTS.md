# Community Sharing Drafts (Ready to Paste)

> **Tip:** Before posting, upload this folder to GitHub, connect it to [Zenodo](https://zenodo.org) to mint a permanent DOI, and replace `<GITHUB_URL>` and `<ZENODO_DOI>` below with your live links.

---

## 一、知乎专栏长文草稿（面向国内超导量子计算与量子纠错学者/研究生）

**建议标题**：给做耗散猫比特仿真的同行提个醒：两类相差 5 个数量级的数值陷阱与开源可复现基准（含代码）

**正文**：

先坦诚交代背景：本人（网名“碳基小模型”）并非量子物理科班学者，纯粹出于对玻色量子纠错的兴趣，与 AI 模型（Gemini Neon、DeepSeek-V4.1-Flash 1214）协作完成了一整套耗散猫比特（dissipative cat qubit）的主方程与回路级 MWPM 译码数值基准。因为非专业出身，我们不打算去走传统期刊投稿，而是把全部 **中英文技术笔记 PDF、主方程/MWPM 源码和 600 KB 汇总基准数据** 开源放在了 GitHub 与 Zenodo 上，纯粹希望能给一线做超导猫比特和量子纠错的老师、同学提供一点排查数值陷阱的参考思路，也诚挚欢迎专业同行运行脚本独立核验与指正。

> **开源仓库与中英文完整 PDF**：https://github.com/3104373532-boop/cat-qubit-readout-barrier-benchmark （CERN Zenodo 永久 DOI：https://doi.org/10.5281/zenodo.25469438 ）
> 克隆后只需一行 `python verify_benchmark.py`（2 秒内跑完），即可现场复算核心定理与全部关键基准数据。

我们在从单模主方程、双模存储–缓冲（Memory+Buffer）、实验室系双模保偏置 CNOT（CX）一直打通到回路级 Blossom MWPM 译码器的过程中，踩到了并定量拆解了**两类极容易中招的数值仿真陷阱**，以及一个**意外的双模缓冲器物理机制**：

### 陷阱一：读出投影陷阱——原始投影虚高 $10^5\times$，迹归一化却系统性低估 $15\%$–$57\%$

在算含噪猫比特门（例如 $Z(\pi)$ 或 CX）的 Pauli 转移矩阵时，很多人习惯直接拿门末态 $\rho(T)$ 往逻辑码空间 $\{|0_L\rangle, |1_L\rangle\}$ 上投影。我们系统对比了四种读出协议（详见图 1）：

1. **原始码空间投影** $\frac{1-\mathrm{Tr}[Z_L\rho(T)]}{2}$：它会把热激发与纯退相干维持的**平衡态胞内激发泄漏**
   $$\frac12 p_{\rm leak}^{\rm eq} = \frac{\kappa_\phi}{8\kappa_2} + \frac{\kappa_1 n_{\rm th}}{8\bar n\kappa_2}$$
   直接错算成与光子数 $\bar n$ 无关的比特翻转平台 $g_0^{\rm raw}\approx 0.0334\,\kappa_1/\kappa_2$。在 $\bar n=8$ 空闲演化下虚高 **$3.65\times 10^4\times$**，含噪 CX 门虚高 **$1.68\times 10^5\times$**；甚至直接送进完全相同的回路级 Blossom MWPM 译码器（$\bar n=8, d=9, \kappa_1=3\times 10^{-4}$），会把每周期逻辑错误率从 $8.38\times 10^{-7}$ 虚高 **$532\times$** 至 $4.46\times 10^{-4}$，还把“随码距指数下降”逆转成“随码距上升”！
2. **迹归一化投影** $\mathrm{Tr}[Z_L\rho]/\mathrm{Tr}[P_{\rm code}\rho]$：看似除掉了泄漏，实则藏着**系统性乐观低估偏差**——因为发生越垒翻转的轨迹在 $t=T$ 时刻有可观比例还停留在正交激发态 $Q=1-P_{\rm code}$ 里，按码空间存活率后选择会把它们筛掉。在 $T=4\kappa_2^{-1}$ 下系统低估真实比特翻转 $15\%$–$21\%$，快门 $T=1.5\kappa_2^{-1}$ 下低估高达 **$48.7\%$–$57.3\%$**！
3. **精确 Mirrahimi 守恒可观测量读出** $J_P=\lim_{T_{\rm relax}\to\infty}e^{\mathcal L_{\rm stab}^\dagger T_{\rm relax}}(P_L)$（或显式无噪弛豫回落）：不仅让上述虚假平台彻底归零（$\bar n=8$ 残余 $\le 5.4\times 10^{-12}$），还彻底**逆转了脉冲整形结论**——原始投影会制造出平滑 Hann 包络优于方波 $84\times$（CX 门）甚至上万倍的假象，而在精确读出下，**方波在 $p_X$ 和 $p_Z$ 上全面严胜 Hann**（单模 $1.53\times$、显式双模 Memory+Buffer $1.43$–$1.59\times$、实验室系 CX $2.23\times$）。

*[此处插入图 1：`figures/fig_p4_1_readout_trap.png`]*

### 陷阱二：双模 CX 控制模移位 Fock 基（SFB）的“原点势垒越垒收敛定律” $q_c\ge\bar n+3$

仿真双模 Guillaud–Mirrahimi 保偏置 CX 门时，全 Fock 空间按 $O(N^4)$ 爆炸，因此大家常对控制模采用截断维数为 $q_c$ 的移位 Fock 基。但我们在 100% 实验室系无分裂 RK4 仿真中发现了一个极其隐蔽的**虚假收敛**：
- 控制模相位错误 $p_{Z_c}$ 在 $q_c=4$ 时就已经收敛到 $<0.1\%$；
- 但此时控制模比特翻转 $p_{X_c}$ 在 $\bar n=6$ 被低估 **$12.5\times$**，在 $\bar n=8$ 被低估 **$16.9\times$**！

原因很直观：比特翻转必须翻越相空间原点势垒 $|n=0\rangle$。我们用 Gram 矩阵解析证明了宇称自适应移位 Fock 基张成原点真空态 $|0\rangle$ 的精确完备度判据：
$$C_0(q_c,\bar n) = \|V_{q_c}^\dagger|0\rangle\|^2 \ge 0.99 \iff q_c \ge \bar n + 3$$
而且归一化比特翻转收敛比紧贴 $C_0^2$。跨越 $\bar n=4,6,8$ 全部 48 组实验室系仿真验证，自 $q_c=\bar n+3\to\bar n+4$ 收敛误差 $\le 1.6\%$（$\bar n=8$ 从 $q_c=11\to 12$ 仅变 $+0.44\%$）。

*[此处插入图 3：`figures/fig_p4_3_sfb_cx_barrier.png`]*

### 顺带发现的显式双模存储–缓冲机制：“原点失谐缓冲交叉 Kerr”

我们还去掉绝热消去近似，直接跑了 42 组双模 Memory+Buffer 主方程（$\eta_{\rm ad}=4\sqrt{\bar n}g_2/\kappa_b\in[0.48,2.80]$），除了证实读出陷阱与方波最优性在有限缓冲带宽下依然成立、精确泵浦 Kerr 束缚会令含噪比特翻转恶化 $262$–$562\times$ 外，还发现了一个颇有意思的物理现象：
- 对存储–缓冲寄生交叉 Kerr，如果按常见做法把码空间的均值频移 $\chi_{ab}\bar n$ 补偿掉，写成 $\chi_{ab}(n_a-\bar n)n_b$，它在 $\chi_{ab}=2\kappa_2^{\rm eff}$ 处竟把比特翻转放大了 **$27.5\times$**，而未补偿的 $\chi_{ab}n_a n_b$ 只放大了 **$4.2\times$**！
- 原因是当存储腔波包爬向原点势垒（$n_a\to 0$）准备发生比特翻转时，补偿后的交叉 Kerr 恰恰在势垒顶峰制造了最大的缓冲器失谐 $\Delta_b(0)=-\chi_{ab}\bar n$，把最需要稳态保护之处的有效双光子冷却率给压低了。

*[此处插入图 2：`figures/fig_p4_2_memory_buffer.png`]*

### 写在最后

整份报告还包含了从零手写的回路级 Blossom MWPM 译码验证（以 $4\%$ 精度独立复现 Ruiz *et al.* 2025 表 I 阈值）以及严格校准后的 1D 重复码 / 非对称表面码 / Ruiz 2D-local qLDPC 最小硬件开销对比（图 4）。再次说明：本人非专业研究者，工作与 AI 协作完成，难免有考虑不周之处；但所有代码和原始 JSON 数据全部透明开源，非常欢迎做超导量子计算与玻色纠错的老师和同学下载试跑、挑刺指正！

---

## 二、English Community Post Draft (Unitary Foundation Discord / Dynamiqs Discussions / X)

### Version A: Technical Forum / Discord / GitHub Discussions

**Title:** Open Numerical Benchmark Note: Readout-Projection Artifacts (Raw vs. Trace-Renormalized vs. Mirrahimi) & Shifted-Fock Origin-Barrier Convergence ($q_c \ge \bar n+3$) for Dissipative Cat Qubits

Hi everyone — full transparency up front: I'm an independent non-academic enthusiast (`碳基小模型`), and I collaborated with AI models (`Gemini Neon` and `DeepSeek-V4.1-Flash 1214`) to build an open, self-contained Python benchmark suite for noisy dissipative cat-qubit simulations. Sharing this openly as a technical note + reproducible repo in case the diagnostic checklist or reference data is helpful to anyone simulating cat gates (e.g., in QuTiP / Dynamiqs / custom solvers), and would love any feedback or sanity checks from practitioners!

- **Repo & Bilingual Technical Note (PDF + Code + 600 KB JSON):** https://github.com/3104373532-boop/cat-qubit-readout-barrier-benchmark | **Zenodo DOI:** https://doi.org/10.5281/zenodo.25469438
- **2-second check:** `python verify_benchmark.py` recomputes the analytical barrier theorem live and audits the saved benchmarks.

**Three quantitative takeaways we noticed during the audit:**
1. **Readout-projection hierarchy:**
   - *Raw code-space projection* miscounts equilibrium intra-well leakage ($\frac12 p_{\rm leak}^{\rm eq}\simeq \frac{\kappa_\phi}{8\kappa_2}+\frac{\kappa_1 n_{\rm th}}{8\bar n\kappa_2}$) as an $\bar n$-independent bit-flip floor ($3.65\times 10^4\times$ artifact at $\bar n=8$ idle; $1.68\times 10^5\times$ in noisy CX; **$532\times$ logical error inflation** when fed into a circuit-level Blossom MWPM decoder).
   - *Trace-renormalized projection* avoids the floor but **systematically underestimates** true Mirrahimi bit flips by **15%–57%** (conditioning away excited-well switching trajectories at $t=T$).
   - Under exact Mirrahimi readout $J_P$, **square pulses strictly outperform Hann envelopes** across single-mode ($1.53\times$), explicit 2-mode memory–buffer ($1.43$–$1.59\times$), and lab-frame CX ($2.23\times$, reversing an $84\times$ raw-projection illusion).
2. **Shifted-Fock origin-barrier convergence law for lab-frame CX:**
   - While $p_{Z_c}$ converges at $q_c=4$, control bit flips $p_{X_c}$ require spanning the origin barrier $|0\rangle$: $C_0(q_c,\bar n)=\|V_{q_c}^\dagger|0\rangle\|^2 \ge 0.99 \iff q_c \ge \bar n + 3$ (verified across 48 unsplit lab-frame RK4 runs up to $\bar n=8, q_c=12$, $\le 1.6\%$ change from $q_c=\bar n+3\to\bar n+4$).
3. **Origin-detuned buffer cross-Kerr (explicit 2-mode memory–buffer):**
   - Code-space-compensated $\chi_{ab}(n_a-\bar n)n_b$ amplifies noisy bit flips **$27.5\times$** vs. **$4.2\times$** for uncompensated $\chi_{ab}n_a n_b$ at $\chi_{ab}=2\kappa_2^{\rm eff}$, because compensating at $n_a=\bar n$ puts maximum buffer detuning $-\chi_{ab}\bar n$ right at the origin barrier $n_a=0$.

Critiques, bug reports, and cross-checks against GPU solvers like Dynamiqs are very welcome!

### Version B: Short X (Twitter) / Bluesky Post

Open numerical benchmark note for dissipative #CatQubits & #QuantumErrorCorrection (independent non-academic enthusiast + AI collaboration, 100% open code & data):

Two sneaky simulation traps we quantified across 1-mode, explicit 2-mode memory–buffer, lab-frame CX & Blossom MWPM:
1) Readout trap: raw projection inflates n̄=8 errors by 10^4–10^5× (532× inside MWPM!), while trace-renormalization *underestimates* true bit flips by 15–57%. Exact Mirrahimi readout reverses envelope optimality (square beats Hann by 2.23× in CX).
2) Shifted-Fock CX cutoff law: p_Zc converges at q_c=4, but true bit flips require spanning |0⟩ -> q_c ≥ n̄ + 3 (verified to n̄=8, q_c=12).

Full PDFs (EN/ZH), code & 2s verification script: https://github.com/3104373532-boop/cat-qubit-readout-barrier-benchmark | DOI: https://doi.org/10.5281/zenodo.25469438 #BosonicCodes
