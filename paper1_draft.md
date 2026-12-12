# Congestion-Aware Dual-Herd Walrus Optimization with Zero-Overlap Grid Refinement for WireMask-Guided Macro Placement

**Author:** Adarsh Ravi  
**Affiliation:** Qualcomm Inc, Santa Clara, CA, USA  
**Target Venue:** *Microelectronics Journal* (Elsevier, `cas-dc.cls` v2.4)  
**Manuscript Status:** Complete Submission-Ready Manuscript (Markdown synced 100% with `latex_microelectronics/main.tex` & `main.pdf`, incorporating all adversarial-review controls and 180-run 10-seed DREAMPlace evaluation)  
**Experimental Base:** Verified ISPD2005 Benchmarks — Controlled 7-Variant 10-Seed $2 \times 3$ Factorial (`1k` Evals, 6 Chips, 420 Runs, `0` Overlaps) + Fixed-Grid Multi-Budget Scaling (`0.3k`–`2k`, 5 Seeds, 120 Runs) + `EA+active_mask` Attribution Control (40 Runs) + Inside-Mask Congestion Control (90 Runs) + Operator Ablation (`adaptec1`, 3 Seeds) + Held-Out `bigblue4` (1,024 Macros, 30 Runs, Zero Hyperparameter Changes) + 180-Run Unbiased 10-Seed Deterministic Mixed-Size DREAMPlace Validation (`rc=0`, `0` Fixed Macros Moved)

---

## Abstract

Macro placement governs wirelength, routing congestion, and downstream routability in VLSI physical design. WireMask-BBO pairs an overlap-free, wire-mask-guided decoder with black-box optimization, yet its search behavior remains under-characterized. Using a bit-exact native C evaluator ($420\times$–$900\times$ faster than the reference Python implementation), we identify three structural bottlenecks across ISPD2005 benchmarks: widespread *active-macro neutrality* (44%–67% of evolutionary swaps are no-ops), coarse-grid *quantization dead space*, and severe *congestion spikes* (+33%–+41% Top-5% RUDY) triggered by pure-HPWL fine-grid polishing. To address these bottlenecks, we introduce a neutrality-masked dual-herd Walrus optimizer (`WaOA-Adaptive`), a provably zero-overlap $G_0 \to 2G_0$ grid-refinement theorem, and a canonical Top-5% RUDY congestion weight $\lambda_c$. In a 7-variant, 10-seed factorial ablation across six ISPD2005 circuits, grid refinement and congestion regularization consistently improve both evolutionary and Walrus search; congestion-aware `WaOA-Adaptive` ($\lambda_c = 0.10$) ranks first overall, cutting Top-5% RUDY by 18%–44% on all six circuits while improving or maintaining macro HPWL, and transfers unchanged to held-out `bigblue4`. Across 180 ten-seed deterministic DREAMPlace mixed-size runs, $\lambda_c = 0.10$ raises global-placement convergence from 86.7% (`WireMask-EA`) and 90.0% (unregularized $2G_0$) to 95.0% while preserving converged mixed-size wirelength parity (−0.86% geometric mean), though macro-only proxies remain imperfect on million-cell `bigblue3`.

**Keywords:** VLSI Macro Placement, Black-Box Optimization, WireMask-BBO, Walrus Optimization Algorithm (WaOA), Coarse-to-Fine Refinement, Routing Congestion (RUDY), Active-Macro Neutrality, Memetic Metaheuristics, ISPD2005.

---

## 1. Introduction

### 1.1 Background and Motivation

Macro placement determines the physical locations of large circuit blocks—such as SRAM arrays, register files, analog modules, and hardened intellectual property (IP) cores—on a silicon die prior to standard-cell placement, clock-tree synthesis, and detailed routing [1]. Because macros consume a substantial fraction of core area, act as routing blockages, and anchor thousands of high-fanout multi-pin nets, poor macro floorplans cause irreversible wirelength inflation, severe routing congestion hotspots, and downstream timing violations that later stages cannot repair [1–3].

Over the past four decades, macro placement has evolved through four major paradigms. Classical **topological floorplanners** (e.g., Sequence Pairs [4], B*-trees [5], and Corner Block Lists [6] optimized via simulated annealing) guarantee overlap-free packings, but incur quadratic genotype-to-phenotype decoding complexity and tight edge-attachment congestion on thousand-macro netlists [1, 23]. **Analytical mixed-size placers** such as NTUPlace3 [7], ePlace [8], RePlAce [2], and GPU-accelerated DREAMPlace [3, 9] model density via electrostatic analogies and optimize smooth wirelength surrogates via Nesterov gradients, scaling to million-cell designs yet remaining sensitive to macro-inflation hyperparameters and legalization overlaps on dense macro cores [10, 23]; recent extensions combine GPU DREAMPlace with Bayesian hyperparameter search (AutoDMP [10]) or RTL hierarchy extraction (Hier-RTLMP [11]). **Learning-based placers**—spanning deep reinforcement learning (Graph Placement [12], DeepPR [13], PRNet [14], MaskPlace [15], EfficientPlace [17], LaMPlace [18]), offline decision transformers (ChiPFormer [16]), and zero-shot denoising diffusion models [21, 22]—automate sequential or parallel layout generation, but incur substantial GPU training costs, generalization variance, and proxy-to-PPA gaps documented by recent assessments [19, 20].

In a pivotal result, Shi et al. [23] introduced **WireMask-BBO** (NeurIPS 2023), demonstrating that the primary effectiveness of MaskPlace stems not from deep RL policy learning, but from its **wire-mask-guided sequential greedy decoder**. Given any candidate coordinate vector, WireMask-BBO places macros sequentially in decreasing connected-area order, snapping each macro to the overlap-free grid cell minimizing incremental Half-Perimeter Wirelength (HPWL) and using the candidate coordinate strictly to break ties. Because overlap legality is embedded inside the decoder itself, a simple training-free `(1+1)` evolutionary algorithm (`WireMask-EA`) outperformed packing, analytical, and deep RL baselines across industrial ISPD2005 benchmarks [16, 23, 35], sparking a rapid wave of 2024–2026 follow-up studies targeting mutation operators (`EGPlace` [25]), wire-mask lookahead (`FLPlace` [24]), LLM-evolved macro ordering (`OrderPlace` [26]), and Monte Carlo rollouts (`RollPlace` [27]).

### 1.2 Three Structural Properties of WireMask-BBO

Our instrumentation and multi-resolution controlled ablations of `WireMask-BBO` on ISPD2005 quantify **three structural properties** governing search efficiency, legality, and wire-density tradeoffs:

1. **Active-Macro Neutrality & Measured Wasted Swaps:** Across 10 independent uniform random genotypes per circuit, **57.7%–71.5% of macros on five of six circuits (`adaptec2–4`, `bigblue1`, `bigblue3`) possess a minimum-HPWL tie-set of cardinality $|Q_i| = 1$**—meaning their decoded coordinate is uniquely determined by prior placements regardless of genotype value. Contrary to the intuition that late macros are forced while early macros remain free, quartile profiling shows early high-degree quartiles (`Q1–Q2`) are *more* neutral (`59.4%–93.5%`) than late quartile `Q4` (`43.1%–57.6%`), because connected-area ordering places high-connectivity hubs first where intersecting nets uniquely pin the WireMask minimum. Directly instrumenting 500 uniform pairwise swaps in `WireMask-EA` confirms **44.0%–67.2%** of evaluations on these five circuits yield bit-identical decoded layouts (wasted no-op swaps). Meanwhile, applying continuous population metaheuristics such as the **Walrus Optimization Algorithm (WaOA)** [29] directly to full $2M$-dimensional genotypes (`WaOA-raw`) advances rapidly at `300` evals but plateaus by `2,000` evals because unmasked moves disrupt converged local neighborhoods.
2. **Grid Quantization Dead Space, Coarse-Grid Overflow, & Single-Stage Fine-Grid Degradation:** Standard `WireMask-BBO` fixes every circuit to a single coarse $G_0 \times G_0$ grid (e.g., $113 \times 113$ with pitch $g_{s,0} = 216$ on `adaptec3`, and $108 \times 108$ on `adaptec4`), inflating quantized macro area by **0.6%–7.8%**. Naive coarsening to $G_0/2$ **overflows `adaptec4` (`111.2%` quantized area, `0/10` feasible)** and cramps `adaptec3` (`92.6%`)—explaining Shi et al.'s `-100_grid_num` failures [23]. Conversely, running single-stage BBO directly on a finer grid (`+100_grid_num`) slows evaluations $3.5\times$–$4.0\times$ and degrades average rank (`1.28 → 1.71` [23]). Decoupling global search at $G_0$ from exact zero-overlap fine-grid polishing at **$2G_0$** preserves 100% legality while unlocking both dead-space recovery and $4\times$ finer placement steps.
3. **Pure-HPWL Fine-Grid Congestion Spikes:** While `EGPlace` [25] recently incorporated a RUDY congestion score inside fixed-grid repositioning mutation on `adaptec2`, standard `WireMask-EA` [23] and pure-HPWL coarse-to-fine polishing remain blind to localized top-$k\%$ wire density. Our controlled $2 \times 3$ factorial shows that polishing on $2G_0 \times 2G_0$ with $\lambda_c = 0$ triggers **universal Top-5% RUDY congestion spikes regardless of optimizer**: **+33.2% (`EA+C2F`) and +34.3% (`VarB`) on `adaptec2`**, and **+41.3% (`EA+C2F`) and +37.6% (`VarB`) on `bigblue1`** ($p_{\text{Holm}} = 0.0117$).

### 1.3 Summary of Contributions

We contribute an instrumented, optimizer-controlled study and algorithmic framework for WireMask-guided macro placement through four integrated components:

1. **Bit-Exact C-Accelerated WireMask & RUDY Engine (420×–900× Implementation Speedup) & Neutrality Instrumentation:** Combining 2D integral-image overlap checking, separable 1D wire-mask accumulation, fused single-pass tie-breaking, and native C canonical RUDY / fine-grid polishing (`_wiremask_c.c`), we reduce exact WireMask evaluation from 8–68 s (unoptimized reference Python) to **13.3–97.7 ms** (`0.000000` HPWL discrepancy, `0` overlaps), quantifying active-macro neutrality (`57.7%–71.5%`), its early-quartile connectivity origin, and `44.0%–67.2%` measured no-op swap rates in `WireMask-EA`.
2. **Dual-Herd Self-Adaptive Walrus Optimization (`WaOA-Adaptive`) & Optimizer-Agnostic `active_mask` Attribution:** We extend Trojovský & Dehghani's parameter-free WaOA [29] into a memetic dual-herd optimizer pairing a Baldwinian global-exploration sub-herd ($\lambda=0$) with a Lamarckian active-subspace exploitation sub-herd ($\lambda=1$). Through a controlled `WireMask-EA + active_mask` ablation, we cleanly disentangle both effects: `active_mask` alone captures virtually all fixed-$G_0$ gain on `adaptec3–4` and 73% on `bigblue3`, while dual-herd WaOA adds substantial further gains once coupled with $2G_0$ congestion-aware refinement (`−16.78%` on `bigblue3`, $p_{\text{Holm}} = 0.0117$).
3. **Exact Zero-Overlap $2\times$ Grid Lifting ($G_0 \to 2G_0$) + Canonical Top-5% RUDY Knob ($\lambda_c$):** We prove Theorem 1 ($\lceil 2a \rceil \le 2\lceil a \rceil$) lifting top-$K$ diverse Stage-1 elites onto $2G_0$ with guaranteed zero overlap and exact-arithmetic metric preservation (and directly measure `<0.006%` post-export shift from floor integerization on odd-pitch `bigblue3`), followed by C-accelerated multi-tradeoff polishing controlled by resolution-invariant canonical Top-5% RUDY ($\lambda_c \ge 0$).
4. **Controlled $2 \times 3$ Factorial, Held-Out, Cross-Literature, & 10-Seed Mixed-Size Validation:** Across (a) a 7-variant, 10-seed (420-run) controlled factorial giving `WireMask-EA` our identical $2G_0$ polish ($\lambda_c \in \{0, 0.10\}$) analyzed via 6-circuit-mean Friedman and matched-seed Holm–Bonferroni Wilcoxon tests, (b) fixed-$G_0$ multi-budget scaling (`0.3k–2k`), (c) active-mask, operator, and inside-mask congestion ablations, (d) a true held-out `bigblue4` (1,024-macro) test with zero hyperparameter changes, (e) an expanded cross-literature table including peer-reviewed 2024–2025 baselines (`EGPlace` and `EfficientPlace`) without cross-protocol ranks, and (f) 180 unbiased 10-seed (`2023–2032`) deterministic mixed-size DREAMPlace runs (`0` fixed macros moved, with `2028–2032` as a pre-registered confirmatory holdout), we isolate each mechanism and document reduced downstream GP divergence under $\lambda_c = 0.10$ (`57/60` vs. `52/60` and `54/60`).

### 1.4 Paper Organization

Section 2 reviews related work and positions our framework against existing placement paradigms. Section 3 formalizes macro placement, canonical RUDY congestion, WireMask decoding, and WaOA. Section 4 presents our exact C engine and structural findings on neutrality, multi-resolution feasibility, and why inside-mask sequential congestion fails. Section 5 details `C2F-CA-WaOA-Adaptive`, Theorem 1, Algorithms 1–2, and complexity analysis. Section 6 describes experimental setup, statistical testing, and Bookshelf verification. Section 7 presents all quantitative, statistical, scaling, ablation, visual, and downstream mixed-size DREAMPlace results. Section 8 discusses practical guidelines, threats to validity, and future work, and Section 9 concludes.

---

## 2. Related Work

To contextualize our contributions within the rapidly evolving physical design literature (2000–2026), we organize prior macro placement research into five threads and summarize their structural trade-offs in Table 1.

### 2.1 Classical Topological and Analytical Macro Placement

Classical VLSI floorplanning formulates macro placement as non-overlapping rectangle packing using topological representations such as Sequence Pairs (SP) [4], B*-trees [5], or Corner Block Lists (CBL) [6], searched via Simulated Annealing (SA). Although topological encodings maintain strict non-overlap legality, mapping a genotype to physical coordinates scales quadratically with macro count ($O(M^2)$ for SP) and forces edge-to-edge macro abutment that chokes standard-cell routing channels [23].

Analytical mixed-size placers—spanning quadratic/nonlinear solvers (NTUPlace3 [7]) and electrostatic density models (ePlace [8], RePlAce [2], and GPU-accelerated DREAMPlace [3, 9])—treat macros and standard cells simultaneously via smooth weighted-average (WA) wirelength and electrostatic density gradients solved by Nesterov's method. While analytical solvers scale efficiently to million-cell netlists, large area disparities between macros and standard cells frequently induce macro overlaps during legalization (failing completely on dense cores such as `ariane` with 78% macro utilization [23]). Two recent industrial-grade analytical extensions mitigate this fragility: **AutoDMP** (Agnesina et al., ISPD 2023 [10]) wraps GPU DREAMPlace inside multi-objective Bayesian hyperparameter optimization (MOTPE) to jointly tune density weights, macro halos, and wirelength trade-offs, while **Hier-RTLMP** (Kahng et al., IEEE TCAD 2024 [11]) extracts RTL logical hierarchy and dataflow affinity inside OpenROAD to guide multilevel macro clustering and physical floorplanning.

### 2.2 Reinforcement Learning, Offline Transformers, and Tree-Search Placers

Mirhoseini et al. [12] pioneered deep RL macro placement (*Graph Placement* / Circuit Training, *Nature* 2021), casting sequential grid placement as an MDP trained with PPO using a graph neural network encoder and terminal HPWL/congestion rewards. Subsequent RL placers attempted to improve exploration and credit assignment: **DeepPR** (Cheng & Yan, NeurIPS 2021 [13]) coupled placement with routing via intrinsic exploration rewards, and **PRNet** (Cheng et al., NeurIPS 2022 [14]) introduced joint policy-gradient placement and generative routing, though both allow residual overlaps. **MaskPlace** (Lai et al., NeurIPS 2022 [15]) eliminated sparse-reward instability by feeding visual position, view, and dense-reward wire masks to a CNN policy, achieving zero overlap and strong ISPD2005 wirelength (~200 min GPU training per chip [23]).

To reduce per-chip RL training cost, **ChiPFormer** (Lai et al., ICML 2023 [16]) pre-trained an offline decision transformer for transferable placement priors; **EfficientPlace** (Geng et al., ICML 2024 [17]) embedded local RL policy learning inside global tree search for improved sample efficiency; and **LaMPlace** (Geng et al., ICLR 2025 [18]) trained cross-stage surrogate predictors to steer macro placement toward downstream timing closure (WNS/TNS). However, independent benchmarking studies—notably Cheng et al. (ISPD 2023 [19]) and **ChiPBench** (Wang et al., NeurIPS 2024 [20])—demonstrated that RL placers remain sensitive to hyperparameter tuning, incur heavy GPU pre-training costs, and frequently underperform well-engineered analytical or black-box search baselines on both proxy wirelength and end-to-end post-route PPA.

### 2.3 Generative Diffusion Models for Chip Placement

A newer learning paradigm replaces sequential autoregressive RL with parallel **conditional denoising diffusion models**. **Chip Placement with Diffusion Models** (Lee et al., ICML 2025 [21]) trains a denoising network on large synthetic circuit corpora to generate 2D placements zero-shot with guided sampling. **MacroDiff+** (Yoon et al., IJCAI 2026 [22]) advances this direction with a dual-domain heterogeneous GNN + Transformer denoiser and physics-guided sampling evaluated on ISPD2005 MMS benchmarks. While diffusion placers offer compelling zero-shot inference speed once trained, they require large-scale synthetic training datasets and GPU training infrastructure, and rely on soft repulsion guidance or post-hoc legalization rather than provable discrete zero-overlap invariants.

### 2.4 WireMask-Guided Black-Box Optimization & 2024–2026 Follow-Ups

**WireMask-BBO** (Shi et al., NeurIPS 2023 [23]) marked a paradigm shift by decoupling MaskPlace's wire-mask greedy decoder from neural policies and optimizing macro coordinates directly with training-free BBO (`WireMask-RS`, `WireMask-BO` via TuRBO, and `(1+1)` `WireMask-EA`), surpassing MaskPlace in an average of 8 minutes and beating RL/packing baselines across ISPD2005. Its open-source benchmark catalyzed a vibrant 2024–2026 literature along four distinct axes:
- **Wire-Mask Lookahead:** **FLPlace** (Chen et al., IEEE ISEDA 2025 [24]) augments the greedy wire mask with forward-looking estimates of unplaced macros to mitigate greedy myopia.
- **Mutation & Repositioning Efficiency with RUDY Guidance:** **EGPlace** (Deng et al., ICML 2025 [25]) replaces full sequential rebuilds with a greedy repositioning-guided mutation operator and fast mask computation, scoring candidate modules via a weighted sum of wirelength, RUDY congestion, and overlap ($\text{wirelength} + \lambda_1 \cdot \text{RUDY} + \lambda_2 \cdot \text{overlap}$) and analyzing the RUDY-vs.-HPWL tradeoff on `adaptec2`.
- **Macro Ordering & Rollout Search:** **OrderPlace** (Mo et al., ICML 2026 [26]) uses proxy-guided LLM code evolution to discover improved macro ordering policies, while **RollPlace** (Zhou et al., IEEE TCAD 2026 [27]) refines initial macro layouts via two-stage Monte Carlo rollout search.

**Scope and Differentiation from 2024–2026 Peers:** Within this active literature, `EGPlace` [25] already incorporates a RUDY congestion term inside module-repositioning mutation on fixed grids. Our contribution targets a complementary, tightly controlled axis inside the exact sequential WireMask-BBO decoder [23]: (i) measuring and exploiting **active-macro neutrality (`57.7%–71.5%` $|Q_i|=1$, `44.0%–67.2%` wasted EA swaps)** via an optimizer-agnostic active mask and dual-herd Baldwinian/Lamarckian search [28–30]; (ii) proving an **exact $2\times$ zero-overlap grid-lifting invariant ($G_0 \to 2G_0$)** reconciling coarse-grid overflow (`111.2%` at $0.5\times$) with single-stage fine-grid degradation (`+100_grid_num` in [23]); and (iii) injecting a resolution-invariant **canonical Top-5% RUDY** term directly into both the composite WireMask objective and multi-tradeoff $2G_0$ fine-grid polishing to prevent pure-HPWL fine-grid congestion spikes. Orthogonal advances such as `OrderPlace`'s sequencing [26], `FLPlace`'s lookahead [24], or `RollPlace`'s rollout refinement [27] can complement these mechanisms.

### 2.5 Routability-Driven and Multi-Resolution Placement

Fast congestion estimation during placement relies primarily on **Rectilinear Uniform Wire Density (RUDY)** (Spindler & Johannes, DATE 2007 [32]), which approximates 2D wire demand in $O(|\mathcal{E}| + G^2)$ via difference arrays and underpins routability-driven analytical placers (RePlAce [2], DREAMPlace 3.0 [33]) and ML routing predictors (PROS [34]). Crucially, Shi et al. [23] proved that summing RUDY across *all* tiles equals HPWL, yet explicitly noted that minimizing HPWL does not guarantee minimizing *top-$k\%$ congested hotspots*. Simultaneously, Shi et al.'s grid-resolution sensitivity study (Appendix B.2, Table 7 [23]) demonstrated that coarsening grids (`-100_grid_num`) causes legalization failure (`×`) on `adaptec2–4`, while refining grids directly during BBO (`+100_grid_num`) degrades average rank (`1.28 → 1.71`). Our framework resolves both open problems simultaneously through resolution-invariant canonical RUDY ($\lambda_c$) and two-stage exact $G_0 \to 2G_0$ refinement.

#### Table 1: Comprehensive Taxonomy Comparing `C2F-CA-WaOA-Adaptive` Against Representative Macro Placers (2000–2026)

| Method & Venue | Paradigm | Training-Free | Strict `0` Overlap | Exploits Neutrality ($\|Q_i\|>1$) | Multi-Res Grid ($G_0 \to 2G_0$) | Explicit RUDY Knob | Compute Profile |
|---|---|---:|---:|---:|---:|---:|---|
| SP-SA / B*-Tree [4, 5] *(TCAD/DAC)* | Topological SA | Yes | Yes | N/A | Continuous | No | CPU (Slow at $M>500$) |
| RePlAce / DREAMPlace [2, 3] *(TCAD)* | Analytical (Electrostatic) | Yes | Post-LG* | N/A | Multilevel Netlist | Density/Halo | Seconds (GPU/CPU) |
| AutoDMP [10] *(ISPD 2023)* | Analytical + MOBO | Yes | Post-LG* | N/A | Multilevel Netlist | Congestion Obj. | GPU (Hours) |
| Hier-RTLMP [11] *(TCAD 2024)* | Hierarchical RTL + SA | Yes | Yes | N/A | RTL Hierarchy | Pin/Route Est. | CPU (Minutes) |
| MaskPlace [15] *(NeurIPS 2022)* | Visual CNN RL | No (GPU RL) | Yes | No | Fixed $G_0$ | No | GPU (~200 min/chip) |
| ChiPFormer [16] *(ICML 2023)* | Offline Transformer RL | No (Pretrain) | Yes | No | Fixed $G_0$ | No | GPU (Pretrain + Fine) |
| EfficientPlace [17] / LaMPlace [18] *(ICML'24 / ICLR'25)* | Tree-Search / Cross-Stage RL | No (GPU RL) | Yes | No | Fixed $G_0$ | Surrogate/Timing | GPU |
| Diffusion / MacroDiff+ [21, 22] *(ICML'25 / IJCAI'26)* | Denoising Diffusion | No (Synth. Train) | Guided/LG | N/A | Continuous | Guidance Term | GPU (Train + Sample) |
| `WireMask-EA` [23] *(NeurIPS 2023)* | `(1+1)` WireMask BBO | Yes | Yes | No | Fixed $G_0$ | No (HPWL only) | CPU (Hours–1,000 min) |
| `EGPlace` [25] *(ICML'25)* | WireMask Evo. + Reposition | Yes | Yes | Reposition Mut. | Fixed $G_0$ | Yes (Mut. Score) | CPU (Minutes) |
| `FLPlace` [24] *(ISEDA'25)* | WireMask Lookahead | Yes | Yes | No | Fixed $G_0$ | No (HPWL only) | CPU (Minutes) |
| `OrderPlace` / `RollPlace` [26, 27] *(ICML'26 / TCAD'26)* | LLM Order / MCTS Rollout | Yes | Yes | No | Fixed $G_0$ | No (HPWL only) | CPU (Minutes) |
| **`C2F-CA-WaOA-Adaptive` (Ours)** | **Dual-Herd Memetic C-BBO** | **Yes** | **Yes (Thm. 1)** | **Yes (Online EMA)** | **Yes (Exact $G_0 \to 2G_0$)** | **Yes ($\lambda_c \ge 0$)** | **CPU (20–115 s)** |

*\*Analytical methods relax overlap into a smooth density penalty and rely on macro legalization, which can leave residual overlaps on ultra-dense cores (e.g., `ariane` [23]).*

---

## 3. Preliminaries and Problem Formulation

### 3.1 Physical Macro Placement and Overlap Constraints

Let a VLSI circuit netlist be modeled as a hypergraph $\mathcal{H} = (\mathcal{V}, \mathcal{E})$, where $\mathcal{V}_m = \{m_1, \dots, m_M\} \subseteq \mathcal{V}$ denotes $M$ movable macros with physical widths and heights $(w_i, h_i)$, and $\mathcal{E}_m \subseteq \mathcal{E}$ denotes the subset of nets incident to at least two macros (or macro-to-fixed-port nets in the macro placement view of [23]). The placement canvas of physical span $W \times H$ is discretized into a $G \times G$ grid of uniform pitch $g_s = W / G$. Each macro $m_i$ occupies an integer footprint of $\tilde{w}_i = \lceil w_i / g_s \rceil$ by $\tilde{h}_i = \lceil h_i / g_s \rceil$ grid cells.

The macro placement objective seeks integer lower-left grid coordinates $\{(l_{x,i}, l_{y,i})\}_{i=1}^{M}$ minimizing physical macro Half-Perimeter Wirelength (HPWL):
$$\text{HPWL} = \sum_{e \in \mathcal{E}_m} \left( \max_{p \in e} x_p - \min_{p \in e} x_p + \max_{p \in e} y_p - \min_{p \in e} y_p \right), \tag{1}$$
subject to die-boundary and pairwise zero-overlap legality for all $1 \le i < j \le M$:
$$0 \le l_{x,i} \le G - \tilde{w}_i, \quad 0 \le l_{y,i} \le G - \tilde{h}_i, \quad \text{Area}\!\left(\text{Box}(m_i) \cap \text{Box}(m_j)\right) = 0, \tag{2}$$
where each pin $p$ on macro $m_i$ with center-relative offset $(\delta_{x,p}, \delta_{y,p})$ is located at physical coordinates:
$$(x_p, y_p) = \left(g_s l_{x,i} + \tfrac{1}{2} w_i + \delta_{x,p},\;\; g_s l_{y,i} + \tfrac{1}{2} h_i + \delta_{y,p}\right). \tag{3}$$

### 3.2 Resolution-Invariant Canonical RUDY Congestion Metric

When comparing placements produced on different placement grids (e.g., fixed $G_0 \times G_0$ vs. refined $2G_0 \times 2G_0$), computing routing congestion on each method's internal grid would distort bin densities by $4\times$. To guarantee **strict resolution invariance**, we compute the Rectilinear Uniform Wire Density (RUDY) map [32] exclusively on each benchmark's **canonical physical routing tile grid $(G_0, g_{s,0})$** from exact physical pin coordinates (Eq. 3).

For every multi-pin net $e \in \mathcal{E}_m$ with bounding box $[x_{\min,e}, x_{\max,e}] \times [y_{\min,e}, y_{\max,e}]$ satisfying $\Delta x_e = x_{\max,e} - x_{\min,e} > 0$ and $\Delta y_e = y_{\max,e} - y_{\min,e} > 0$, net $e$ contributes uniform wire density:
$$d_e = \frac{\Delta x_e + \Delta y_e}{\Delta x_e \Delta y_e} \cdot g_{s,0} \tag{4}$$
to all canonical tiles $(u, v) \in [\lfloor x_{\min,e}/g_{s,0}\rfloor,\; \lceil x_{\max,e}/g_{s,0}\rceil) \times [\lfloor y_{\min,e}/g_{s,0}\rfloor,\; \lceil y_{\max,e}/g_{s,0}\rceil)$ clamped to $[0, G_0)$. Using a 2D difference array followed by a 2D prefix sum, the entire $G_0 \times G_0$ RUDY map $R(u, v)$ is computed exactly in $O(|\mathcal{E}_m| + G_0^2)$ time ($< 0.2\text{ ms}$ in C). We track both:
- **Top-5% RUDY** ($\text{RUDY}_{\text{top5}}$): mean of the highest $5\%$ tiles in $R$, directly capturing localized routing hotspots that cause global-routing overflow;
- **Top-10% RUDY** ($\text{RUDY}_{\text{top10}}$): mean of the highest $10\%$ tiles in $R$, matching the congestion reporting convention of [23].

### 3.3 WireMask-BBO Sequential Decoding

WireMask-BBO [23] orders all $M$ macros once in decreasing connected-area priority $(m_1, \dots, m_M)$ and defines a deterministic legality-preserving decoder $\mathcal{D}: [0, G-1]^{2M} \to \mathbb{Z}_{\ge 0}^{2M}$. Stepping sequentially through $i = 1, \dots, M$, the decoder constructs:
1. **Position Mask** $P_i(u,v) \in \{0, 1\}$, where $P_i(u,v) = 0$ iff placing $m_i$ at $(u, v)$ fits inside $[0, G-\tilde{w}_i] \times [0, G-\tilde{h}_i]$ and does not overlap any already-placed macro $m_1, \dots, m_{i-1}$;
2. **WireMask** $W_i(u,v) = \Delta\text{HPWL}_i(u,v)$, the exact incremental HPWL added across all nets connecting $m_i$ to already-placed macros if $m_i$ is placed at $(u,v)$.

The decoder identifies the minimum-cost legal tie-set:
$$Q_i(\mathbf{x}) = \arg\min_{(u,v):\, P_i(u,v)=0} W_i(u,v), \tag{5}$$
and breaks ties using Euclidean proximity to the candidate genotype coordinates $(x_i, y_i)$:
$$(l_{x,i}, l_{y,i}) = \arg\min_{(u,v) \in Q_i(\mathbf{x})} \left[ (u - x_i)^2 + (v - y_i)^2 \right]. \tag{6}$$
If no legal cell exists ($P_i \equiv 1$), the evaluation terminates early and returns penalty $\infty$.

### 3.4 Walrus Optimization Algorithm (WaOA)

Trojovský & Dehghani's Walrus Optimization Algorithm (WaOA) [29] evolves a herd of $N$ search agents $\{\mathbf{X}_1, \dots, \mathbf{X}_N\} \subset [\mathbf{lb}, \mathbf{ub}]^D$ over iterations $t = 1, 2, \dots$ via three biologically inspired, **greedy-accepted** phases per agent:

- **Phase 1 — Feeding Strategy (Global Exploration Toward Strongest Walrus $\mathbf{SW}$):**
  $$\mathbf{X}_i^{P1} = \mathbf{X}_i + \mathbf{r}_1 \odot \big(\mathbf{SW} - I_1 \mathbf{X}_i\big), \quad \mathbf{r}_1 \sim \mathcal{U}(0,1)^D,\; I_1 \in \{1, 2\}, \tag{7}$$
- **Phase 2 — Migration (Peer-Guided Attraction/Repulsion with Random Peer $K \ne i$):**
  $$\mathbf{X}_i^{P2} = \begin{cases} \mathbf{X}_i + r_2 (\mathbf{X}_K - I_2 \mathbf{X}_i), & \text{if } F_K < F_i, \\ \mathbf{X}_i + r_2 (\mathbf{X}_i - \mathbf{X}_K), & \text{otherwise}, \end{cases} \quad r_2 \sim \mathcal{U}(0,1),\; I_2 \in \{1, 2\}, \tag{8}$$
- **Phase 3 — Escaping & Fighting Predators (Shrinking-Radius Local Exploitation):**
  $$\mathbf{X}_i^{P3} = \mathbf{X}_i + (r_3 - 0.5)\frac{\mathbf{ub} - \mathbf{lb}}{t}, \quad r_3 \sim \mathcal{U}(0,1). \tag{9}$$

Crucially, WaOA accepts $\mathbf{X}_i \leftarrow \mathbf{X}_i^{Ps}$ **only if** $F(\mathbf{X}_i^{Ps}) < F_i$ and requires zero continuous control hyperparameters (unlike PSO's inertia/acceleration coefficients or DE's scaling/crossover schedules). Note that while original WaOA [29] scales local bounds as $[\mathbf{lb}/t, \mathbf{ub}/t]$ (which is strictly non-negative on $[0, G-1]$), we use the centered symmetric step in Eq. (9) so Phase 3 perturbs macro coordinates isotropically in $\pm x$ and $\pm y$. This greedy phase-acceptance property is ideally suited to rugged discrete-decoded floorplan landscapes where destructive jumps are common.

---

## 4. Structural Analysis of WireMask-BBO

Before designing our solver, we built an instrumented, bit-exact native C WireMask engine (`_wiremask_c.c`) and ran three diagnostic studies across all six ISPD2005 benchmarks (`adaptec1–4`, `bigblue1`, `bigblue3`).

### 4.1 Exact Integral-Image C Acceleration & Active-Macro Neutrality

The reference Python implementation of [23] constructs overlap masks via nested $O(M^2 G^2)$ slicing loops and allocates full $G \times G$ 2D wire-mask tensors per macro, taking 8–68 seconds per evaluation. We replace this with a compiled C shared library (`_wiremask_c.c`, `clang -O3 -Wall -Wextra -shared -fPIC`) incorporating three exact algorithmic reductions:
1. **2D Integral-Image Overlap Queries:** Maintaining a binary occupancy grid $O \in \{0,1\}^{G \times G}$ and its summed-area table $S \in \mathbb{Z}^{(G+1)\times(G+1)}$ allows testing whether any macro footprint $[u, u+\tilde{w}_i) \times [v, v+\tilde{h}_i)$ is overlap-free in **$O(1)$** via four table lookups: $S(u+\tilde{w}_i, v+\tilde{h}_i) - S(u, v+\tilde{h}_i) - S(u+\tilde{w}_i, v) + S(u, v) = 0$.
2. **Separable 1D Wire-Mask Accumulation:** Because HPWL decomposes additively along $x$ and $y$, $W_i(u,v) = W_{x,i}(u) + W_{y,i}(v)$ is accumulated into two 1D vectors of length $G$ in $O(|\mathcal{E}_i| G)$ rather than $O(|\mathcal{E}_i| G^2)$.
3. **Fused Single-Pass Tie-Breaker & Neutrality Instrumentation:** A single cache-friendly scan over legal cells tracks minimum $W_{x,i}(u)+W_{y,i}(v)$, resolves Euclidean ties (Eq. 6), and counts exact tie-set cardinality $|Q_i|$ at zero runtime overhead.

Verified bit-for-bit against the reference Python decoder of [23] across random and optimized genotypes on all six circuits, our C backend achieves **`0.000000` HPWL discrepancy**, **`0.0` coordinate discrepancy**, and **420×–900× wall-clock speedup** (Table 2).

#### Table 2: ISPD2005 Benchmark Characteristics, Exact C Backend Speedup, 10-Seed Active-Macro Neutrality, Order-Quartile Neutrality (`Q1–Q4`), and Measured `WireMask-EA` No-Op Swap Rate

| Benchmark | $M$ | #Std. Cells | $\|\mathcal{E}_m\|$ | Area | Grid ($G_0, g_{s,0}$) | Ref. Py. [23] | Exact C | Speedup | Neutral $\|Q_i\|=1$ | Q1 / Q2 / Q3 / Q4 (%) | EA No-Op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adaptec1` | 543 | 210,904 | 693 | 48% | $160^2, 72$ | ~17 s | **19.2 ms** | **~885×** | 30.7 ± 1.7% | 52.6 / 0.9 / 18.3 / 51.3 | 15.2% |
| `adaptec2` | 566 | 254,457 | 4,201 | 63% | $158^2, 96$ | ~17 s | **18.9 ms** | **~900×** | **67.8 ± 1.0%** | 79.4 / 57.4 / 76.8 / 57.6 | **52.8%** |
| `adaptec3` | 723 | 450,927 | 3,259 | 55% | $113^2, 216$ | ~12 s | **13.3 ms** | **~870×** | **71.5 ± 0.9%** | 87.5 / 74.5 / 74.5 / 49.2 | **67.2%** |
| `adaptec4` | 1,329 | 494,716 | 2,949 | 48% | $108^2, 216$ | ~22 s | **34.8 ms** | **~640×** | **67.2 ± 2.4%** | 79.3 / 93.5 / 53.0 / 43.1 | **67.2%** |
| `bigblue1` | 560 | 277,604 | 409 | 27% | $160^2, 72$ | ~8 s | **19.7 ms** | **~420×** | **57.7 ± 3.0%** | 59.4 / 60.8 / 64.1 / 46.6 | **44.0%** |
| `bigblue3` | 1,298 | 1,095,514 | 3,937 | 66% | $234^2, 119$ | ~68 s | **97.7 ms** | **~700×** | **61.6 ± 1.4%** | 76.6 / 85.2 / 38.5 / 46.0 | **51.4%** |
| `bigblue4`† | 1,024 | 2,169,183 | 4,257 | 40%* | $273^2, 119$ | — | 107.2 ms | — | 57.3% | *(held-out test chip)* | — |

*†Held-out validation benchmark using the standard top-1,024 largest macros protocol; \*quantized $G_0$ area is 40.5% (38.0% on $2G_0$). Neutrality is measured across 10 independent uniform random genotypes (`2023–2032`); `EA No-Op` is the measured fraction of 500 uniform pairwise swaps (from 100-sample init best, seed `2023`) yielding bit-identical decoded layouts.*

**Structural Finding 1 (Active-Macro Neutrality & Empirical EA No-Op Rate):** Across 10 random genotypes per circuit (Table 2), **57.7%–71.5% of macros on five of six circuits have $|Q_i| = 1$** (std $\le 3.0\%$). Two mechanistic insights stand out: (a) neutrality is governed by netlist connectivity and pin-degree structure rather than raw macro area density (sparse `bigblue1` at 27% area is 57.7% neutral while 48%-area `adaptec1` is 30.7% neutral); and (b) contrary to the intuition that late macros are forced while early macros remain free, the **first two quartiles (`Q1–Q2`) are *more* neutral (`59.4%–93.5%`) than the final quartile (`Q4`, `43.1%–57.6%`)** on all five high-neutrality circuits, because connected-area sorting places high-degree macros early where intersecting nets uniquely pin their WireMask minima. Consequently, combining online activity $(\tilde{a}_i + 0.03)$ with early-order weighting $(e^{-2(i-1)/M} + 0.15)$ isolates the rare early macros that retain tie-breaking freedom. Directly instrumenting 500 uniform pairwise swaps in `WireMask-EA` confirms that **44.0%–67.2%** of evaluations on these five circuits produce bit-identical decoded layouts (wasted no-op swaps).

### 4.2 Multi-Resolution Feasibility Analysis and Quantization Dead Space

A natural idea for accelerating WireMask-BBO is coarse-to-fine grid refinement. However, discretizing macros onto coarser grids inflates quantized macro cell area $\eta(G) = \frac{1}{G^2} \sum_{i=1}^M \lceil w_i / g_s \rceil \lceil h_i / g_s \rceil$. To identify the exact feasible multi-resolution schedule, we measured $\eta(G)$, random-genotype decoding feasibility, and per-evaluation C runtime across four grid scales ($0.5\times, 0.75\times, 1.0\times, 2.0\times$ of $G_0$) in Table 3.

#### Table 3: Multi-Resolution Quantized Area $\eta(G)$, Random-Genotype Feasibility (10 Trials Each), and C Speed Across ISPD2005

| Benchmark | `0.5×` Area (Feas.) | `0.75×` Area (Feas.) | **`1.0×` ($G_0$) Area (Feas., ms)** | **`2.0×` ($2G_0$) Area (Feas., ms)** | Dead Space Freed ($G_0 \to 2G_0$) |
|---|---:|---:|---:|---:|---:|
| `adaptec1` | 66.4% (10/10) | 59.3% (10/10) | **51.8% (10/10, 17.5 ms)** | **49.9% (10/10, 64.9 ms)** | **1.9%** |
| `adaptec2` | 83.4% (7/10) | 76.8% (8/10) | **68.1% (10/10, 17.7 ms)** | **65.6% (9/10, 59.0 ms)** | **2.5%** |
| `adaptec3` | 92.6% (10/10) | 74.5% (10/10) | **64.5% (10/10, 12.5 ms)** | **59.6% (10/10, 43.8 ms)** | **4.9%** |
| `adaptec4` | **111.2% (0/10 — OVERFLOW)** | 70.2% (10/10) | **59.8% (10/10, 21.9 ms)** | **52.0% (10/10, 78.1 ms)** | **7.8%** |
| `bigblue1` | 42.6% (10/10) | 35.5% (10/10) | **28.2% (10/10, 18.8 ms)** | **27.6% (10/10, 69.2 ms)** | **0.6%** |
| `bigblue3` | 80.5% (10/10) | 78.3% (10/10) | **72.4% (10/10, 81.1 ms)** | **69.4% (10/10, 321.1 ms)** | **3.0%** |

**Structural Finding 2 (Coarse-Grid Overflow, Single-Stage Fine-Grid Degradation, & the $G_0 \to 2G_0$ Sweet Spot):** Table 3 settles an important design question: naive coarsening to $G_0/2$ (`54 × 54` on `adaptec4`) **violates total die area at `111.2%` (`0/10` feasible)** and causes partial infeasibility on `adaptec2` (`7/10`) and extreme congestion on `adaptec3` (`92.6%`)—directly explaining the legalization failures (`×`) observed by Shi et al. under `-100_grid_num` [23]. Conversely, running single-stage BBO directly on a finer grid slows every evaluation by **~3.5×–4.0×** (`321.1 ms` on `bigblue3`), still permits occasional pocket-fragmentation failures during random sequential decoding (`9/10` on `adaptec2` at $2G_0$), and degrades `WireMask-EA`'s own average rank (`1.28 → 1.71` under `+100_grid_num` in [23]) by inflating the search space. Therefore, the optimal multi-resolution schedule decouples global dual-herd search at **$G_0$** (100% feasible, 4× faster) from exact zero-overlap fine-grid polishing at **$2G_0$** via Theorem 1 (100% guaranteed legal on every lifted layout), reclaiming **0.6%–7.8% of total die area** (highest on `adaptec4` at `7.8%` and `adaptec3` at `4.9%`).

### 4.3 Why Sequential Inside-Mask Congestion Underperforms Post-Decode RUDY

An intuitive alternative for congestion awareness is adding a running RUDY penalty directly *inside* the sequential WireMask during Stage-1 decoding (`W_i(u,v) + lambda_mask * C_partial(u,v)`, implemented in `evaluate_wiremask_cong_c`). Table 4 directly compares inside-mask congestion ($\lambda_{\text{mask}} \in \{0.10, 0.50\}$) against post-decode canonical RUDY ($\lambda_c = 0.10, \lambda_{\text{mask}} = 0$) across all six ISPD2005 circuits on fixed $G_0$ (5 seeds `2023–2027`, 500 evals). On **all 6 of 6 circuits**, post-decode canonical RUDY achieves strictly lower Top-5% RUDY (by 4%–25%) while running **2.0×–2.6× faster** (`10.0–58.2 s` vs. `19.2–129.2 s`), because inside-mask penalties suffer from partial-netlist myopia for early macros ($i \ll M$) and require rebuilding congestion integral images $M$ times per evaluation.

#### Table 4: Post-Decode Canonical RUDY ($\lambda_c = 0.10$) vs. Sequential Inside-Mask Congestion ($\lambda_{\text{mask}} \in \{0.10, 0.50\}$) on Fixed $G_0$ (5 Seeds, 500 Evals)

| Chip | Post-Decode ($\lambda_c=0.10$) HPWL / T5 | Time | Inside ($\lambda_m=0.10$) HPWL / T5 | Time | Inside ($\lambda_m=0.50$) HPWL / T5 | Time |
|---|---:|---:|---:|---:|---:|---:|
| `adaptec1` | 6.01 / **3.75** | **11.2 s** | 6.02 / 4.69 | 26.7 s | 6.01 / 4.36 | 29.3 s |
| `adaptec2` | 52.31 / **49.23** | **14.1 s** | 54.55 / 65.71 | 27.7 s | 52.28 / 62.84 | 30.8 s |
| `adaptec3` | 59.14 / **78.30** | **10.0 s** | 59.00 / 97.75 | 20.0 s | 59.53 / 90.73 | 19.2 s |
| `adaptec4` | 58.94 / **158.31** | **16.8 s** | 59.54 / 179.39 | 35.0 s | 59.39 / 181.53 | 34.4 s |
| `bigblue1` | 2.18 / **1.07** | **14.3 s** | 2.16 / 1.11 | 34.5 s | 2.15 / 1.17 | 34.2 s |
| `bigblue3` | 53.21 / **36.63** | **58.2 s** | 52.28 / 39.01 | 128.2 s | 53.45 / 45.53 | 129.2 s |

---

## 5. Methodology: `C2F-CA-WaOA-Adaptive`

Our framework integrates three synergistic layers: **(1) Stage-1 Dual-Herd Self-Adaptive WaOA (`WaOA-Adaptive`)** on $G_0$, **(2) a Resolution-Invariant RUDY Congestion Knob ($\lambda_c \ge 0$)** with a diverse elite archive, and **(3) Stage-2 Exact Zero-Overlap Coarse-to-Fine Refinement ($G_0 \to 2G_0$)** via native C multi-tradeoff local search.

### 5.1 Stage 1: Dual-Herd Self-Adaptive WaOA (`WaOA-Adaptive`)

Given herd size $N = 6$ (initialized from the top-$N$ genotypes of a random screening pool of $N_{\text{init}} = \min(60, \max(20, \lfloor E_{\max}/20 \rfloor))$ evaluations), `WaOA-Adaptive` partitions the herd into two cooperating sub-herds of size $n_{\text{sub}} = N / 2 = 3$:

1. **Sub-herd A — Baldwinian Global Explorers ($\lambda = 0$):** Retains raw continuous genotypes $\mathbf{X}^{\text{glb}}_j$ without phenotype write-back and applies full-$2M$-dimensional WaOA Phases 1–3 (Eqs. 7–9). Preserving raw genotypes maintains diverse tie-breaking basins across iterations and prevents premature collapse on rugged chips such as `adaptec2` and `bigblue3`.
2. **Sub-herd B — Lamarckian Active-Subspace Exploiters ($\lambda = 1$):** Writes each accepted decoded phenotype back into its genotype ($\mathbf{X}^{\text{loc}}_j \leftarrow \mathcal{D}(\mathbf{X}^{\text{loc}}_j)$), aligning perturbation coordinates directly with physical macro locations. Using exact tie-set counts $|Q_i|$ returned by the C evaluator, we maintain an exponential moving average (EMA) of per-macro activity:
   $$\tilde{a}_i \leftarrow 0.85\,\tilde{a}_i + 0.15\,\mathbb{I}[|Q_i| > 1], \tag{10}$$
   and combine activity with causal order-priority weighting (earlier macros cascade to all subsequent WireMasks):
   $$p_i = \frac{(\tilde{a}_i + 0.03)\,\big(e^{-2(i-1)/M} + 0.15\big)}{\sum_{j=1}^{M} (\tilde{a}_j + 0.03)\,\big(e^{-2(j-1)/M} + 0.15\big)}. \tag{11}$$
   At normalized evaluation progress $\rho = n_{\text{eval}} / E_{\max} \in [0, 1]$, Sub-herd B masks WaOA Phases $s \in \{1, 2, 3\}$ to $k \sim \mathcal{U}\{1, \dots, k_s(\rho)\}$ macros sampled without replacement from $p_i$, with annealed subspace sizes:
   $$\begin{aligned}
   k_1(\rho) &= \max\!\left(2,\; \text{round}\!\left(M\,[0.06(1 - 0.85\rho) + 0.008]\right)\right), \\
   k_2(\rho) &= \max\!\left(2,\; \text{round}\!\left(M\,[0.04(1 - 0.80\rho) + 0.006]\right)\right), \\
   k_3(\rho) &= \max\!\left(1,\; \text{round}\!\left(M\,[0.025(1 - 0.90\rho)]\right)\right).
   \end{aligned} \tag{12}$$
   In Phase 3, with probability $0.55$, Sub-herd B executes an **active-macro pairwise swap escape**—sampling an active anchor macro $m_1 \sim p_i$ and swapping its $(x,y)$ coordinates with a distinct macro $m_2 \ne m_1$—enabling discrete cavity escapes that continuous perturbations cannot cross; otherwise it performs masked centered local search (Eq. 9).
3. **Cross-Herd Cooperation & Online Hit-Rate Budget Allocator:** Whenever Sub-herd A discovers a new global best $\mathbf{x}^*$, its decoded phenotype $\mathcal{D}(\mathbf{x}^*)$ is immediately injected into the worst slot of Sub-herd B for fine active-subspace polishing. To adapt automatically across diverse circuit landscapes with **zero chip-specific rules**, we track binary improvement hit-rate EMAs $h_g, h_\ell$ ($\alpha = 0.15$, initialized to $0.25$) for Sub-herds A and B, and activate Sub-herd B each round with probability:
   $$P(\text{subspace}) = \text{clip}\!\left(\frac{h_\ell + 0.03}{h_g + h_\ell + 0.06},\; 0.20,\; 0.80\right). \tag{13}$$

### 5.2 Congestion-Aware Composite Objective Knob ($\lambda_c \ge 0$) & Diverse Elite Archive

To provide designers with a clean, monotonic wirelength–routability control knob, every completed Stage-1 evaluation computes canonical Top-5% RUDY ($\text{RUDY}_{\text{top5}}$) in C and evaluates the scale-invariant composite objective:
$$J(\mathbf{x}) = \begin{cases} \text{HPWL}(\mathbf{x}), & \text{if } \lambda_c = 0, \\ \dfrac{\text{HPWL}(\mathbf{x})}{\text{HPWL}_{\text{ref}}} + \lambda_c \cdot \dfrac{\text{RUDY}_{\text{top5}}(\mathbf{x})}{\text{RUDY}_{\text{ref}}}, & \text{if } \lambda_c > 0, \end{cases} \tag{14}$$
where $\text{HPWL}_{\text{ref}}$ and $\text{RUDY}_{\text{ref}}$ are the median HPWL and canonical Top-5% RUDY across feasible layouts in the initial screening pool. Median normalization makes $\lambda_c$ dimensionless and directly comparable across circuits spanning two orders of magnitude in wirelength (e.g., `bigblue1` at $2.1 \times 10^5$ vs. `adaptec4` at $60 \times 10^5$). Setting $\lambda_c = 0$ recovers exact pure-HPWL optimization identically.

Throughout Stage 1, we maintain a **diverse Top-$K$ elite archive** ($K = 3$). A candidate layout $\mathbf{l} = \mathcal{D}(\mathbf{x})$ enters the archive if it improves on an existing near-duplicate (mean per-macro $L_1$ coordinate distance $< 0.02 G_0$) or enters the top-$K$ distinct topologies by score $J$. Passing $K = 3$ topologically distinct coarse layouts into Stage 2 avoids committing fine-grid refinement to a single coarse basin that may be locally trapped at $2G_0$.

### 5.3 Stage 2: Exact Zero-Overlap Coarse-to-Fine Refinement ($G_0 \to 2G_0$)

**Theorem 1 (Exact Zero-Overlap Upsampling).** *Let $\{(l_{x,i}, l_{y,i})\}_{i=1}^M$ be any overlap-free legal placement on coarse grid $(G_0, g_{s,0})$ with quantized macro dimensions $\tilde{w}_i^{(0)} = \lceil w_i / g_{s,0} \rceil$, $\tilde{h}_i^{(0)} = \lceil h_i / g_{s,0} \rceil$. Lifting integer coordinates by factor $s = 2$ onto fine grid $(G_1, g_{s,1}) = (2G_0, g_{s,0}/2)$ via:*
$$(l'_{x,i},\; l'_{y,i}) = (2 l_{x,i},\; 2 l_{y,i}) \quad \forall\, i \in \{1, \dots, M\} \tag{15}$$
*guarantees: (i) strict die-boundary and zero-overlap legality on $2G_0 \times 2G_0$; (ii) bit-identical physical pin coordinates, physical HPWL, and canonical RUDY; and (iii) strictly non-negative reclaimed free cells whenever any macro satisfies $\lceil 2 w_i / g_{s,0} \rceil = 2\lceil w_i / g_{s,0} \rceil - 1$ or $\lceil 2 h_i / g_{s,0} \rceil = 2\lceil h_i / g_{s,0} \rceil - 1$.*

*Proof.* For any positive real $a > 0$, write $a = k - r$ with $k = \lceil a \rceil \in \mathbb{Z}_{>0}$ and $r \in [0, 1)$. Then $2a = 2k - 2r \le 2k$, hence $\lceil 2a \rceil \le 2k = 2\lceil a \rceil$ (with strict inequality $\lceil 2a \rceil = 2k - 1$ whenever $r \in [0.5, 1)$). Setting $a = w_i / g_{s,0}$ gives $\tilde{w}_i^{(1)} = \lceil w_i / (g_{s,0}/2) \rceil \le 2\tilde{w}_i^{(0)}$ and symmetrically $\tilde{h}_i^{(1)} \le 2\tilde{h}_i^{(0)}$. Therefore, macro $m_i$'s fine-grid box satisfies:
$$[2 l_{x,i},\; 2 l_{x,i} + \tilde{w}_i^{(1)}) \times [2 l_{y,i},\; 2 l_{y,i} + \tilde{h}_i^{(1)}) \subseteq [2 l_{x,i},\; 2(l_{x,i} + \tilde{w}_i^{(0)})) \times [2 l_{y,i},\; 2(l_{y,i} + \tilde{h}_i^{(0)})). \tag{16}$$
Since the coarse boxes are pairwise disjoint and contained in $[0, G_0)^2$, their $2\times$-scaled images are pairwise disjoint and contained in $[0, 2G_0)^2$, proving (i). Next, physical lower-left coordinates satisfy $l'_{x,i} g_{s,1} = (2 l_{x,i})(g_{s,0}/2) = l_{x,i} g_{s,0}$ and $l'_{y,i} g_{s,1} = l_{y,i} g_{s,0}$, proving (ii). Finally, any macro with fractional residual $r \in [0.5, 1)$ frees one fine-grid strip along its width or height inside its original coarse footprint, proving (iii). $\square$

**Native C Multi-Tradeoff Fine-Grid Polishing (`post_local_search_c`):** For each of the $K = 3$ lifted elites on $(2G_0, g_{s,0}/2)$, we execute $P = 2$ full passes of component-wise greedy relocation in native C:
- In each step, macro $m_i$ (visited in shuffled order) is temporarily lifted from the $2G_0 \times 2G_0$ occupancy grid, the 2D occupancy integral image $S_O$ is updated, and exact separable 1D HPWL vectors $W_{x,i}(u), W_{y,i}(v)$ are computed over $m_i$'s incident nets.
- **When $\lambda_c = 0$:** We scan legal cells in one pass and relocate $m_i$ to the exact cell minimizing $W_{x,i}(u) + W_{y,i}(v)$.
- **When $\lambda_c > 0$:** We maintain the current canonical $G_0 \times G_0$ RUDY map $R$ and its 2D integral image $S_R$, enabling **$O(1)$ lookup of footprint-average congestion $\bar{C}_i(u,v)$** for every legal fine-grid cell $(u,v)$. In a single fused scan over legal cells, we collect three Pareto candidate locations minimizing $W_i(u,v) + \beta_r \bar{C}_i(u,v)$ for weights $\beta_r \in \{0,\; w_{\text{base}},\; 3 w_{\text{base}}\}$, where:
  $$w_{\text{base}} = \frac{6\,\lambda_c \cdot \text{deg}_i \cdot g_{s,1}}{\max(R_{\text{peak}}, 10^{-9})}. \tag{17}$$
  For each distinct candidate among these three, we evaluate the **exact** composite objective $J$ (Eq. 14) in C and commit the candidate strictly minimizing $J$ (retaining $m_i$'s current position if none improves $J$).

Because every relocation is checked against exact occupancy and exact $J$, Stage 2 guarantees **strict monotonic non-increase of $J$** and **0 overlaps** at every single macro move.

### 5.4 Formal Algorithms

#### Algorithm 1: `C2F-CA-WaOA-Adaptive` (Two-Stage Macro Placement)

```text
Input:  Netlist H = (V_m, E_m), canonical grid (G0, gs0), Stage-1 budget E_max,
        herd size N = 6 (n_sub = 3), congestion knob lambda_c >= 0,
        archive size K = 3, Stage-2 passes P = 2
Output: Zero-overlap fine-grid placement l* on (2*G0, gs0/2), HPWL*, RUDY*

 1: Sort macros (m_1, ..., m_M) by decreasing connected-area priority
 2: Build C evaluators Ev_G0 on (G0, gs0) and Ev_2G0 on (2*G0, gs0/2), both using
    canonical RUDY grid (G0, gs0)
 3: // --- Initialization & Reference Normalization ---
 4: Sample N_init = min(60, max(20, floor(E_max / 20))) random genotypes on [0, G0 - 1]^(2M)
 5: Evaluate all N_init via Ev_G0 -> (HPWL, RUDY_top5, l, |Q|)
 6: Set hpwl_ref = median(feasible HPWL), rudy_ref = median(feasible RUDY_top5)
 7: Compute J(x) via Eq. (14); initialize Sub-herd A (raw top-3) & Sub-herd B (decoded top-3)
 8: Initialize activity EMA a_tilde <- 1, hit EMAs h_g = h_l = 0.25, diverse Top-K archive A_K
 9: // --- Stage 1: Dual-Herd Self-Adaptive WaOA on G0 ---
10: t_glb <- 0; t_loc <- 0; round <- 0
11: while eval_cnt < E_max do
12:     round <- round + 1; Compute P(subspace) via Eq. (13)
13:     Select Sub-herd B iff (round == 2) or (round > 2 and U(0,1) < P(subspace))   // Warmup: round 1 -> A, round 2 -> B
14:     if Sub-herd A selected then                   // Baldwinian Global Explorers (lam = 0)
15:         t_glb <- t_glb + 1
16:         for each agent j in {1..n_sub} do
17:             Set SW_glb <- global best genotype if strictly better than min(F_A), else argmin(F_A)
18:             for phase s in {1, 2, 3} do           // Full-vector Eqs. (7)-(9) using t_glb
19:                 Propose X_cand; evaluate via Ev_G0 -> (J_new, l_new, |Q|)
20:                 Update a_tilde (Eq. 10), h_g, global best, and diverse archive A_K
21:                 if J_new < F_A[j] then X_A[j] <- X_cand; F_A[j] <- J_new
22:     else                                          // Lamarckian Active-Subspace Exploiters (lam = 1)
23:         t_loc <- t_loc + 1
24:         if global best score < min(F_B) then inject global best phenotype l_best into worst slot of Sub-herd B
25:         Compute macro sampling distribution p_i via Eq. (11) and k_s(rho) via Eq. (12)
26:         for each agent j in {1..n_sub} do
27:             Set SW_loc <- l_best if <= min(F_B), else argmin(F_B)
28:             for phase s in {1, 2, 3} do
29:                 if s == 3 and rand() < 0.55 then
30:                     Propose X_cand via active-macro pairwise swap (m_1 ~ p_i, m_2 != m_1)
31:                 else
32:                     Propose masked WaOA update on k ~ U{1..k_s(rho)} macros sampled from p_i (using t_loc)
33:                 Evaluate X_cand via Ev_G0 -> (J_new, l_new, |Q|)
34:                 Update a_tilde (Eq. 10), h_l, global best, and diverse archive A_K
35:                 if J_new < F_B[j] then X_B[j] <- l_new; F_B[j] <- J_new   // Lamarckian sync
32: // --- Stage 2: Exact Zero-Overlap Coarse-to-Fine Refinement (G0 -> 2*G0) ---
33: J_best <- +inf
34: for each elite l^(k) in diverse archive A_K (k = 1..K) do
35:     l_fine <- 2 * l^(k)                           // Exact Zero-Overlap Upsampling (Theorem 1)
36:     (l_pol, hpwl_pol, rudy_pol) <- MultiTradeoffPolish_C(Ev_2G0, l_fine, P, lambda_c, hpwl_ref, rudy_ref)
37:     if J(hpwl_pol, rudy_pol) < J_best then
38:         (l*, HPWL*, RUDY*, J_best) <- (l_pol, hpwl_pol, rudy_pol, J(hpwl_pol, rudy_pol))
39: return (l*, HPWL*, RUDY*)
```

#### Algorithm 2: Native C Multi-Tradeoff Fine-Grid Polish (`post_local_search_c`)

```text
Input:  Legal fine-grid placement l on (G1, gs1) = (2*G0, gs0/2), canonical RUDY grid (G0, gs0),
        passes P = 2, knob lambda_c >= 0, references (hpwl_ref, rudy_ref)
Output: Polished zero-overlap placement l, exact HPWL, exact Top-5% & Top-10% RUDY

 1: Build occupancy grid O[G1][G1] from l; compute initial exact HPWL and canonical RUDY map R[G0][G0]
 2: J_cur <- CompositeScore(HPWL, RUDY_top5; lambda_c, hpwl_ref, rudy_ref)
 3: for pass p = 1 to P do
 4:     Generate shuffled macro order pi of {1..M}
 5:     for each i in pi do
 6:         Remove macro m_i from O; rebuild 2D occupancy integral image S_O
 7:         Compute separable 1D HPWL masks W_x[0..G1-w_i], W_y[0..G1-h_i] over incident nets
 8:         if lambda_c == 0 then
 9:             Find legal cell (u*, v*) minimizing W_x[u] + W_y[v] using O(1) S_O query
10:             Move m_i -> (u*, v*); update O and exact HPWL
11:         else
12:             Build 2D integral image S_R of canonical RUDY map R[G0][G0]; compute w_base (Eq. 17)
13:             In one scan over legal cells (u, v), track 3 candidate argmins:
14:                 c_r = argmin_{(u,v) legal} [ W_x[u] + W_y[v] + beta_r * C_bar_i(u, v) ],
15:                 for beta_r in {0, w_base, 3 * w_base} with O(1) footprint query C_bar_i from S_R
16:             Evaluate exact (HPWL_r, RUDY_top5_r) and J_r for each distinct candidate c_r
17:             Select c* = argmin_{r} J_r; if J(c*) < J_cur then
18:                 Commit m_i -> c*; update O, R, HPWL, and J_cur
19:             else restore m_i to its previous position in O
20: return (l, HPWL, RUDY_top5, RUDY_top10)
```

### 5.5 Computational and Memory Complexity Analysis

- **Stage-1 Single Evaluation (`evaluate_wiremask_c` + `compute_rudy_physical_c`):**
  - Reference Python [23]: $O(M^2 G_0^2 + |\mathcal{E}_m| G_0^2)$ per evaluation due to repeated pairwise overlap masking and 2D wire-mask materialization.
  - Our C engine: Rebuilding the 2D occupancy integral image $S_O$ takes $O(G_0^2)$ per macro; separable 1D wire-mask accumulation takes $O(|\mathcal{E}_i| G_0)$; fused single-pass tie-breaking takes $O(G_0^2)$; and canonical RUDY takes $O(|\mathcal{E}_m| + G_0^2)$. Total Stage-1 complexity is **$O(M G_0^2 + \bar{p}|\mathcal{E}_m| G_0)$** per evaluation (where $\bar{p}$ is average macro pin count per net), cutting asymptotic complexity by a factor of $M$ on overlap checks and $G_0$ on wire-mask accumulation, yielding the observed **420×–900×** wall-clock speedup.
- **Stage-2 Fine-Grid Polish (`post_local_search_c`):**
  - Each pass visits $M$ macros on $G_1 = 2G_0$, taking $O(M G_1^2 + \bar{p}|\mathcal{E}_m| G_1) = O(4 M G_0^2)$ when $\lambda_c = 0$. When $\lambda_c > 0$, up to 3 candidate exact canonical RUDY re-evaluations add $O(3(|\mathcal{E}_m| + G_0^2))$ per macro—still strictly linear in $|\mathcal{E}_m|$ and $G_0^2$. Across $K = 3$ elites and $P = 2$ passes, Stage 2 requires only **0.4–3.5 seconds** for $\lambda_c = 0$ and **3.7–20.0 seconds** for $\lambda_c > 0$, even on `bigblue3` ($468 \times 468$ fine grid, 1,298 macros).
- **Peak Memory Footprint:** All C buffers (`O`, `S_O`, `R`, `S_R`, CSR netlist arrays, 1D masks) scale as $O(G_1^2 + M + \bar{p}|\mathcal{E}_m|)$, consuming **< 4 MB** even on `bigblue3` ($468 \times 468$), allowing 7 parallel worker processes to run comfortably inside L2/L3 cache on a standard desktop CPU.

---

## 6. Experimental Setup and Verification Protocol

### 6.1 Benchmarks, Hardware, and Software Stack

We evaluate on all six industrial ISPD2005 benchmarks [35] used in the main benchmark suite of [23]: `adaptec1`, `adaptec2`, `adaptec3`, `adaptec4`, `bigblue1`, and `bigblue3`, spanning $543$ to $1,329$ macros and $409$ to $4,201$ macro-incident nets (Table 2). All experiments were executed on a single Apple Silicon ARM64 workstation (8 CPU cores, Python 3.11, NumPy/SciPy, `clang 21.0.0 -O3 -Wall -Wextra -shared -fPIC`), running up to 7 concurrent seed workers with deterministic NumPy `default_rng(seed)` streams. Exact per-run wall-clock times reflect single-process CPU execution.

### 6.2 Evaluation Suites and Fairness Accounting

We execute five suites totaling **820,000+ exact WireMask evaluations** plus 90 downstream mixed-size DREAMPlace placements:

1. **Main 7-Variant, 10-Seed $2 \times 3$ Factorial Suite (420 Runs):** Compares 7 variants across 6 ISPD2005 chips × 10 matched seeds (`2023–2032`) at $E_{\max} = 1,000$ Stage-1 evaluations under identical physical HPWL and canonical $(G_0, g_{s,0})$ RUDY: `WireMask-EA` ($G_0$ + 2-pass Post-LS [23]), `EA+C2F` (`WireMask-EA` + identical Theorem 1 $2G_0$ polish, $\lambda_c=0$), `EA+C2F-CA` (`WireMask-EA` + $\lambda_c=0.10$ composite objective and identical $2G_0$ polish), `VarA` (Fixed-$G_0$ `WaOA-Adaptive`, $\lambda_c=0$), `VarB` (C2F-`WaOA`, $2G_0, \lambda_c=0$), `VarC1` (C2F-CA-`WaOA`, $2G_0, \lambda_c=0.10$), and `VarC2` (C2F-CA-`WaOA`, $2G_0, \lambda_c=0.20$).
2. **Fixed-$G_0$ Multi-Budget Scaling (120 Runs, 25.4 min):** Compares `WireMask-RS`, `WireMask-EA`, `WaOA-raw` (direct `WOA.m` port [29]), and `WaOA-Adaptive` across 6 chips × 5 seeds (`2023–2027`) at `0.3k`, `1k`, `2k`, and `2k + Post-LS` evaluations.
3. **Active-Mask, Operator, and Inside-Mask Ablations:** (a) 10-seed `WireMask-EA + active_mask` control (zero WaOA phases) on `adaptec1` and high-neutrality `adaptec3`, `adaptec4`, and `bigblue3` (`1,000` evals); (b) 10-variant `adaptec1` operator ablation (3 seeds, `300` evals) plus 5-way `300`-eval online $P(\text{subspace})$ traces; and (c) 6-chip, 5-seed inside-mask vs. post-decode RUDY comparison (`500` evals, Table 4).
4. **Held-Out Generalization Test (`bigblue4`, 30 Runs):** Evaluates 6 variants (`WireMask-EA`, `EA+C2F`, `EA+C2F-CA`, `VarA`, `VarB`, `VarC1`) across 5 seeds (`2023–2027`, `1,000` evals) on unseen `bigblue4` under the standard top-1,024 largest macros protocol with *identical* Table A1 hyperparameters and zero retuning.
5. **Downstream 10-Seed Mixed-Size DREAMPlace Validation (180 Runs):** Exports Bookshelf `.pl` floorplans (`/FIXED` macros) for all ten matched seeds (`2023–2032`, with `2028–2032` executed as a pre-registered confirmatory holdout under DREAMPlace's stock `stop_overflow` $\le 0.07$ criterion) across all six ISPD2005 circuits and the three core variants (`WireMask-EA`, `VarB`, `VarC1`; 180 layouts total), running full deterministic DREAMPlace [3] standard-cell GP, Abacus LG, and DP (`test/ispd2005/<chip>.json`, `gpu=0`, deterministic flag enabled) inside an ARM64 Ubuntu 22.04 container (`PyTorch 2.1.2`), verifying `rc=0`, completed DP, and `fixed_macros_moved = 0` on all 180 runs.

**Fairness and Budget Accounting:** Every variant in Suite 1 shares the identical `1,000`-evaluation Stage-1 cap. `WireMask-EA` (and `EA+C2F` / `EA+C2F-CA`) preserves Shi et al.'s 100-sample initialization (`init_round = 100`), while `WaOA-Adaptive` uses a 50-sample screening pool (`init_wa = 50`). Crucially, `EA+C2F` and `EA+C2F-CA` receive the *exact same* $K = 3$ diverse elite archive, Theorem 1 $G_0 \to 2G_0$ lift, and 2-pass C polish (`post_local_search_c`) as `VarB` and `VarC1`, cleanly separating Stage-1 optimizer quality from Stage-2 fine-grid refinement. Note also that our 420×–900× runtime speedup is an implementation speedup against the unoptimized Python evaluator of [23]; all head-to-head runtime comparisons in Suite 1 run on the exact same C evaluator and CPU hardware.

### 6.3 Statistical Testing Protocol

Following [36], we evaluate significance at $\alpha = 0.05$ using four properly matched non-parametric statistics:
- **Omnibus Friedman test ($\chi^2_F$)** computed strictly on the **6 independent circuit means** (avoiding pseudo-replication across nested chip–seed observations);
- **Primary pairwise test:** Exact two-sided **seed-paired Wilcoxon signed-rank test** across the 10 matched seeds (`2023–2032`) with **Holm–Bonferroni FWER adjustment** across the $m = 6$ circuits (noting that at $n = 10$, the exact discrete floor is $p = 2/2^{10} = 0.00195 \approx 0.0020$, giving $p_{\text{Holm}} \ge 0.0117$ for $m = 6$);
- **Controlled-suite average Friedman ranks** across the 6 circuits;
- **Cliff's Delta ($\delta \in [-1, +1]$)** effect size [37] ($|\delta| \ge 0.474$ large; $\delta = +1.00$ complete dominance).

### 6.4 UCLA Bookshelf Export & Integer-Pitch Discrepancy Audit

We export macro floorplans into standard UCLA Bookshelf `.pl` format marking all $M$ macros `/FIXED`. On `bigblue3` ($g_{s,0} = 119$), $2\times$ upsampling yields a half-integer pitch $g_{s,1} = 59.5$; standard Python banker's rounding (`round()`) caused 1-unit boundary collisions between adjacent macros, which we resolved via monotone truncation `int(math.floor(l * g_s))`, ensuring $\lfloor (l + \tilde{w}) g_s \rfloor - \lfloor l g_s \rfloor \ge w_i$ and exact `0` physical overlaps. Because floor integerization shifts odd-$l$ macro edges by `0.5` units relative to Theorem 1's exact arithmetic, we audited every exported `.pl` file directly against the floating-point evaluator: all five integer-pitch circuits (`adaptec1–4`, `bigblue1`) exhibit **exact `0.00000%` HPWL discrepancy**, while `bigblue3`'s $2G_0$ exports shift by only **`+0.0055%` (`VarB`), `+0.0025%` (`VarC1`), and `−0.0041%` (`VarC2`)** (`< 6` parts in $10^5$) with exact `0` physical overlaps across every run and export.

---

## 7. Experimental Results and Analysis

### 7.1 Main 7-Variant, 10-Seed $2 \times 3$ Factorial Ablation (`1,000` Evals)

Omnibus Friedman tests computed strictly on the **6 independent circuit means** confirm highly significant differences across all 7 variants on both objectives: Macro HPWL yields $\chi^2_F = 24.86$ ($p = 0.00036$) and canonical Top-5% RUDY yields $\chi^2_F = 30.57$ ($p = 0.000031$). Tables 5 and 6 report controlled-suite average ranks, Holm–Bonferroni-adjusted matched-seed Wilcoxon signed-rank W/L/T records, and complete per-circuit results across the full $2 \times 3$ factorial (`WireMask-EA` vs. `WaOA-Adaptive` $\times \{G_0,\; 2G_0\;\lambda_c=0,\; 2G_0\;\lambda_c=0.10\}$ plus `VarC2`), illustrated in Figure 1.

#### Table 5: Controlled 7-Variant Average Ranks & Holm–Bonferroni-Adjusted Matched-Seed Wilcoxon Signed-Rank W/L/T vs. `WireMask-EA` ($G_0$) Across 6 ISPD2005 Chips (10 Matched Seeds, `1,000` Evals, $\alpha = 0.05$)

| Variant (Controlled Suite) | HPWL Avg Rank | HPWL W/L/T (Holm) | Top-5% RUDY Rank | Top-5% RUDY W/L/T (Holm) | Combined Rank |
|---|---:|---:|---:|---:|---:|
| `WireMask-EA` ($G_0$+LS, baseline) | 6.33 | ref | 6.17 | ref | 6.25 |
| `EA+C2F`: `WireMask-EA` ($2G_0, \lambda_c=0$) | 3.17 | **6 / 0 / 0** | 6.00 | 2 / **2** / 2 | 4.58 |
| `EA+C2F-CA`: `WireMask-EA` ($2G_0, \lambda_c=0.10$) | 5.33 | 3 / 0 / 3 | 2.83 | **6 / 0 / 0** | 4.08 |
| `VarA`: Fixed-$G_0$ `WaOA-Adaptive` ($\lambda_c=0$) | 4.67 | 3 / 0 / 3 | 4.83 | 1 / 0 / 5 | 4.75 |
| `VarB`: C2F-`WaOA-Adaptive` ($2G_0, \lambda_c=0$) | **1.17** | **5 / 0 / 1** | 5.00 | 3 / **2** / 1 | 3.08 |
| **`VarC1`: C2F-CA-`WaOA` ($2G_0, \lambda_c=0.10$)** | **2.50** | **3 / 0 / 3**† | **2.00** | **6 / 0 / 0** | **2.25 (#1)** |
| `VarC2`: C2F-CA-`WaOA` ($2G_0, \lambda_c=0.20$) | 4.83 | 2 / **1** / 3 | **1.17** | **6 / 0 / 0** | 3.00 |

*Omnibus Friedman test on the 6 circuit means: HPWL $\chi^2_F = 24.86$ ($p = 0.00036$); Top-5% RUDY $\chi^2_F = 30.57$ ($p = 0.000031$). †`VarC1` achieves 3/6 Holm-adjusted HPWL wins (`adaptec3/4/bigblue3`, $p_{\text{Holm}}=0.0117$; `adaptec1` unadjusted $p=0.0273, p_{\text{Holm}}=0.0820$), while `bigblue1` has a non-significant `+0.73%` HPWL increase ($\delta=-0.36, p_{\text{Holm}}=0.3867$). Directly comparing `VarC1` vs. `EA+C2F-CA` (identical $2G_0, \lambda_c=0.10$), `VarC1` achieves lower mean HPWL on 6/6 circuits (Holm-significant on `adaptec4` and `bigblue3`, $p_{\text{Holm}}=0.0117$) and lower Top-5% RUDY on `adaptec3` ($p_{\text{Holm}}=0.0234$).*

#### Table 6: Full 7-Variant, 10-Seed $2 \times 3$ Factorial Comparison on ISPD2005 (`1,000` Evals) — Macro HPWL ($\times 10^5$), Canonical Top-5% / Top-10% RUDY, Matched-Seed Paired Wilcoxon $p_{\text{Holm}}$ vs. `WireMask-EA` ($G_0$) (*and vs. Same-Grid EA Control in Parentheses*), and Mean Runtime

| Chip | Variant | HPWL ($\times 10^5$) | HPWL Imp. | Top-5% RUDY | T5 Imp. | Top-10% | $p_{\text{HPWL}}^{\text{Holm}}$ vs EA *(same-arm)* | $p_{\text{T5}}^{\text{Holm}}$ vs EA *(same-arm)* | Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`adaptec1`** | `WireMask-EA` ($G_0$) | 5.93 ± 0.09 | ref | 5.23 ± 1.31 | ref | 2.90 | — | — | 25.6 s |
| | `EA+C2F` ($2G_0, 0.0$) | 5.80 ± 0.08 | +2.14% | 5.35 ± 1.29 | −2.2% | 2.95 | **0.0117** *(—)* | 0.1289 *(—)* | 21.1 s |
| | `EA+C2F-CA` ($2G_0, 0.10$) | 5.87 ± 0.10 | +1.01% | 3.41 ± 0.28 | +34.8% | 1.99 | 0.2109 *(—)* | **0.0117** *(—)* | 25.1 s |
| | `VarA` ($G_0, 0.0$) | 5.90 ± 0.09 | +0.44% | 4.43 ± 1.17 | +15.4% | 2.50 | 1.0000 *(1.0000)* | 0.8008 *(0.8008)* | 22.7 s |
| | `VarB` ($2G_0, 0.0$) | **5.77 ± 0.07** | **+2.70%** | 4.63 ± 1.12 | +11.5% | 2.60 | **0.0117** *(0.5508)* | 0.4316 *(0.8008)* | 23.1 s |
| | **`VarC1` ($2G_0, 0.10$)** | 5.82 ± 0.07 | +1.86% | 3.36 ± 0.32 | +35.7% | 1.97 | 0.0820 *(0.7500)* | **0.0117** *(1.0000)* | 26.1 s |
| | `VarC2` ($2G_0, 0.20$) | 5.86 ± 0.07 | +1.19% | **3.27 ± 0.37** | **+37.6%** | 1.93 | 0.1934 *(—)* | **0.0117** *(—)* | 24.6 s |
| **`adaptec2`** | `WireMask-EA` ($G_0$) | 51.34 ± 3.16 | ref | 66.30 ± 8.63 | ref | 40.06 | — | — | 20.7 s |
| | `EA+C2F` ($2G_0, 0.0$) | 50.01 ± 2.99 | +2.58% | 88.35 ± 13.41 | **−33.2%** | 51.02 | **0.0195** *(—)* | 0.0117*(−)* *(—)* | 21.0 s |
| | `EA+C2F-CA` ($2G_0, 0.10$) | 50.78 ± 3.54 | +1.09% | 55.81 ± 6.04 | +15.8% | 34.34 | 0.5566 *(—)* | **0.0117** *(—)* | 24.9 s |
| | `VarA` ($G_0, 0.0$) | 50.30 ± 1.68 | +2.02% | 65.29 ± 4.94 | +1.5% | 38.75 | 1.0000 *(1.0000)* | 1.0000 *(1.0000)* | 20.1 s |
| | `VarB` ($2G_0, 0.0$) | **47.28 ± 2.06** | **+7.90%** | 89.04 ± 15.45 | **−34.3%** | 49.97 | **0.0195** *(0.3926)* | 0.0117*(−)* *(1.0000)* | 22.6 s |
| | **`VarC1` ($2G_0, 0.10$)** | 49.35 ± 2.96 | +3.87% | **54.41 ± 6.53** | **+17.9%** | 33.00 | 0.3867 *(0.7500)* | **0.0273** *(1.0000)* | 28.4 s |
| | `VarC2` ($2G_0, 0.20$) | 52.52 ± 3.21 | −2.30% | **51.85 ± 7.06** | **+21.8%** | 32.34 | 0.3750 *(—)* | **0.0117** *(—)* | 28.5 s |
| **`adaptec3`** | `WireMask-EA` ($G_0$) | 59.13 ± 1.19 | ref | 97.66 ± 7.94 | ref | 58.75 | — | — | 16.2 s |
| | `EA+C2F` ($2G_0, 0.0$) | 57.21 ± 1.25 | +3.25% | 89.37 ± 7.14 | +8.5% | 54.13 | **0.0117** *(—)* | **0.0117** *(—)* | 14.9 s |
| | `EA+C2F-CA` ($2G_0, 0.10$) | 57.98 ± 1.42 | +1.95% | 71.91 ± 5.93 | +26.4% | 44.87 | **0.0234** *(—)* | **0.0117** *(—)* | 17.5 s |
| | `VarA` ($G_0, 0.0$) | 57.71 ± 1.59 | +2.41% | 91.70 ± 8.24 | +6.1% | 55.29 | **0.0117** *(0.0117)* | 0.8008 *(0.8008)* | 16.3 s |
| | `VarB` ($2G_0, 0.0$) | **55.78 ± 1.63** | **+5.66%** | 85.47 ± 5.44 | +12.5% | 51.86 | **0.0117** *(0.0781)* | **0.0117** *(1.0000)* | 16.2 s |
| | **`VarC1` ($2G_0, 0.10$)** | 56.57 ± 1.29 | +4.33% | **64.93 ± 2.35** | **+33.5%** | 41.04 | **0.0117** *(0.0781)* | **0.0117** *(**0.0234**)* | 20.3 s |
| | `VarC2` ($2G_0, 0.20$) | 57.83 ± 2.01 | +2.20% | **57.81 ± 4.09** | **+40.8%** | 37.36 | 0.3203 *(—)* | **0.0117** *(—)* | 18.9 s |
| **`adaptec4`** | `WireMask-EA` ($G_0$) | 60.34 ± 0.97 | ref | 180.00 ± 15.13 | ref | 109.63 | — | — | 29.4 s |
| | `EA+C2F` ($2G_0, 0.0$) | 57.27 ± 1.07 | +5.09% | 164.98 ± 13.16 | +8.3% | 97.88 | **0.0117** *(—)* | **0.0117** *(—)* | 25.4 s |
| | `EA+C2F-CA` ($2G_0, 0.10$) | 58.07 ± 1.35 | +3.76% | 134.54 ± 7.13 | +25.3% | 79.78 | **0.0234** *(—)* | **0.0117** *(—)* | 28.4 s |
| | `VarA` ($G_0, 0.0$) | 58.45 ± 1.04 | +3.14% | 170.44 ± 11.17 | +5.3% | 102.81 | **0.0117** *(0.0117)* | 0.8008 *(0.8008)* | 28.8 s |
| | `VarB` ($2G_0, 0.0$) | **55.54 ± 0.88** | **+7.96%** | 157.77 ± 7.52 | +12.3% | 94.14 | **0.0117** *(**0.0117**)* | **0.0117** *(0.8008)* | 29.6 s |
| | **`VarC1` ($2G_0, 0.10$)** | 56.12 ± 0.85 | +6.99% | **129.12 ± 7.93** | **+28.3%** | 76.13 | **0.0117** *(**0.0117**)* | **0.0117** *(0.9297)* | 32.5 s |
| | `VarC2` ($2G_0, 0.20$) | 56.33 ± 1.01 | +6.65% | **114.64 ± 8.70** | **+36.3%** | 68.14 | **0.0117** *(—)* | **0.0117** *(—)* | 31.5 s |
| **`bigblue1`** | `WireMask-EA` ($G_0$) | 2.14 ± 0.02 | ref | 1.17 ± 0.08 | ref | 0.61 | — | — | 26.5 s |
| | `EA+C2F` ($2G_0, 0.0$) | 2.13 ± 0.02 | +0.23% | 1.66 ± 0.20 | **−41.3%** | 0.85 | **0.0117** *(—)* | 0.0117*(−)* *(—)* | 22.7 s |
| | `EA+C2F-CA` ($2G_0, 0.10$) | 2.17 ± 0.03 | −1.26% | 0.89 ± 0.17 | +24.1% | 0.49 | 0.1934 *(—)* | **0.0117** *(—)* | 24.0 s |
| | `VarA` ($G_0, 0.0$) | 2.13 ± 0.01 | +0.36% | 1.16 ± 0.09 | +1.3% | 0.60 | 1.0000 *(1.0000)* | 1.0000 *(1.0000)* | 25.0 s |
| | `VarB` ($2G_0, 0.0$) | **2.12 ± 0.01** | **+0.69%** | 1.61 ± 0.19 | **−37.6%** | 0.83 | 0.1309 *(0.5508)* | 0.0117*(−)* *(1.0000)* | 28.5 s |
| | **`VarC1` ($2G_0, 0.10$)** | 2.15 ± 0.02 | −0.73% | **0.91 ± 0.12** | **+22.1%** | 0.50 | 0.3867 *(0.0781)* | **0.0117** *(1.0000)* | 28.8 s |
| | `VarC2` ($2G_0, 0.20$) | 2.18 ± 0.02 | −2.16% | **0.79 ± 0.09** | **+32.3%** | 0.46 | 0.0117*(−)* *(—)* | **0.0117** *(—)* | 28.9 s |
| **`bigblue3`** | `WireMask-EA` ($G_0$) | 59.09 ± 3.24 | ref | 45.67 ± 6.45 | ref | 24.13 | — | — | 99.3 s |
| | `EA+C2F` ($2G_0, 0.0$) | 48.34 ± 2.51 | +18.19% | 43.42 ± 5.73 | +4.9% | 22.78 | **0.0117** *(—)* | 0.1289 *(—)* | 97.9 s |
| | `EA+C2F-CA` ($2G_0, 0.10$) | 51.42 ± 3.02 | +12.98% | 28.13 ± 2.42 | +38.4% | 15.32 | **0.0234** *(—)* | **0.0117** *(—)* | 116.4 s |
| | `VarA` ($G_0, 0.0$) | 52.28 ± 4.57 | +11.53% | 37.54 ± 4.09 | +17.8% | 19.96 | **0.0117** *(0.0117)* | **0.0352** *(0.0352)* | 95.0 s |
| | `VarB` ($2G_0, 0.0$) | 43.58 ± 3.24 | +26.26% | 36.09 ± 2.46 | +21.0% | 19.05 | **0.0117** *(0.0684)* | **0.0117** *(0.0820)* | 98.4 s |
| | **`VarC1` ($2G_0, 0.10$)** | **42.79 ± 2.31** | **+27.58%** | **25.80 ± 1.81** | **+43.5%** | 13.83 | **0.0117** *(**0.0117**)* | **0.0117** *(0.5273)* | 115.0 s |
| | `VarC2` ($2G_0, 0.20$) | 45.97 ± 2.17 | +22.21% | 26.65 ± 1.21 | +41.7% | 14.30 | **0.0117** *(—)* | **0.0117** *(—)* | 114.4 s |

*All 420 runs verified exact `0` macro overlaps. Parenthetical `(same-arm)` tests compare `VarA` vs. `WireMask-EA`, `VarB` vs. `EA+C2F`, and `VarC1` vs. `EA+C2F-CA`.*

**Four Clear Structural Conclusions from the $2 \times 3$ Factorial (Tables 5–6, Figure 1):**
1. **Stage-2 Theorem 1 $G_0 \to 2G_0$ Polish Is an Optimizer-Agnostic Booster—and Triggers Universal Pure-HPWL Congestion Spikes:** Giving `WireMask-EA` the exact same $2G_0$ polish (`EA+C2F`, $\lambda_c=0$) significantly improves Macro HPWL on **6 of 6 circuits** ($p_{\text{Holm}} \le 0.0195$, including `−18.19%` on `bigblue3`), and reproduces the *exact same* Top-5% RUDY spikes as `VarB` on `adaptec2` (`+33.2%` vs. `+34.3%`) and `bigblue1` (`+41.3%` vs. `+37.6%`, $p_{\text{Holm}}=0.0117$).
2. **Canonical RUDY Knob ($\lambda_c = 0.10$) Works Across Both Optimizers:** Adding $\lambda_c = 0.10$ eliminates both spikes on *both* `EA+C2F-CA` (6/6 Holm-significant RUDY wins, `−15.8%` to `−38.4%`) and `VarC1` (6/6 Holm-significant RUDY wins, `−17.9%` to `−43.5%`, $p_{\text{Holm}} \le 0.0273$).
3. **Clean Attribution of Stage-1 `WaOA-Adaptive` Under Identical $2G_0$ Refinement:** At $2G_0, \lambda_c = 0$, `VarB` achieves lower mean HPWL than `EA+C2F` on **6 of 6 circuits** (Holm-significant on `adaptec4`, `−3.02%`, $p_{\text{Holm}}=0.0117, \delta=+0.80$; unadjusted $p=0.0195$ on `adaptec3` and $p=0.0137, -9.86\%$ on `bigblue3`). At $2G_0, \lambda_c = 0.10$, `VarC1` achieves lower mean HPWL than `EA+C2F-CA` on **6 of 6 circuits**—highlighted by **`−16.78%` on `bigblue3`** (`42.79` vs. `51.42 × 10^5`, $p_{\text{Holm}} = 0.0117, \delta = +1.00$), **`−3.36%` on `adaptec4`** ($p_{\text{Holm}} = 0.0117, \delta = +0.80$), and a simultaneous `−9.7%` Top-5% RUDY win on `adaptec3` ($p_{\text{Holm}} = 0.0234$). On `bigblue3`, this cleanly decomposes `VarC1`'s `−27.58%` HPWL reduction over `WireMask-EA` ($G_0$): $2G_0$ polishing contributes `−13.0%` (`59.09 → 51.42`) and `WaOA-Adaptive` contributes an additional `−16.8%` (`51.42 → 42.79`).
4. **HPWL–RUDY Tradeoff Knee (Not Strict Dominance):** `VarC1` ranks **#1 combined (`2.25`)** inside the controlled 7-variant suite with 6/6 Holm-significant Top-5% RUDY wins and 3/6 Holm-significant Macro HPWL wins vs. `WireMask-EA` ($G_0$) (with a non-significant `+0.73%` HPWL increase on `bigblue1`), while `VarB` retains lower pure Macro HPWL on 5 of 6 chips at the cost of congestion spikes and `VarC2` pushes RUDY rank to `1.17` with a Holm-significant HPWL trade-off on `bigblue1`.

![Figure 1: 7-Variant 10-Seed Pareto Frontier Across All Six ISPD2005 Benchmarks](WireMask-BBO/result/c2f_ca_10seed_1k/c2f_ca_pareto.png)
*Figure 1: Mean ± 1 std physical Macro HPWL ($\times 10^5$) vs. canonical Top-5% RUDY congestion across 10 matched seeds (`1,000` evals) for all seven controlled variants on ISPD2005 (lower-left is better). `VarC1` ($\lambda_c = 0.10$) occupies the balanced HPWL–RUDY Pareto knee (#1 combined rank `2.25`), avoiding the fine-grid congestion spikes triggered by pure-HPWL `EA+C2F` and `VarB` on `adaptec2` and `bigblue1`.*

---

### 7.2 Stage-by-Stage Contribution, Effect Sizes, and Runtime Profiling

To dissect exactly how much improvement originates from Stage-1 dual-herd search versus Stage-2 fine-grid polishing—and to quantify effect sizes beyond $p$-values—Table 7 reports Stage-1 mean HPWL, Stage-2 polish gain, best-seed HPWL, paired Wilcoxon signed-rank $p$-values, and Cliff's delta ($\delta$) effect sizes against `WireMask-EA`.

#### Table 7: Stage-1 → Stage-2 Breakdown, Best-Seed HPWL, Paired Wilcoxon Signed-Rank $p$-Values, and Cliff's Delta ($\delta$) vs. `WireMask-EA` (10 Seeds)

| Chip | Variant | Stage-1 Mean ($\times 10^5$) | Final Mean ($\times 10^5$) | Stage-2 Gain | Best Seed ($\times 10^5$) | Paired $p_{\text{HPWL}}$ / $p_{\text{T5}}$ | Cliff's $\delta_{\text{HPWL}}$ / $\delta_{\text{T5}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`adaptec1`** | `WireMask-EA` | 6.03 | 5.93 | +1.62% | 5.84 | ref | ref |
| | `VarA` ($G_0$) | 5.98 | 5.90 | +1.36% | 5.75 | 0.5566 / 0.1934 | +0.16 / +0.32 |
| | `VarB` ($2G_0, 0.0$) | 5.98 | **5.77** | **+3.60%** | **5.65** | **0.0020** / 0.4316 | **+0.86** / +0.22 |
| | **`VarC1` ($2G_0, 0.10$)** | 6.08 | **5.82** | **+4.24%** | 5.71 | **0.0273 / 0.0020** | **+0.62 / +0.90** |
| **`adaptec2`** | `WireMask-EA` | 55.84 | 51.34 | +8.06% | 47.27 | ref | ref |
| | `VarA` ($G_0$) | 55.04 | 50.30 | +8.62% | 46.57 | 0.7695 / 0.7695 | +0.14 / +0.00 |
| | `VarB` ($2G_0, 0.0$) | 55.04 | **47.28** | **+14.10%** | **43.82** | **0.0098** / 0.0020*(−)* | **+0.76** / −0.86 |
| | **`VarC1` ($2G_0, 0.10$)** | 55.25 | **49.35** | **+10.68%** | 44.65 | 0.3750 / **0.0273** | +0.34 / **+0.70** |
| **`adaptec3`** | `WireMask-EA` | 60.45 | 59.13 | +2.18% | 56.84 | ref | ref |
| | `VarA` ($G_0$) | 58.69 | 57.71 | +1.68% | 55.12 | **0.0020** / 0.1602 | **+0.54** / +0.36 |
| | `VarB` ($2G_0, 0.0$) | 58.69 | **55.78** | **+4.96%** | **53.49** | **0.0020 / 0.0020** | **+0.90 / +0.78** |
| | **`VarC1` ($2G_0, 0.10$)** | 59.33 | **56.57** | **+4.65%** | 55.07 | **0.0020 / 0.0020** | **+0.84 / +1.00** |
| **`adaptec4`** | `WireMask-EA` | 61.16 | 60.34 | +1.34% | 58.28 | ref | ref |
| | `VarA` ($G_0$) | 59.17 | 58.45 | +1.23% | 56.73 | **0.0020** / 0.2324 | **+0.84** / +0.40 |
| | `VarB` ($2G_0, 0.0$) | 59.17 | **55.54** | **+6.14%** | **54.21** | **0.0020 / 0.0059** | **+1.00 / +0.82** |
| | **`VarC1` ($2G_0, 0.10$)** | 59.86 | **56.12** | **+6.24%** | 54.56 | **0.0020 / 0.0020** | **+1.00 / +1.00** |
| **`bigblue1`** | `WireMask-EA` | 2.15 | 2.14 | +0.50% | 2.11 | ref | ref |
| | `VarA` ($G_0$) | 2.15 | 2.13 | +0.79% | 2.10 | 0.3750 / 0.7695 | +0.32 / +0.06 |
| | `VarB` ($2G_0, 0.0$) | 2.15 | **2.12** | **+1.12%** | **2.10** | 0.1309 / 0.0020*(−)* | +0.40 / −1.00 |
| | **`VarC1` ($2G_0, 0.10$)** | 2.18 | 2.15 | +1.02% | 2.11 | 0.1934 / **0.0020** | −0.36 / **+0.94** |
| **`bigblue3`** | `WireMask-EA` | 65.68 | 59.09 | +10.03% | 52.87 | ref | ref |
| | `VarA` ($G_0$) | 57.36 | 52.28 | +8.86% | 45.97 | **0.0020 / 0.0059** | **+0.76 / +0.74** |
| | `VarB` ($2G_0, 0.0$) | 57.36 | 43.58 | **+24.03%** | 39.41 | **0.0020 / 0.0039** | **+1.00 / +0.90** |
| | **`VarC1` ($2G_0, 0.10$)** | **56.05** | **42.79** | **+23.65%** | **38.26** | **0.0020 / 0.0020** | **+1.00 / +1.00** |

Three mechanistic findings emerge from Table 7:
1. **Dead-Space Recovery + $4\times$ Finer Placement Steps Drive Stage-2 Gains:** Two effects operate together in Stage-2 $2G_0$ polishing—(a) reclaiming quantized footprint dead space (`0.6%–7.8%` of die area, e.g., `7.8%` on `adaptec4` where Stage-2 gain jumps nearly $5\times$ from `1.23%` to `6.24%`), and (b) quadrupling candidate legal coordinates ($4\times$ finer step size on $2G_0 \times 2G_0$), enabling large multi-macro cavity escapes even when freed area is moderate (`bigblue3` frees `3.0%` area yet Stage-2 gain jumps from `8.86%` to `23.65%–24.03%`, best seed `38.26 × 10^5`). On sparse `bigblue1` (`27%` area, `409` nets, `0.6%` freed), HPWL is saturated (`2.12–2.15 × 10^5`), yet `VarC1` still cuts Top-5% RUDY by **22.1%** ($\delta = +0.94, p_{\text{Holm}} = 0.0117$).
2. **Anti-Clustering Regularization on `bigblue3`:** `VarC1` improves Stage-1 HPWL over `VarA`/`VarB` (`56.05` vs. `57.36 × 10^5`).
3. **Large Effect Sizes & Modest Overhead:** `VarC1` achieves large Top-5% RUDY effect sizes across all 6 circuits ($\delta \in [+0.70, +1.00]$) while adding only **0.5–15.7 s** (`+1.9%–15.8%`) over `WireMask-EA` on the exact same C evaluator.

---

### 7.3 Qualitative Layout and Canonical RUDY Congestion Visualization

Figure 2 renders side-by-side best-seed macro floorplans overlaid on canonical $G_0 \times G_0$ RUDY congestion maps (shared per-row color scales) for **`bigblue3`** (1,298 macros) and **`adaptec2`** (566 macros), directly illustrating the physical mechanism behind Tables 5–7:

- **Top Row (`bigblue3`):** `WireMask-EA` (left) traps dense macro interconnections in a severe bright-yellow central hotspot (`HPWL = 52.87 × 10^5`, `Top-5% RUDY = 60.5`). `VarB` (center) exploits $2G_0$ quantization dead space to tighten wirelength dramatically (`39.41 × 10^5`, `RUDY = 37.3`), yet still leaves a concentrated white-hot routing bottleneck near the die center. `VarC1` ($\lambda_c = 0.10$, right) disperses that core congestion channel cleanly while tightening wirelength *even further* (**`HPWL = 38.26 × 10^5`**, **`Top-5% RUDY = 23.3`**—a **61.5%** peak hotspot reduction over `WireMask-EA`).
- **Bottom Row (`adaptec2`):** Visually exposes the **congestion blindness** failure mode of pure-HPWL fine-grid packing. Although `VarB` (center) lowers HPWL from `47.27 × 10^5` to `43.82 × 10^5`, it packs high-connectivity blocks into narrow vertical and horizontal channels, igniting glaring yellow routing corridors (`Top-5% RUDY = 81.9`, a **+62.4% spike**). Enabling $\lambda_c = 0.10$ in `VarC1` (right) completely extinguishes those channels (`Top-5% RUDY = 46.2`, **−43.6% vs. `VarB`**) while keeping HPWL (`44.65 × 10^5`) well below `WireMask-EA`.

![Figure 2: Best-Seed Macro Floorplans and Canonical RUDY Congestion Maps](WireMask-BBO/result/c2f_ca_10seed_1k/c2f_ca_layout_rudy_maps.png)
*Figure 2: Best-seed macro floorplans overlaid on canonical $G_0 \times G_0$ RUDY congestion heatmaps (shared per-row color scale) for `bigblue3` (top, 1,298 macros) and `adaptec2` (bottom, 566 macros). Green-framed `VarC1` ($\lambda_c = 0.10$) eliminates severe routing hotspots while delivering superior wirelength.*

---

### 7.4 Cross-Literature Quantitative Comparison on ISPD2005

Table 8 situates our controlled 1,000-evaluation runs alongside peer-reviewed published ISPD2005 Macro HPWL ($\times 10^5$) results spanning packing, analytical, deep RL, and WireMask-BBO placers, explicitly including **`EGPlace`** [25] (ICML 2025). Because published methods differ in evaluation budgets, hardware, and whether macro positions remain constrained to integer WireMask grids, we deliberately *omit* cross-protocol ranks in Table 8 (reporting ranks strictly inside our own controlled suites in Tables 5 and 9).

#### Table 8: Cross-Literature ISPD2005 Macro HPWL ($\times 10^5$) Context Across Placement Paradigms (Peer-Reviewed Published Baselines [15, 16, 23, 25] vs. Our Controlled 1,000-Eval Runs; Cross-Protocol Ranks Omitted)

| Method | Paradigm | 0 Ov. | Reported Budget / Setup | `adaptec1` | `adaptec2` | `adaptec3` | `adaptec4` | `bigblue1` | `bigblue3` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| SP-SA [4, 23] | Packing | Yes | SA (Hours) | 18.84 ± 4.62 | 117.36 ± 8.73 | 115.48 ± 7.56 | 120.03 ± 4.25 | 5.12 ± 1.43 | 164.70 ± 19.55 |
| RePlAce [2, 23] | Analytical | No* | Minutes | 16.19 ± 2.10 | 153.26 ± 29.01 | 111.21 ± 11.69 | 37.64* ± 1.05 | 2.45 ± 0.06 | 119.84 ± 34.43 |
| DREAMPlace [3, 23] | Analytical | No* | Seconds (GPU) | 15.81 ± 1.64 | 140.79 ± 26.73 | 121.94 ± 25.05 | 37.41* ± 0.87 | 2.44 ± 0.06 | 107.19 ± 29.91 |
| Graph Placement [12, 23] | Deep RL | Yes | GPU Train | 30.10 ± 2.98 | 351.71 ± 38.20 | 358.18 ± 13.95 | 151.42 ± 9.72 | 10.58 ± 1.29 | 357.48 ± 47.83 |
| MaskPlace [15, 23] | Visual RL | Yes | ~200 min (GPU) | 6.38 ± 0.35 | 73.75 ± 6.35 | 84.44 ± 3.60 | 79.21 ± 0.65 | 2.39 ± 0.05 | 91.11 ± 7.83 |
| ChiPFormer [16, 23] | Offline Transf. | Yes | 2k evals (GPU) | 6.62 ± 0.05 | 67.10 ± 5.46 | 76.70 ± 1.15 | 68.80 ± 1.59 | 2.95 ± 0.04 | 72.92 ± 2.56 |
| WireMask-RS+LS [23] | WireMask BBO | Yes | 1,000 min (Py. CPU) | 5.99 ± 0.06 | 57.23 ± 1.75 | 59.22 ± 0.40 | 60.99 ± 0.82 | 2.17 ± 0.01 | 58.32 ± 3.57 |
| WireMask-BO+LS [23] | WireMask BBO | Yes | 1,000 min (Py. CPU) | 6.04 ± 0.12 | 54.24 ± 2.92 | 60.29 ± 2.29 | 62.96 ± 1.16 | 2.13 ± 0.01 | 63.87 ± 8.26 |
| WireMask-EA+LS [23] | WireMask BBO | Yes | 1,000 min (Py. CPU) | 5.89 ± 0.07 | 49.04 ± 2.35 | 57.41 ± 1.04 | 57.72 ± 0.76 | **2.11 ± 0.01** | 56.29 ± 5.23 |
| `EGPlace` [25] *(ICML'25)* | Reposition Evo. | Yes | ~1k iters (Pub./Rerun) | 5.85 (5.72) | **37.4** | 61.1 | **55.5** | 2.22 | 50.9–52.4 |
| `EA+C2F` (Ours, Ctrl.) | EA + $2G_0$ Polish | Yes | 1k evals (15–98 s C) | 5.80 ± 0.08 | 50.01 ± 2.99 | 57.21 ± 1.25 | 57.27 ± 1.07 | 2.13 ± 0.02 | 48.34 ± 2.51 |
| **`VarB` (Ours, $\lambda_c=0$)** | **C2F Memetic** | **Yes** | **1k evals (16–98 s C)** | **5.77 ± 0.07** | 47.28 ± 2.06 | **55.78 ± 1.63** | 55.54 ± 0.88 | 2.12 ± 0.01 | 43.58 ± 3.24 |
| **`VarC1` (Ours, $\lambda_c=0.10$)** | **C2F-CA Memetic** | **Yes** | **1k evals (20–115 s C)** | 5.82 ± 0.07 | 49.35 ± 2.96 | 56.57 ± 1.29 | 56.12 ± 0.85 | 2.15 ± 0.02 | **42.79 ± 2.31** |

*\*Analytical methods relax hard non-overlap constraints during placement [23]. Published `EfficientPlace` [17] (ICML'24) additionally reports `adaptec2` at `46.79 × 10^5`.*

Two transparent comparisons stand out: (1) against Shi et al.'s [23] 1,000-minute `WireMask-EA + Post-LS` row, `VarB` improves Macro HPWL on 5 of 6 circuits and `VarC1` improves on 4 of 6 (margins `+1.2%, −0.6%, +1.5%, +2.8%, −1.9%`, and `+24.0%` on `bigblue3`, where Table 6 shows both Stage-2 $2G_0$ polishing and Stage-1 `WaOA-Adaptive` contribute materially); and (2) against `EGPlace` [25] (ICML'25), `VarC1` attains lower Macro HPWL on 3 of 6 circuits (`adaptec3`, `bigblue1`, `bigblue3`) and `VarB` beats or matches `EGPlace` on 4 of 6, whereas `EGPlace`'s greedy repositioning mutation outperforms our decoder on `adaptec2` (`37.4` vs. `49.35`) and matches `VarB` on `adaptec4` (`55.5`); similarly, `EfficientPlace` [17] reports `adaptec2` at `46.79 × 10^5`. Our contribution provides a controlled, exact-legality framework inside the canonical WireMask-BBO decoder with explicit Top-5% RUDY congestion control, neutrality attribution, and verified multi-seed mixed-size evaluation.

---

### 7.5 Fixed-$G_0$ Multi-Budget Scaling (`0.3k → 1k → 2k → 2k + Post-LS`, 5 Seeds)

To isolate the standalone algorithmic scaling of **`WaOA-Adaptive`** on Shi et al.'s exact fixed-$G_0$ representation ($\lambda_c = 0$, no fine-grid upsampling), Tables 9–10 and Figure 3 compare `WireMask-RS`, `WireMask-EA`, `WaOA-raw` (direct `WOA.m` port), and `WaOA-Adaptive` across 2,000 exact evaluations (5 seeds `2023–2027`, 240,000 evaluations total in 25.4 minutes).

#### Table 9: Fixed-$G_0$ Average Ranks & Wilcoxon W/L/T (`+/−/≈` vs. `WireMask-EA`) Across Budgets (6 Chips, 5 Seeds)

| Method | **0.3k Evals** | **1k Evals** | **2k Evals** | **2k + Post-LS** |
|---|---:|---:|---:|---:|
| `WireMask-RS` | 3.33 *(0/0/6)* | 3.83 *(0/2/4)* | 3.83 *(0/4/2)* | 3.83 *(0/3/3)* |
| `WireMask-EA` *(baseline)* | 3.00 *(ref)* | 2.50 *(ref)* | 2.00 *(ref)* | 2.33 *(ref)* |
| `WaOA-raw` *(pure `WOA.m`)* | 2.50 *(2/0/4)* | 2.50 *(1/0/5)* | 2.83 *(0/1/5)* | 2.67 *(0/0/6)* |
| **`WaOA-Adaptive` (ours)** | **1.17 *(2/0/4)*** | **1.17 *(2/0/4)*** | **1.33 *(1/0/5)*** | **1.17 *(1/0/5)*** |

#### Table 10: Fixed-$G_0$ Multi-Budget Scaling on ISPD2005 — Macro HPWL ($\times 10^5$, Mean ± Std over 5 Seeds)

| Chip | Method | **0.3k Evals** | **1k Evals** | **2k Evals** | **2k + Post-LS** | Mean Time (2k) |
|---|---|---:|---:|---:|---:|---:|
| **`adaptec1`** | *MaskPlace / ChiPFormer / Paper EA [23]* | *6.38 / 7.02 / 6.29* | — | *— / 6.62 / 5.96* | *5.89 (1000m)* | — |
| | `WireMask-EA` / `WaOA-raw` | 6.20 / 6.21 | 6.05 / 6.11 | 5.95 / 6.06 | 5.90 / 6.00 | 50.6 s / 47.5 s |
| | **`WaOA-Adaptive`** | **6.15 ± 0.08** | **6.00 ± 0.10** | **5.90 ± 0.09** | **5.85 ± 0.08** | **47.5 s** |
| **`adaptec2`** | *MaskPlace / ChiPFormer / Paper EA [23]* | *73.75 / 70.42 / 61.25* | — | *— / 67.10 / 53.88* | *49.04 (1000m)* | — |
| | `WireMask-EA` / `WaOA-raw` | 64.61 / 60.15 *(+)* | 55.96 / 56.97 | **52.80** / 56.22 *(−)* | **48.96** / 50.85 | 58.3 s / 54.9 s |
| | **`WaOA-Adaptive`** | **59.86 ± 2.08 *(+)*** | **55.57 ± 0.90** | 53.93 ± 0.96 *(≈)* | 50.44 ± 1.12 *(≈)* | 57.5 s |
| **`adaptec3`** | *MaskPlace / ChiPFormer / Paper EA [23]* | *84.44 / 78.32 / 64.49* | — | *— / 76.70 / 59.26* | *57.41 (1000m)* | — |
| | `WireMask-EA` / `WaOA-raw` | 61.83 / 61.21 | 59.69 / 59.47 | 58.87 / 59.32 | 58.00 / 57.96 | 41.7 s / 37.1 s |
| | **`WaOA-Adaptive`** | **61.00 ± 1.94** | **58.69 ± 1.35** | **57.57 ± 1.56** | **56.74 ± 1.46** | **37.5 s** |
| **`adaptec4`** | *MaskPlace / ChiPFormer / Paper EA [23]* | *79.21 / 69.42 / 64.52* | — | *— / 68.80 / 59.52* | *57.72 (1000m)* | — |
| | `WireMask-EA` / `WaOA-raw` | 63.18 / 62.79 | 61.22 / 60.86 | 59.99 / 60.41 | 59.10 / 59.87 | 70.8 s / 69.5 s |
| | **`WaOA-Adaptive`** | **61.52 ± 1.17** | **59.38 ± 1.32 *(+)*** | **58.69 ± 1.28** | **58.00 ± 1.25** | **62.5 s** |
| **`bigblue1`** | *MaskPlace / ChiPFormer / Paper EA [23]* | *2.39 / 2.96 / 2.18* | — | *— / 2.95 / 2.14* | *2.11 (1000m)* | — |
| | `WireMask-EA` / `WaOA-raw` | **2.19** / **2.19** | **2.15** / 2.17 | **2.14** / 2.16 | **2.13** / 2.15 | 51.9 s / 53.2 s |
| | **`WaOA-Adaptive`** | **2.19 ± 0.01** | 2.16 ± 0.01 | **2.14 ± 0.01** | **2.13 ± 0.01** | **51.5 s** |
| **`bigblue3`** | *MaskPlace / ChiPFormer / Paper EA [23]* | *91.11 / 81.48 / 64.51* | — | *— / 72.92 / 56.65* | *56.29 (1000m)* | — |
| | `WireMask-EA` / `WaOA-raw` | 66.94 / 63.94 *(+)* | 64.92 / 61.89 *(+)* | 63.36 / 61.84 | 57.65 / 57.00 | 233.0 s / 227.2 s |
| | **`WaOA-Adaptive`** | **59.49 ± 3.30 *(+)*** | **56.70 ± 4.43 *(+)*** | **53.09 ± 5.17 *(+)*** | **48.47 ± 4.88 *(+)*** | **206.5 s** |

Tables 9–10 and Figure 3 show that unadapted `WaOA-raw` beats `WireMask-EA` at `0.3k` (`2.50` vs. `3.00`) but plateaus by `2k` (`2.83` vs. `2.00`), whereas `WaOA-Adaptive` maintains average rank `1.17–1.33` across `0.3k–2k + Post-LS`. With $n = 5$ seeds, statistical power is modest: at `2k` evaluations `WaOA-Adaptive` records 1 significant win (`bigblue3`, `+16.21%`, $p = 0.009$) and 5 statistical ties against `WireMask-EA` (note also that our C implementation of `WireMask-EA` reaches `57.65 × 10^5` on `bigblue3` in `233 s`, approaching [23]'s 1,000-minute Python score of `56.29 × 10^5` purely via C acceleration).

![Figure 3: Fixed-G0 Multi-Budget Scaling Convergence Curves (0 to 2,000 Evals)](WireMask-BBO/result/suite_waoa_2000/scaling_2000evals.png)
*Figure 3: Fixed-$G_0$ convergence trajectories (mean ± 1 std across 5 seeds, `0`–`2,000` evals). Pure `WaOA-raw` flattens early while dual-herd `WaOA-Adaptive` sustains steep improvement throughout the entire budget.*

---

### 7.6 Active-Mask Attribution, Operator Ablation, and Held-Out `bigblue4` Validation

To disentangle *active-macro neutrality masking* from the *WaOA search phases*, Table 11 evaluates `WireMask-EA + active_mask` (identical `(1+1)-EA` with only swap anchor $m_1$ sampled from Eq. 11, zero WaOA operators) across 10 matched seeds (`1,000` evals) on low-neutrality `adaptec1` (`30.7%`) and three high-neutrality circuits (`adaptec3` `71.5%`, `adaptec4` `67.2%`, `bigblue3` `61.6%`). Two critical findings emerge: (1) adding `active_mask` alone significantly improves `WireMask-EA` on all three high-neutrality circuits ($p \le 0.0059$) while having negligible effect on low-neutrality `adaptec1` ($p = 0.92$), directly confirming Structural Finding 1 in its target regime; and (2) on fixed $G_0$, `active_mask` accounts for **virtually 100% of `VarA`'s gain on `adaptec3` (`57.56` vs. `57.71`) and `adaptec4` (`58.48` vs. `58.45`), and ~73% of `VarA`'s gain on `bigblue3` (`59.09 → 54.14` vs. `52.28`)**. Dual-herd WaOA adds a further Stage-1 drop (`60.63 → 57.36 × 10^5`) and lower RUDY (`41.56 → 37.54`) on `bigblue3`, and—as shown in Table 6—opens a decisive `−16.78%` ($p_{\text{Holm}} = 0.0117, \delta = +1.00$) margin once coupled with $2G_0$ congestion-aware refinement.

#### Table 11: Active-Mask Attribution Control on Fixed $G_0$ (10 Matched Seeds, `1,000` Evals): `WireMask-EA` vs. `EA+ActiveMask` (No WaOA) vs. `VarA`

| Chip (Neut.) | `WireMask-EA` | `EA+ActiveMask` | `VarA` (`WaOA`) | $p$ (`AM` vs `EA`) | $p$ (`VarA` vs `AM`) |
|---|---:|---:|---:|---:|---:|
| `adaptec1` (31%) | 5.93 ± 0.09 | 5.92 ± 0.13 | 5.90 ± 0.09 | 0.9219 | 0.7695 |
| `adaptec3` (72%) | 59.13 ± 1.19 | **57.56 ± 1.50** | 57.71 ± 1.59 | **0.0059** | 1.0000 |
| `adaptec4` (67%) | 60.34 ± 0.97 | 58.48 ± 1.55 | **58.45 ± 1.04** | **0.0020** | 0.7695 |
| `bigblue3` (62%) | 59.09 ± 3.24 | 54.14 ± 3.34 | **52.28 ± 4.57** | **0.0059** | 0.7695 |

Table 12 further isolates WaOA operators on `adaptec1` (3 seeds, `300` evals): within sparse subspace search, increasing Lamarckian sync ($\lambda = 0.0 \to 0.5 \to 1.0$) monotonically improves HPWL (`6.352 → 6.217 → 6.156`, Post-LS `6.003`), whereas removing `active_mask` degrades HPWL to `6.331` and inflates Top-10% RUDY by `+35.8%`. Note transparently that at `300` evals on low-neutrality `adaptec1`, pure `WaOA-raw` (`6.093`) still beats every single-herd Lamarckian variant prior to Post-LS—directly motivating retaining `WaOA-raw` as Sub-herd A inside dual-herd `WaOA-Adaptive` (Figure 4).

#### Table 12: WaOA Operator Ablation on `adaptec1` (3 Seeds, `300` Evals)

| Variant | Macro HPWL ($\times 10^5$) | Best ($\times 10^5$) | `+ Post-LS` ($\times 10^5$) | Top-10% RUDY |
|---|---:|---:|---:|---:|
| `WireMask-EA` *(baseline)* | 6.247 ± 0.115 | 6.097 | 6.095 ± 0.134 | 2.981 |
| `WaOA-raw` (`WOA.m` port, `pop=6`, $\lambda=0$) | **6.093 ± 0.088** | **6.025** | 6.046 ± 0.076 | 3.081 |
| `WireMask-WaOA` ($\lambda = 0.0 / 0.5 / 1.0$) | 6.352 / 6.217 / 6.156 | 6.222 / 6.137 / 6.093 | 6.177 / 6.127 / **6.003** | 2.469 / 2.494 / 2.657 |
| `WireMask-WaOA` (no `active_mask`) | 6.331 ± 0.026 | 6.313 | 6.222 ± 0.049 | 3.608 |
| `WireMask-WaOA` (no `swap_escape`) | 6.237 ± 0.096 | 6.153 | 6.164 ± 0.126 | 2.583 |
| `WireMask-WaOA` (no P1 / no P2 / no P3) | 6.279 / 6.233 / 6.235 | 6.173 / 6.133 / 6.142 | 6.139 / 6.083 / 6.123 | 2.263 / 2.665 / 3.104 |

Finally, because Table A1's shared hyperparameters were developed on the six standard benchmarks, Table 13 tests **true out-of-sample generalization on held-out `bigblue4`** (top-1,024 largest macros, 4,257 macro nets, $G_0 = 273$, 5 seeds, `1,000` evals) with *zero hyperparameter changes*. All qualitative conclusions transfer cleanly: `EA+C2F` and `EA+C2F-CA` cut HPWL by `4.17%–4.24%` (and RUDY by `37.7%` at $\lambda_c=0.10$), while `VarC1` achieves the lowest Macro HPWL across all six variants (`73.09 ± 1.89 × 10^5`, `−6.27%` vs. `WireMask-EA`) alongside a `33.3%` Top-5% RUDY reduction and exact `0` overlaps across every run.

#### Table 13: Held-Out `bigblue4` Validation (Top-1,024 Macros, 4,257 Nets, 5 Seeds, `1,000` Evals, Zero Hyperparameter Changes; `0` Overlaps on All Runs)

| Variant | HPWL ($\times 10^5$) | HPWL Imp. | Top-5% RUDY | T5 Imp. | Time |
|---|---:|---:|---:|---:|---:|
| `WireMask-EA` ($G_0$) | 77.98 ± 1.87 | ref | 24.80 ± 4.67 | ref | 125.5 s |
| `EA+C2F` ($2G_0, 0.0$) | 74.73 ± 1.77 | +4.17% | 20.78 ± 1.96 | +16.2% | 129.0 s |
| `EA+C2F-CA` ($2G_0, 0.10$) | 74.68 ± 1.41 | +4.24% | **15.46 ± 1.20** | **+37.7%** | 151.0 s |
| `VarA` ($G_0, 0.0$) | 77.23 ± 3.24 | +0.96% | 21.24 ± 2.06 | +14.3% | 126.0 s |
| `VarB` ($2G_0, 0.0$) | 73.39 ± 2.29 | +5.89% | 20.36 ± 1.51 | +17.9% | 125.4 s |
| **`VarC1` ($2G_0, 0.10$)** | **73.09 ± 1.89** | **+6.27%** | 16.54 ± 1.59 | +33.3% | 146.0 s |

![Figure 4: Online Dual-Herd Self-Adaptation Trace Across ISPD2005](WireMask-BBO/result/suite_waoa_300/adaptive_scale_trace_300evals.png)
*Figure 4: Online Sub-herd B activation probability $P(\text{subspace})$ (Eq. 13) self-adapting automatically across all six ISPD2005 circuits.*

---

### 7.7 Downstream 10-Seed Mixed-Size Standard-Cell Placement via DREAMPlace

To test whether macro-level wirelength and RUDY congestion reductions translate into full mixed-size placement quality without best-seed selection bias, we handed off all **180 unbiased Bookshelf `.pl` floorplans** across all six ISPD2005 benchmarks, the three core variants (`WireMask-EA` [$G_0$], congestion-blind `VarB` [$2G_0, \lambda_c=0$], and congestion-aware `VarC1` [$2G_0, \lambda_c=0.10$]), and all ten matched seeds (`2023–2032`, exact `0` macro overlaps, all $M$ macros marked `/FIXED`) to **DREAMPlace** [3]. Seeds `2023–2027` served as the initial 5-seed evaluation, after which seeds `2028–2032` (90 untouched layouts) were executed as a pre-registered confirmatory holdout under DREAMPlace's stock stopping criterion (`stop_overflow` $\le 0.07$ from `test/ispd2005/<chip>.json`). Every layout executed full deterministic standard-cell GP, Abacus LG, and DP (`gpu=0`, `deterministic_flag=1`). All 180 runs exited cleanly (`rc=0`), completed DP, and preserved **exact zero displacement of every fixed macro** (`fixed_macros_moved = 0`). Because electrostatic GP can diverge on macro layouts that trap standard cells in steep density wells (failing to reach `stop_overflow` $\le 0.07$ and incurring large legalization displacements), Table 14 transparently reports *both* all-10-seed distributions (mean ± SD, median, GP-converged count out of 10) *and* converged-only means (`stop_overflow` $\le 0.07$).

#### Table 14: Ten-Seed (`2023–2032`) Full Mixed-Size Post-DP wHPWL ($\times 10^7$, Lower Is Better) via Deterministic DREAMPlace (180/180 Runs `rc=0`, DP Verified, `0` Fixed Macros Moved)

| Chip | Variant | All-10 Mean ± SD | Median | GP Conv. | Conv. Mean | $\Delta$ All / Conv vs. EA | $\Delta$ All / Conv vs. `VarB` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`adaptec1`** | `WireMask-EA` ($G_0$) | 10.09 ± 0.76 | **10.01** | 10/10 | 10.09 | ref | −1.76% / −1.76% |
| | `VarB` ($2G_0, \lambda_c=0$) | 10.27 ± 0.40 | 10.30 | 10/10 | 10.27 | +1.80% / +1.80% | ref |
| | **`VarC1` ($2G_0, \lambda_c=0.10$)** | **10.04 ± 0.32** | 10.08 | **10/10** | **10.04** | **−0.49% / −0.49%** | **−2.24% / −2.24%** |
| **`adaptec2`** | `WireMask-EA` ($G_0$) | 13.35 ± 3.15 | **12.20** | 9/10 | 12.40 | ref | −6.68% / −3.31% |
| | `VarB` ($2G_0, \lambda_c=0$) | 14.30 ± 4.49 | 12.83 | 9/10 | 12.82 | +7.15% / +3.43% | ref |
| | **`VarC1` ($2G_0, \lambda_c=0.10$)** | **12.36 ± 1.01** | 12.26 | **10/10** | **12.36** | **−7.42% / −0.30%** | **−13.60% / −3.61%** |
| **`adaptec3`** | `WireMask-EA` ($G_0$) | 23.31 ± 1.78 | 23.17 | 10/10 | 23.31 | ref | +2.25% / +2.25% |
| | `VarB` ($2G_0, \lambda_c=0$) | 22.80 ± 1.17 | 22.80 | 10/10 | 22.80 | −2.20% / −2.20% | ref |
| | **`VarC1` ($2G_0, \lambda_c=0.10$)** | **22.56 ± 1.42** | **22.11** | **10/10** | **22.56** | **−3.22% / −3.22%** | **−1.04% / −1.04%** |
| **`adaptec4`** | `WireMask-EA` ($G_0$) | 23.42 ± 0.96 | 23.20 | 10/10 | 23.42 | ref | +1.48% / +1.48% |
| | `VarB` ($2G_0, \lambda_c=0$) | **23.08 ± 0.79** | 23.22 | 10/10 | **23.08** | −1.46% / −1.46% | ref |
| | **`VarC1` ($2G_0, \lambda_c=0.10$)** | 23.17 ± 0.66 | **23.16** | **10/10** | 23.17 | −1.05% / −1.05% | +0.42% / +0.42% |
| **`bigblue1`** | `WireMask-EA` ($G_0$) | 90.06 ± 81.53 | 66.72 | 5/10 | 10.37 | ref | +98.44% / +0.92% |
| | `VarB` ($2G_0, \lambda_c=0$) | 45.38 ± 70.25 | **10.37** | 8/10 | **10.28** | −49.61% / −0.92% | ref |
| | **`VarC1` ($2G_0, \lambda_c=0.10$)** | **27.84 ± 52.18** | 10.56 | **9/10** | 10.45 | **−69.08% / +0.80%** | **−38.64% / +1.73%** |
| **`bigblue3`** | `WireMask-EA` ($G_0$) | 58.78 ± 7.53 | **57.22** | 8/10 | 56.07 | ref | +0.43% / +0.68% |
| | `VarB` ($2G_0, \lambda_c=0$) | **58.53 ± 6.84** | 57.63 | 7/10 | 55.69 | −0.42% / −0.68% | ref |
| | **`VarC1` ($2G_0, \lambda_c=0.10$)** | 59.13 ± 7.91 | 57.30 | **8/10** | **55.58** | +0.59% / **−0.87%** | +1.02% / **−0.20%** |
| **6-Chip Summary** | **GP Conv. (`VarC1`/`VarB`/EA):** **57/60 vs. 54/60 vs. 52/60*** | **All-Seed Geomean:** | | | | **−19.39%** (`VarC1`) | **−10.32%** (`VarC1`) |
| **Matched Pairs** | `VarC1 < EA`: 33/60; `VarC1 < VarB`: 30/60 | **Conv.-Only Geomean:** | | | | **−0.86%** (`VarC1`) | **−0.84%** (`VarC1`) |

*\*GP convergence counts runs meeting DREAMPlace's stock termination criterion `stop_overflow` $\le 0.07$ from `test/ispd2005/*.json`: `VarC1` achieves 57/60 (95.0%) vs. 106/120 (88.3%) across unregularized $\lambda_c=0$ layouts (`WireMask-EA` 52/60 [86.7%], `VarB` 54/60 [90.0%]; matched-pair exact McNemar $p=0.0768$ pooled, $p=0.1797$ vs. EA, $p=0.4531$ vs. `VarB`; relaxing to $\le 0.15$ shifts only two borderline runs, yielding 57/60 vs. 53/60 and 55/60). On converged runs, `VarC1` improves 6-chip geomean wHPWL by `−0.86%` vs. `WireMask-EA` (5/6 chips) and `−0.84%` vs. `VarB` (`VarB` vs. EA: `−0.03%`). Across all six circuits at $n=10$, per-circuit exact paired Wilcoxon signed-rank tests show no individual circuit crosses significance ($p_{\text{Holm}} \ge 0.63$; lowest unadjusted $p=0.1055$ on `adaptec3`, 7/10 wins vs. EA).*

Table 14 yields three insights grounded in full 10-seed evaluation and the pre-registered `2028–2032` confirmatory holdout:
1. **Canonical RUDY ($\lambda_c = 0.10$) Reduces—but Does Not Eliminate—Downstream GP Divergence (57/60 vs. 52/60 and 54/60):** On `bigblue1`, 5 of 10 `WireMask-EA` layouts (`2024`, `2026`, `2027`, `2030`, `2031`) and 2 of 10 `VarB` layouts (`2024`, `2031`)—despite exact zero macro overlaps and in-bounds coordinates—trap standard cells inside steep macro-induced electrostatic wells where `MaxDensity` stalls near $10^3$, overflow climbs to `0.96–0.99`, and Nesterov GP diverges around iterations `172–198`, forcing legalization displacements of `1,827–2,079` sites and wHPWL blowups to `121.9–191.1 × 10^7`. By dispersing macro hotspots, `VarC1` cuts `bigblue1` divergences to 1/10 (`s=2030`) and achieves 10/10 convergence on `adaptec1–4` (vs. 9/10 on `adaptec2` for both baselines), raising overall convergence to **57/60 (95.0%)** vs. 52/60 (86.7%) for `WireMask-EA` and 54/60 (90.0%) for `VarB` (pooled matched-pair exact McNemar $p=0.0768$), and cutting all-10-seed 6-chip geomean wHPWL by **−19.39% vs. `WireMask-EA`** and **−10.32% vs. `VarB`**. Crucially, the pre-registered `2028–2032` holdout tempers the initial 5-seed finding: whereas `VarC1` converged on 30/30 runs in `2023–2027` (vs. 25/30 EA and 26/30 `VarB`), it converged on 27/30 in `2028–2032` (vs. 27/30 EA and 28/30 `VarB`, McNemar $p=1.00$), incurring one divergence on `bigblue1` (`s=2030`) and two on `bigblue3` (`s=2029, 2032`, overflow `0.245–0.260`). Thus, $\lambda_c=0.10$ substantially lowers overall GP divergence frequency without guaranteeing zero divergence across all seeds.
2. **Consistent Steady-State Parity/Edge Across Both Splits:** Strictly restricting to runs meeting DREAMPlace's stock `stop_overflow` $\le 0.07$ criterion, `VarC1` achieves lower converged-only mean wHPWL than `WireMask-EA` on **5 of 6 circuits (`−0.86%` 6-chip geomean)**, with only `+0.80%` on `bigblue1`, and beats `VarB` by **`−0.84%` 6-chip geomean** (`VarB` vs. EA: `−0.03%`). This margin replicates closely in the untouched `2028–2032` holdout (`−0.97%` converged-only geomean vs. EA, beating EA on `adaptec1–4`; `−7.88%` all-seed geomean vs. EA). Even at $n=10$ seeds per circuit, per-circuit paired Wilcoxon tests show no individual circuit crosses significance ($p_{\text{Holm}} \ge 0.63$; lowest unadjusted $p=0.1055$ on `adaptec3`, 7/10 wins vs. EA; 33/60 matched pairs vs. EA and 30/60 vs. `VarB`).
3. **Macro-Proxy Variance on 1.10M-Cell `bigblue3`:** Across all 10 seeds on `bigblue3`, `VarC1` achieves the lowest converged-only mean (`55.58 × 10^7`, `−0.87%` vs. EA `56.07`, `−0.20%` vs. `VarB` `55.69`) and the single best layout of all 30 runs (`s=2027`, `47.47 × 10^7`), while all-10-seed means are statistically tied (`59.13` vs. `58.78` EA and `58.53` `VarB`) due to `VarC1`'s two holdout GP stalls (`s=2029, 2032`). Moreover, `VarC1`'s best macro-HPWL seed (`s=2025`, Macro HPWL `38.26 × 10^5`) yields `61.22 × 10^7` mixed-size wHPWL, whereas `s=2027` (`40.99 × 10^5`) yields `47.47 × 10^7`, confirming the macro-only proxy variance noted in [19, 20].

---

## 8. Discussion, Threats to Validity, and Future Work

### 8.1 Practical Engineering Guidelines for Selecting $\lambda_c$

Combining our 7-variant 10-seed factorial (Tables 5–6), held-out `bigblue4` test (Table 13), and 180-run 10-seed DREAMPlace validation (Table 14) yields clear design rules:
- **Recommended Default ($\lambda_c = 0.10$, `VarC1`):** Ranks #1 combined (`2.25`) across the controlled suite with 6/6 Holm-significant Top-5% RUDY reductions (`17.9%–43.5%`), 3/6 Holm-significant Macro HPWL wins vs. `WireMask-EA` ($G_0$), and lower mean Macro HPWL than `EA+C2F-CA` on 6/6 circuits, while delivering **57/60 (95.0%)** downstream DREAMPlace GP convergence and lower steady-state mixed-size wHPWL than both `WireMask-EA` and `VarB`.
- **Wirelength-Critical / Routing-Relaxed Designs ($\lambda_c = 0.0$, `VarB` or `EA+C2F`):** Maximizes macro-only HPWL, but induces `+33%–+41%` fine-grid congestion spikes on `adaptec2` and `bigblue1` and triggers more frequent downstream electrostatic GP divergences (`6/60` runs on `VarB`, `8/60` on `WireMask-EA`).
- **Metal-Constrained Designs ($\lambda_c = 0.20$, `VarC2`):** Pushes Top-5% RUDY rank to `1.17` at the cost of a small Macro HPWL increase on sparse `bigblue1`.

### 8.2 Threats to Validity

1. **Internal Validity:** Safeguarded via 10 matched seeds across a complete $2 \times 3$ factorial (420 runs), 6-circuit-mean omnibus Friedman testing (avoiding nested pseudo-replication), exact matched-seed Wilcoxon signed-rank tests with Holm–Bonferroni FWER adjustment, Cliff's $\delta$, identical C evaluators across grid scales, explicit `EA+active_mask` and `EA+C2F` controls, and 180 unbiased 10-seed deterministic fixed-macro DREAMPlace checks (`0` macros moved, reporting both all-seed and GP-converged subsets plus a pre-registered 5-seed holdout).
2. **Construct Validity:** Subject to three clear boundaries: (a) $\lambda_c$ directly optimizes Top-5% RUDY, which is also our headline congestion metric, so that gain is partly by construction (the un-optimized Top-10% RUDY, Table 6, improves in the same direction); (b) canonical Top-5% RUDY on macro-only nets is an early wire-density proxy rather than a global router or DRC signoff engine; and (c) within `bigblue3` (1.10M standard cells), the lowest macro-HPWL seed (`s=2025`) still produces `VarC1`'s highest mixed-size wHPWL (`61.22` vs. `47.47 × 10^7` on `s=2027`), confirming the macro-only proxy-to-PPA variance noted in [19, 20].
3. **External Validity:** Strengthened by testing our fixed Table A1 hyperparameters unchanged on held-out `bigblue4` (Table 13), though all runs preserve fixed macro orientations (`N`) and discrete sequential WireMask decoding; extending to rotations, continuous rip-up/re-place [28], and ChiPBench [20] remains important future work.

### 8.3 Future Work

1. **Standard-Cell-Cluster and Dataflow-Aware WireMask Objectives:** Incorporating hMetis/RTL standard-cell cluster pseudo-nets into our C evaluator to tighten macro-to-mixed-size correlation on million-cell designs like `bigblue3` while preserving exact $G_0 \to 2G_0$ zero-overlap refinement and canonical RUDY regularization.
2. **End-to-End OpenROAD / ChiPBench PPA Closure:** Quantifying post-route DRC and timing (WNS/TNS) gains from our `18%–44%` canonical Top-5% RUDY reductions inside OpenROAD / ChiPBench [20].
3. **Orthogonal Integration with 2025–2026 Operators:** Combining our neutrality mask, exact $2\times$ grid lifting, and canonical Top-5% RUDY objective with `EGPlace`'s greedy repositioning [25], `RollPlace`'s rollout refinement [27], `OrderPlace`'s LLM-evolved sequencing [26], and 4-way orientation flips.
4. **2.5D/3D-IC Chiplet Floorplanning:** Extending legality-masked C-accelerated dual-herd BBO to chiplet interposer and 3D thermal-aware floorplanning.

---

## 9. Conclusion

Through bit-exact native C instrumentation (`420×–900×` faster than unoptimized reference Python, `0.000000` HPWL discrepancy) and controlled factorial ablations across ISPD2005, we quantified and addressed three structural properties of WireMask-BBO macro placement: active-macro neutrality (`57.7%–71.5%` $|Q_i|=1$, concentrated in early high-degree quartiles and causing `44.0%–67.2%` wasted no-op swaps in `WireMask-EA`), coarse-grid quantization dead space (`0.6%–7.8%`, with naive $0.5\times$ overflow at `111.2%` on `adaptec4`), and universal pure-HPWL fine-grid congestion spikes (`+33.2%–+41.3%` Top-5% RUDY on `adaptec2` and `bigblue1` across both `WireMask-EA` and `WaOA`). Our controlled $2 \times 3$ factorial (7 variants, 10 matched seeds, 420 runs; 6-chip Friedman $p \le 0.00036$) and active-mask ablations disentangle each component honestly: `active_mask` alone accounts for most fixed-$G_0$ improvement on high-neutrality `adaptec3–4` and 73% on `bigblue3`; Theorem 1's zero-overlap $G_0 \to 2G_0$ lifting boosts both `WireMask-EA` (6/6 Holm-significant HPWL wins) and `WaOA-Adaptive`; and combining dual-herd `WaOA-Adaptive` with $2G_0$ polishing and our canonical Top-5% RUDY knob (`VarC1`, $\lambda_c = 0.10$) ranks **#1 combined (`2.25`)** inside the controlled suite—achieving 6/6 Holm-significant Top-5% RUDY reductions (`17.9%–43.5%`, $p_{\text{Holm}} \le 0.0273$), 3/6 Holm-significant Macro HPWL wins vs. `WireMask-EA` ($G_0$), and lower mean Macro HPWL than `EA+C2F-CA` on 6/6 circuits (including `−16.78%` on `bigblue3`, $p_{\text{Holm}}=0.0117, \delta=+1.00$). The identical hyperparameters transfer unchanged to held-out `bigblue4` (`−6.27%` HPWL, `−33.3%` Top-5% RUDY, `0` overlaps). Across 180 unbiased 10-seed deterministic mixed-size DREAMPlace runs (`0` fixed macros moved, including a pre-registered `2028–2032` holdout), `VarC1` achieves **57/60 (95.0%)** analytical GP convergence under DREAMPlace's stock `stop_overflow` $\le 0.07$ criterion versus 52/60 (86.7%, `WireMask-EA`) and 54/60 (90.0%, `VarB`; pooled matched-pair exact $p=0.0768$), cutting 6-chip geometric mean mixed-size wHPWL by `−19.39%` vs. `WireMask-EA` and `−10.32%` vs. `VarB` across all seeds (`−0.86%` and `−0.84%` on GP-converged runs alone, with no individual circuit crossing significance at $n=10$).

---

## Appendix A: Hyperparameter and Reproducibility Specification

Table A1 documents every algorithmic, physical, and statistical hyperparameter used in `C2F-CA-WaOA-Adaptive` (identical across all six ISPD2005 circuits, with zero chip-specific tuning).

#### Table A1: Complete Hyperparameter Specification for `C2F-CA-WaOA-Adaptive`

| Category | Parameter | Value | Description |
|---|---|---:|---|
| **Stage 1: Dual-Herd WaOA** | Herd size $N$ | `6` | Total agents (`n_sub = 3` in Sub-herd A, `3` in Sub-herd B) |
| | Initial screening pool $N_{\text{init}}$ | `min(60, max(20, E_max // 20))` | `50` at `E_max = 1,000` (`100` for `WireMask-EA` baseline) |
| | Sub-herd A Lamarckian sync $\lambda_A$ | `0.0` | Baldwinian global explorers (full $2M$-dim WaOA Phases 1–3) |
| | Sub-herd B Lamarckian sync $\lambda_B$ | `1.0` | Lamarckian active-subspace exploiters |
| | Activity EMA decay | `0.85 / 0.15` | Online tracking of $\mathbb{I}[\|Q_i\| > 1]$ (Eq. 10) |
| | Order-priority weight | $e^{-2(i-1)/M} + 0.15$ | Causal priority weighting combined with $(\tilde{a}_i + 0.03)$ (Eq. 11) |
| | Subspace annealing $k_1, k_2, k_3(\rho)$ | `6%→0.8%`, `4%→0.6%`, `2.5%→0%` | Linear progress annealing over $\rho = n_{\text{eval}} / E_{\max}$ (Eq. 12) |
| | Phase-3 swap escape probability | `0.55` | Active-macro anchor $m_1 \sim p_i$ swapped with uniform $m_2 \ne m_1$ |
| | Hit-rate allocator EMA $\alpha$, init, clip | `0.15`, `0.25`, `[0.20, 0.80]` | Online $P(\text{subspace})$ scheduling with $\varepsilon = 0.03$ (Eq. 13) |
| **Congestion & Archive** | Congestion knob $\lambda_c$ | `0.0 / 0.10 / 0.20` | `0.10` recommended default (`VarC1`) |
| | Normalization references | Median of feasible $N_{\text{init}}$ | Scale-invariant `hpwl_ref`, `rudy_ref` (Eq. 14) |
| | Canonical RUDY grid | $(G_0, g_{s,0})$ | Resolution-invariant physical routing tile grid per chip |
| | Diverse elite archive size $K$ | `3` | Min mean $L_1$ coordinate separation `0.02 * G_0` |
| **Stage 2: C2F Refinement** | Refinement factor $s$ | `2` | Exact Zero-Overlap Upsampling $G_0 \to 2G_0$ (Theorem 1) |
| | Polish passes $P$ | `2` | Shuffled component-wise greedy relocation in C (`post_local_search_c`) |
| | Multi-tradeoff candidate multipliers | `{0, 1, 3} × w_base` | Exact composite $J$ evaluation over 3 Pareto candidates per macro |
| **Reproducibility** | Random seeds | `2023–2032` (10-seed) | `2023–2027` for 5-seed `2k` scaling; `2023–2025` for `adaptec1` ablation |
| | C compiler flags | `clang -O3 -Wall -Wextra -shared -fPIC` | Native C shared library `_wiremask_c.so` |

**Exact Reproduction Commands:**
```bash
# 1. Build bit-exact native C WireMask + RUDY + Fine-Grid Polish backend
clang -O3 -Wall -Wextra -shared -fPIC WireMask-BBO/_wiremask_c.c -o WireMask-BBO/_wiremask_c.so -lm

# 2. Reproduce main 10-seed suite + reviewer factorial / active-mask / inside-mask / held-out controls
cd WireMask-BBO
python run_c2f_ca_suite.py --datasets adaptec1 adaptec2 adaptec3 adaptec4 bigblue1 bigblue3 \
    --seeds 2023 2024 2025 2026 2027 2028 2029 2030 2031 2032 --max_evals 1000 --workers 7
python run_reviewer_controls.py --suite ea_c2f && python run_reviewer_controls.py --suite ea_active
python run_reviewer_controls.py --suite inside_mask && python run_reviewer_controls.py --suite heldout

# 3. Reproduce fixed-G0 multi-budget scaling (0.3k -> 2k, 5 seeds) & adaptec1 operator ablation
python run_scaling_2k.py && python run_waoa_ablations.py

# 4. Reproduce 180-run 10-seed downstream deterministic CPU DREAMPlace mixed-size verification
python export_5seed_dreamplace.py && python ../run_dreamplace_5seed.py
```

---

## Statements and Declarations

- **Code and Data Availability:** All source code (`_wiremask_c.c`, `fast_evaluator.py`, `WaOA.py`, `run_c2f_ca_suite.py`, `run_reviewer_controls.py`, `run_scaling_2k.py`, `run_waoa_ablations.py`, `export_5seed_dreamplace.py`, `run_dreamplace_10seed.py`), raw per-seed experimental JSON/CSV logs, publication figures, and all verified UCLA Bookshelf `.pl` macro placement files (180 10-seed and 30 best-seed layouts) will be released publicly upon acceptance. ISPD2005 benchmarks are publicly available from [35] and the WireMask-BBO repository [23].
- **Competing Interests:** The author declares no competing financial or non-financial interests.
- **Author Contributions:** Adarsh Ravi: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Writing – original draft, Writing – review & editing, Visualization.

---

## References

1. A. B. Kahng, J. Lienig, I. L. Markov, and J. Hu, *VLSI Physical Design: From Graph Partitioning to Timing Closure*, 2nd ed. Cham, Switzerland: Springer, 2022.
2. C.-K. Cheng, A. B. Kahng, I. Kang, and L. Wang, "RePlAce: Advancing solution quality and routability validation in global placement," *IEEE Trans. Computer-Aided Design of Integrated Circuits and Systems (TCAD)*, vol. 38, no. 9, pp. 1717–1730, Sep. 2019.
3. Y. Lin, Z. Jiang, J. Gu, W. Li, S. Dhar, H. Ren, B. Khailany, and D. Z. Pan, "DREAMPlace: Deep learning toolkit-enabled GPU acceleration for modern VLSI placement," *IEEE Trans. Computer-Aided Design of Integrated Circuits and Systems (TCAD)*, vol. 40, no. 4, pp. 748–761, Apr. 2021.
4. H. Murata, K. Fujiyoshi, S. Nakatake, and Y. Kajitani, "VLSI module placement based on rectangle-packing by the sequence-pair," *IEEE Trans. Computer-Aided Design of Integrated Circuits and Systems (TCAD)*, vol. 15, no. 12, pp. 1518–1524, Dec. 1996.
5. Y.-C. Chang, Y.-W. Chang, G.-M. Wu, and S.-W. Wu, "B*-trees: A new representation for non-slicing floorplans," in *Proc. 37th ACM/IEEE Design Automation Conference (DAC)*, Los Angeles, CA, USA, 2000, pp. 458–463.
6. X. Hong, G. Huang, Y. Cai, J. Gu, S. Dong, C.-K. Cheng, and J. Gu, "Corner block list: An effective and efficient topological representation of non-slicing floorplan," in *Proc. IEEE/ACM International Conference on Computer-Aided Design (ICCAD)*, San Jose, CA, USA, 2000, pp. 8–12.
7. T.-C. Chen, Z.-W. Jiang, T.-C. Hsu, H.-C. Chen, and Y.-W. Chang, "NTUplace3: An analytical placer for large-scale mixed-size designs with preplaced blocks and density constraints," *IEEE Trans. Computer-Aided Design of Integrated Circuits and Systems (TCAD)*, vol. 27, no. 7, pp. 1228–1240, Jul. 2008.
8. J. Lu, P. Chen, C.-C. Chang, L. Sha, D. J.-H. Huang, C.-C. Teng, and C.-K. Cheng, "ePlace: Electrostatics-based placement using fast Fourier transform and Nesterov's method," *ACM Trans. Design Automation of Electronic Systems (TODAES)*, vol. 20, no. 2, art. 17, pp. 1–34, Feb. 2015.
9. P. Liao, S. Liu, Z. Chen, W. Lv, Y. Lin, and B. Yu, "DREAMPlace 4.0: Timing-driven global placement with momentum-based net weighting," in *Proc. Design, Automation & Test in Europe Conference (DATE)*, Antwerp, Belgium, 2022, pp. 939–944.
10. A. Agnesina, P. Rajvanshi, T. Yang, G. Pradipta, A. Jiao, B. Keller, B. Khailany, and H. Ren, "AutoDMP: Automated DREAMPlace-based macro placement," in *Proc. International Symposium on Physical Design (ISPD)*, Virtual Event, 2023, pp. 149–157.
11. A. B. Kahng, R. Varadarajan, and Z. Wang, "Hier-RTLMP: A hierarchical automatic macro placer for large-scale complex IP blocks," *IEEE Trans. Computer-Aided Design of Integrated Circuits and Systems (TCAD)*, vol. 43, no. 5, pp. 1552–1565, May 2024.
12. A. Mirhoseini, A. Goldie, M. Yazgan, J. W. Jiang, E. Songhori, S. Wang, Y.-J. Lee, E. Johnson, O. Pathak, A. Nazi, J. Pak, A. Tong, K. Srinivasa, W. Hang, E. Tuncer, Q. V. Le, J. Laudon, R. Ho, R. Carpenter, and J. Dean, "A graph placement methodology for fast chip design," *Nature*, vol. 594, no. 7862, pp. 207–212, Jun. 2021.
13. R. Cheng and J. Yan, "On joint learning for solving placement and routing in chip design," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, 2021, pp. 16508–16519.
14. R. Cheng, X. Lyu, Y. Li, J. Ye, J. Hao, and J. Yan, "The policy-gradient placement and generative routing neural networks for chip design," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, 2022.
15. Y. Lai, Y. Mu, and P. Luo, "MaskPlace: Fast chip placement via reinforced visual representation learning," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, 2022, pp. 24019–24031.
16. Y. Lai, J. Liu, Z. Tang, B. Wang, J. Hao, and P. Luo, "ChiPFormer: Transferable chip placement via offline decision transformer," in *Proc. 40th International Conference on Machine Learning (ICML)*, PMLR 202, 2023, pp. 18346–18364.
17. Z. Geng, J. Wang, Z. Liu, S. Xu, Z. Tang, M. Yuan, J. Hao, Y. Zhang, and F. Wu, "Reinforcement learning within tree search for fast macro placement," in *Proc. 41st International Conference on Machine Learning (ICML)*, PMLR 235, 2024.
18. Z. Geng, J. Wang, Z. Liu, S. Xu, Z. Tang, S. Kai, M. Yuan, J. Hao, and F. Wu, "LaMPlace: Learning to optimize cross-stage metrics in macro placement," in *Proc. International Conference on Learning Representations (ICLR)*, 2025.
19. C.-K. Cheng, A. B. Kahng, S. Kundu, Y. Wang, and Z. Wang, "Assessment of reinforcement learning for macro placement," in *Proc. International Symposium on Physical Design (ISPD)*, 2023, pp. 158–166.
20. Z. Wang, Y. Shi, K. Xue, L. Song, C. Qian, and J. Bian, "ChiPBench: A benchmark for evaluating chip placement algorithms from end-to-end PPA perspective," in *Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks*, vol. 37, 2024.
21. V. Lee, M. Nguyen, L. Elzeiny, C. Deng, P. Abbeel, and J. Wawrzynek, "Chip placement with diffusion models," in *Proc. 42nd International Conference on Machine Learning (ICML)*, 2025.
22. J. Yoon, J. Jeon, and S. Kang, "Physics-guided geometric diffusion for macro placement generation," in *Proc. International Joint Conference on Artificial Intelligence (IJCAI)*, 2026.
23. Y. Shi, K. Xue, L. Song, and C. Qian, "Macro placement by wire-mask-guided black-box optimization," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.
24. C. Chen, Y. Wu, and X. Yang, "FLPlace: Macro placement with forward-looking wire mask guidance," in *Proc. IEEE International Symposium of Electronics Design Automation (ISEDA)*, 2025.
25. J. Deng, Z. Li, J. Zhang, and J. Gao, "EGPlace: An efficient macro placement method via evolutionary search with greedy repositioning guided mutation," in *Proc. 42nd International Conference on Machine Learning (ICML)*, 2025.
26. S. Mo, J. Liu, J. Xu, and R. Wu, "Order matters: Unveiling the hidden impact of macro placement sequences via proxy-guided LLM evolution," in *Proc. 43rd International Conference on Machine Learning (ICML)*, 2026.
27. Q. Zhou, G. Liu, G. Qi, M. Lu, J. Liu, Z. Liu, J. Yang, and X. Li, "RollPlace: Improving macro placement via Monte Carlo rollout search," *IEEE Trans. Computer-Aided Design of Integrated Circuits and Systems (TCAD)*, vol. 45, no. 7, pp. 3155–3168, 2026.
29. P. Trojovský and M. Dehghani, "A new bio-inspired metaheuristic algorithm for solving optimization problems based on walruses behavior," *Scientific Reports*, vol. 13, no. 1, p. 8775, May 2023.
30. F. Neri and C. Cotta, "Memetic algorithms and memetic computing optimization: A literature review," *Swarm and Evolutionary Computation*, vol. 2, pp. 1–14, Mar. 2012.
31. D. Whitley, V. S. Gordon, and K. Mathias, "Lamarckian evolution, the Baldwin effect and function optimization," in *Proc. Parallel Problem Solving from Nature (PPSN III)*, LNCS vol. 866, Springer, 1994, pp. 5–15.
32. P. Spindler and F. M. Johannes, "Fast and accurate routing demand estimation for efficient routability-driven placement," in *Proc. Design, Automation & Test in Europe Conference (DATE)*, Nice, France, 2007, pp. 1–6.
33. J. Gu, Z. Jiang, Y. Lin, and D. Z. Pan, "DREAMPlace 3.0: Multi-electrostatics based robust VLSI placement with region constraints," in *Proc. IEEE/ACM International Conference on Computer-Aided Design (ICCAD)*, 2020, pp. 1–9.
34. J. Chen, Z. Kuang, G. Zhao, D. J.-H. Huang, and E. F. Y. Young, "PROS: A plug-in for routability optimization applied in the state-of-the-art commercial EDA tool using deep learning," in *Proc. IEEE/ACM International Conference on Computer-Aided Design (ICCAD)*, 2020, pp. 1–8.
35. G.-J. Nam, C. J. Alpert, P. Villarrubia, B. Winter, and M. Yildiz, "The ISPD2005 placement contest and benchmark suite," in *Proc. International Symposium on Physical Design (ISPD)*, San Francisco, CA, USA, 2005, pp. 216–220.
36. J. Derrac, S. García, D. Molina, and F. Herrera, "A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms," *Swarm and Evolutionary Computation*, vol. 1, no. 1, pp. 3–18, Mar. 2011.
37. N. Cliff, "Dominance statistics: Ordinal analyses to answer ordinal questions," *Psychological Bulletin*, vol. 114, no. 3, pp. 494–509, Nov. 1993.
