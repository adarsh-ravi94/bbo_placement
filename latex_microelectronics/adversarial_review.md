# Adversarial review

**Paper:** Coarse-to-Fine, Congestion-Aware Dual-Herd Walrus Optimization for WireMask-Guided Black-Box Macro Placement (`latex_microelectronics/main.pdf`)

**Verdict:** The paper's own tables do not support the abstract. The search result is a fine-grid local search plus a C evaluator, scored against a baseline set that omits the stronger WireMask follow-ups the paper itself cites. As written, this would not clear a venue that knows the 2023–2026 WireMask literature. The instrumentation, the zero-overlap lifting argument, and the congestion spike on pure-HPWL fine-grid packing are real. The ranking, the "24% over 1,000-minute WireMask-EA," and the mixed-size headline are not.

## The comparison that overturns Table 7

Table 7 ranks VarB #1 and VarC1 #2 among nine overlap-free methods. Every learned and search baseline in that table is copied from Shi et al. (the 1,000-minute numbers). The paper then refuses to enter the methods it spends Section 2 distinguishing itself from, on the grounds that their budgets differ. Table 7 already mixes 1,000 of this paper's evaluations with their 1,000-minute runs.

Those omitted numbers, on the same six circuits, are already better on the metric used to claim rank:

| Circuit | VarB / VarC1 (this paper) | EGPlace (ICML 2025, ~1k iters) | C2FPlace (the coarse-to-fine paper cited here) |
|---|---|---|---|
| adaptec1 | 5.77 / 5.82 | 5.85 (rerun 5.72) | **5.60** |
| adaptec2 | 47.28 / 49.35 | **37.4** | **29.1** |
| adaptec3 | 55.78 / 56.57 | 61.1 | **51.1** |
| adaptec4 | 55.54 / 56.12 | 55.5 | **43.4** |
| bigblue1 | 2.12 / 2.15 | 2.22 | **2.04** |
| bigblue3 | 43.58 / **42.79** | 50.9–52.4 | **37.9** |

HPWL is ×10⁵. EGPlace states that its copied baselines are Shi et al.'s, so adaptec2 at 37.4 is meant to sit on this paper's scale. The best macro-HPWL method here is about 26% worse there than a paper this manuscript cites, and C2FPlace is better than VarC1 on every circuit in this suite. EfficientPlace (ICML 2024, also cited, also absent from Table 7) reports adaptec2 at 46.79, which already beats both VarB (47.28) and Shi's 1,000-minute EA (49.04).

The related-work claim that EGPlace, FLPlace, RollPlace, C2FPlace, and OrderPlace "all optimize pure HPWL and remain blind to localized routing congestion" is false for EGPlace. Its module score is wirelength + λ₁·RUDY congestion + λ₂·overlap, and that paper plots RUDY against λ₁ on adaptec2 and discusses the same local-congestion-versus-HPWL tradeoff treated here as unpublished. C2FPlace is already a coarse-grid search plus a fine stage. What this paper adds is a specific 2× grid lift and a canonical top-5% term. That is a narrower claim than "we resolve the open problems the 2024–2026 line left untouched."

RollPlace is listed as IEEE TCAD 2026. The public record found for this review is arXiv:2610.06316. The venue in Table 1 needs a source.

## The 24% and the 115 seconds are different contributions

The abstract's "surpassing the published 1,000-minute WireMask-EA + Post-LS result by 24.0%" is one cell: bigblue3, 42.79 versus 56.29. On the other five circuits VarC1's margin over that same published row is +1.2%, −0.6%, +1.5%, +2.8%, and −1.9% (bigblue1 gets worse: 2.15 versus 2.11). Section 7.4's "4 of 6" is the accurate sentence. The abstract promotes the outlier.

Table 6 shows where the outlier comes from. On bigblue3, VarC1's Stage-1 HPWL is 56.05, essentially the published 1,000-minute number (56.29). Stage-2 fine-grid polishing then moves it to 42.79 (+23.7%). The dual-herd search is not the 24%.

There is no WireMask-EA + the same 2G₀ polish arm. The ladder is EA on G₀, WaOA on G₀ (VarA), WaOA plus fine polish (VarB). HPWL rank goes 4.50 → 3.33 → 1.17. The jump is the polish the baseline never received. Until EA is given Theorem 1 and `post_local_search_c`, the optimizer does not own the headline.

The time comparison has the same structure. Shi's 1,000 minutes are the reference Python evaluator (Table 2: 8–68 s per eval). The C port is 13–98 ms, and this paper's own EA at 2,000 evaluations already lands next to the published 1,000-minute quality (bigblue3: 57.65 versus 56.29) in 233 s. The 420×–900× figure is an implementation result against an unoptimized Python loop. It is not evidence that WaOA is hundreds of times more sample-efficient. Wall-clock against a 52-thread Xeon running Python is not a controlled runtime result.

## "Zero losses" and the Holm sentence

Fixed-G₀ WaOA-Adaptive "ranks #1 at every budget with zero losses" (Table 8, 5 seeds). At 2,000 evaluations the record against EA is 1 win, 0 losses, 5 ties, average rank 1.33 versus 2.00. With n = 5, "zero losses" means the Wilcoxon test did not fire. Most circuits are ties.

For the full method, the abstract says "four significant wins and zero losses" on macro HPWL in the same breath as the Holm–Bonferroni RUDY result. Those are different standards. Table 4's note says VarC1 keeps 3 of 6 HPWL wins after Holm; adaptec1's unadjusted p = 0.0191 becomes p_Holm = 0.0573. The fourth win is the one that does not survive the correction the abstract advertises. On bigblue1, VarC1's mean HPWL is worse (2.15 versus 2.14, Cliff's δ = −0.36). "Zero losses" means the degradation was not significant at n = 10.

Two further statistics problems:

- The Friedman test on 60 chip–seed blocks (p ~ 10⁻²⁰) treats seeds nested inside circuits as independent blocks. The test on 6 circuit means (p = 0.0019) is the one that matches the design. Leading with the 60-block number is pseudo-replication.
- Seeds 2023–2032 are matched, but the primary p-values in Table 5 are unpaired Mann–Whitney tests. The paired tests are relegated to Table 6 and not corrected as a family. The p = 0.0002 values repeated through Table 5 are the discrete floor of a two-sided rank-sum test at n = 10, not a continuous tail.

The component ablation that is supposed to validate neutrality (Table 10) is 3 seeds on adaptec1, the circuit where only 34% of macros are neutral. The finding under test is the 58–70% regime. On that table, plain WaOA-raw (6.093) beats every Lamarckian variant before post-local-search, so the monotonic λ story does not identify the best optimizer that was run. The missing control is WireMask-EA with the active-macro mask and nothing else. If that matches dual-herd WaOA, the walrus phases are not the result.

## The mixed-size claim selects the favorable mean

Table 11 is one DREAMPlace run per method per circuit, on the best-of-10 seed by macro HPWL (`run_c2f_ca_suite.py` exports `min` of `final_hpwl`). No replicates, no interval, and the seed is chosen on the objective that VarB was built to exploit. That selection is exactly the one that produces the congestion spikes in Figure 2.

The honest summary statistic is in the table, not the abstract. VarC1 versus this paper's EA reimplementation:

- 6-chip geomean: **+0.18%** (worse)
- 5-chip geomean, dropping the largest design: −2.23%

bigblue3 is 1.10M cells. Dropping it is dropping the design where the macro-only proxy fails, then quoting the remainder as the mixed-size result. The abstract's "−2.23% geomean across adaptec1–bigblue1" and "4–5/6" are that subset. VarC1 is also worse than EA on adaptec2 mixed-size HPWL (+2.8%). The −11.3% and −14.3% figures are versus VarB, the pure-HPWL packer that itself is +15.9% to +16.8% worse than EA on those two circuits. Beating a method that choked the channels is a weaker claim than beating the baseline.

The mechanism story can still be true: λ_c = 0.10 beats λ_c = 0 on 5 of 6 chips (−5.32% geomean versus VarA). That sentence should be the claim. It is an n = 1, best-seed observation until DREAMPlace is rerun on every seed.

## The structural findings, stated at their actual size

**Neutrality.** A single active/neutral split per circuit is reported with no seed, no layout distribution, and no dependence on macro order. |Q_i| is a property of a partial placement. Early macros on an empty canvas have large tie sets; late macros are forced. The e^{−2(i−1)/M} term already up-weights early macros, so the mask may be rediscovering placement order. The waste calculation (0.70)² = 49% is an upper bound for a uniform pair swap in which both macros are neutral on the current decode. It is not a measured fraction of no-op EA evaluations. adaptec1 (48% macro area, 34% neutral) versus bigblue1 (27% area, 58% neutral) already breaks "dense circuits are the neutral ones."

**Theorem 1.** The inclusion argument is correct: ⌈2a⌉ ≤ 2⌈a⌉ implies the doubled boxes stay inside the doubled coarse footprints, so a legal G₀ packing stays legal at 2G₀ and physical lower-left coordinates match in exact arithmetic. It is a one-line ceiling fact, and it does not survive the paper's own exporter. bigblue3 has pitch 119, so 2G₀ pitch is 59.5. Banker's rounding caused boundary collisions, and the fix is `floor`. That integerization moves edges relative to the theorem's "bit-identical physical pin coordinates, HPWL, and canonical RUDY." Table 5 HPWL and the Bookshelf files used for Table 11 are not guaranteed to be the same placement. Report both.

**Dead space does not explain the HPWL gain.** The paper says quantization recovery "directly scales" Stage-2 gain. adaptec4 frees 7.8% of die area and gains ~6% HPWL. bigblue3 frees 3.0% and gains 24%. The fine-grid search is doing something the area column does not measure. Calling 0.6–7.8% "reclaimed die area" in the highlights attributes a search effect to a quantization identity.

**Congestion.** Canonical top-5% RUDY on macro-only nets is not routing congestion. There is no global router, no DRC count, no WNS/TNS. Shi et al. already reported top-10% RUDY and warned that it does not track HPWL. Switching the headline metric to top-5% magnifies hotspots. The composite objective also makes λ_c = 0.10 not a universal weight: both terms are divided by the median of that circuit's random initial pool, and Stage 2 adds another formula, w_base = 6 λ_c deg_i g_{s,1} / R_peak, with multipliers {0, 1, 3}. Table 12 is a large tuned constant list, fit on all six test circuits, with no held-out design. "Zero chip-specific tuning" means the same constants are applied to every chip in the test set.

The inside-mask congestion failure (Section 4.3) has no table. A pilot that "degraded adaptec3/4 and bigblue3" cannot carry a structural-finding number.

## What is actually solid

Keep these, at reduced claim strength.

- The C evaluator matches the Python reference to 0 HPWL error on the checks that were run, and integral-image overlap plus separable wire masks are the right implementation of this decoder.
- Pure-HPWL polishing at 2G₀ raises mean top-5% RUDY on adaptec2 (+34.3%) and bigblue1 (+37.6%), and λ_c = 0.10 removes those spikes with large Cliff's δ against this paper's EA. That Pareto knee is visible in Figure 1. It is a knee: VarB still has better HPWL on adaptec2, adaptec3, adaptec4, and bigblue1. "Simultaneous Pareto dominance" and "dominates the Pareto knee across all six" overclaim a tradeoff the paper actually measured.
- Downstream, the same knob moves mixed-size HPWL in the predicted direction relative to λ_c = 0, and the paper correctly flags bigblue3 as the macro-only proxy breaking. That discussion is the best writing in the paper. The abstract then undoes it by quoting the geomean that excludes bigblue3.

## What a revision has to change

1. Put EGPlace, EfficientPlace, and C2FPlace in Table 7, at their published budgets, or rerun them on this evaluator. State rank only inside the set that was actually run. The current #1 rank is an artifact of the rows left out.
2. Add WireMask-EA + the identical G₀→2G₀ polish, with and without λ_c. Attribute Stage-2 HPWL to that arm, not to WaOA.
3. Replace the abstract's 24%, "zero losses," and "−2.23% geomean" with the 6-circuit figures: 4/6 against the published EA row, 3/6 HPWL wins after Holm, and +0.18% mixed-size geomean versus EA.
4. Run DREAMPlace on all 10 seeds, not the best macro-HPWL seed. Report mean and interval.
5. Correct the EGPlace congestion description. Restrict the novelty sentence to canonical top-5% RUDY inside the WireMask objective and the 2× lifting proof.
6. Publish the neutrality protocol (which layouts, which seeds), the post-export HPWL delta on half-integer pitches, and one held-out circuit (bigblue2 or bigblue4, even under the 1,024-macro protocol the other papers use).

The work underneath is a careful ablation of grid resolution versus a RUDY penalty, backed by an evaluator fast enough to run it. The manuscript reports a different, stronger paper.
