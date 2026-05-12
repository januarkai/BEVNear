# Abstract

**Paper Title**: *Stochastic Ensemble Surrogate Safety Measure Fusion for Robust Near-Miss Prediction in Synthetic Mixed-Traffic Simulation*

---

Deterministic Surrogate Safety Measure (SSM) systems discard sensor uncertainty, apply fixed thresholds that misrepresent continuous conflict severity, and fail on lateral conflict types where 1D TTC introduces up to 300% error. This paper proposes the **Stochastic MC-SSM**, which generates $N = 30$ Gaussian-perturbed particle samples per object state, aggregates their multi-type TTC evaluations into a continuous Probability of Near-Miss (PoNM) score, and requires no training data while producing per-particle auditable traces compatible with ISO 21448 (SOTIF). Evaluated against a deterministic Rule-Based SSM across 10,000 synthetic scenarios (15 million frame-level predictions, five conflict types), the MC-SSM achieves 70.9% accuracy, 79.6% precision, and 14.4% FPR — versus an operationally degenerate baseline at FPR = 1.000 — with a 22.6% Brier Score improvement (0.257 vs. 0.332) and a mean early-warning lead of $1.913 \pm 0.315$ s, demonstrating that a stochastic ensemble over a deterministic SSM oracle delivers calibrated, SOTIF-auditable near-miss detection without any labelled data.

---

**Fig. 1.** Stage 1 (*Data Generation*) initialises the BEV simulator ($v_\text{ego}$, $\Delta t$, $w_\text{lane}$, $T$), applies stochastic dynamics ($\varepsilon_t$, $\alpha_\text{agg}$, $p_\text{jerk}$, $p_\text{sw}$), and outputs perturbed object states with ground-truth near-miss and conflict-type labels as a CSV. Stage 2 (*Stochastic MC-SSM*) computes base SSMs ($\text{TTC}_{1D/2D}$, DRAC, MDR), generates $N$ perturbed state vectors, runs a per-particle conflict classifier and SSM oracle in parallel, aggregates votes into PoNM, and classifies as near-miss if $\text{PoNM} > \delta$, otherwise safe.

---

*Keywords*: near-miss prediction, surrogate safety measure, Monte Carlo ensemble, ADAS, SOTIF, BEV simulation