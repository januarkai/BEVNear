# Fig. 2 Caption

**Fig. 2.** EGO vehicle ($v_\text{ego} = 15.0$ m/s) surrounded by five conflict objects — rear-end (same-lane lead), lane-change (adjacent intruder), cut-off (side-road merger), broadside (lateral crosser), right-of-way (far approacher) — with per-frame noise ($\sigma_p = 0.3$ m, $\sigma_v = 1.5$ m/s); ground-truth labels recorded independently.

---

# Table II Caption

**TABLE II.** Five conflict types are detected in priority order on ego-centric state ($d_x$, $d_y$, $v_y$, $v_\text{rel,x}$): Broadside/Right-of-Way (far lateral $|d_y| \geq 5.25$ m) route to $\text{TTC}_{2D}$+MDR; Cut-Off and Lane-Change (non-same-lane, $|d_y| < 5.25$ m) route to $\text{TTC}_{2D}$; Rear-End (same lane $|d_y| < 1.75$ m) routes to $\text{TTC}_{1D}$+DRAC. Lane zones: same $< 1.75$ m, adjacent $1.75$–$5.25$ m, far $\geq 5.25$ m ($w_\text{lane} = 3.5$ m).

---

# Table III Caption

**TABLE III.** Object-level classification across 100,000 predictions (10,000 scenarios): the Stochastic MC-SSM achieves 70.9% accuracy, 79.6% precision, and 14.4% FPR (TN = 42,813) versus a Rule-Based baseline degenerate at FPR = 1.000 (TN = 0); F1 parity (0.659 vs. 0.667) is an artefact of saturated baseline recall at zero specificity.

---

# Table IV Caption

**TABLE IV.** Probabilistic and temporal quality: MC-SSM Brier Score 0.257 (22.6% better than baseline 0.332) reflects calibration coupled to explicit noise parameters; AUROC values are comparable (0.774 vs. 0.783); lower $t$-IoU (0.139 vs. 0.382) indicates targeted detections versus always-on baseline inflation.
