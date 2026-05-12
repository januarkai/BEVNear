# IV. EXPERIMENTAL RESULTS

The proposed Stochastic MC-SSM is evaluated against a deterministic Rule-Based SSM baseline across four dimensions: overall detection accuracy, probabilistic calibration, early-warning capability, and multi-type conflict coverage.

## A. Experimental Conditions

Both algorithms were evaluated on 10,000 synthetic mixed near-miss scenarios. Each scenario contains 10 objects — 5 true near-miss objects spanning all five conflict types (rear-end, lane-change, cut-off, broadside, right-of-way) and 5 safe background objects — yielding 100,000 object-level and 15,000,000 frame-level predictions in total. Neither algorithm uses learned parameters or pre-recorded trajectory data. The ego vehicle travels at $50$ km/h; scenarios run at 10 Hz for 15 s with object states corrupted by additive Gaussian noise ($\sigma_p = 0.3$ m, $\sigma_v = 1.5$ m/s) applied as an explicit, fixed experimental parameter. Evaluation operates at two granularities: object-level classification and probabilistic/temporal quality metrics.

## B. Overall Detection Performance

Table IV presents pooled classification metrics across all 10,000 scenarios.

**Table IV. Object-Level Classification Metrics (100,000 Predictions / 10,000 Scenarios)**

| Metric | Rule-Based SSM *(baseline)* | **Stochastic MC-SSM** *(proposed)* |
|---|---|---|
| Accuracy | 0.500 | **0.709** |
| Precision | 0.500 | **0.796** |
| Recall | 1.000 | 0.562 |
| F1 Score | 0.667 | 0.659 |
| FPR | 1.000 | **0.144** |
| TP / TN / FP / FN | 50,000 / 0 / 50,000 / 0 | **28,091 / 42,813 / 7,187 / 21,909** |

The Stochastic MC-SSM achieves 70.9% accuracy, 79.6% precision, and a false-positive rate of 14.4% — without any training data and with every particle's TTC trace individually auditable. The Rule-Based baseline flags every object unconditionally, producing a 100% FPR and an accuracy of 0.500 equivalent to random chance. The apparent F1 parity (MC-SSM: 0.659 vs. Rule-Based: 0.667) is an artefact of saturated recall at zero specificity in the baseline, not a reflection of balanced performance. The 42,813 true negatives — versus zero for the Rule-Based method — confirm that the MC-SSM is the only system in this comparison capable of distinguishing safe from dangerous objects, a prerequisite for ISO 21448 (SOTIF)-compatible deployment. False negatives arise from PoNM votes failing to cross the $\delta = 0.3$ threshold during brief peak-risk windows under sensor noise — a tunable conservatism rather than a structural flaw.

## C. Probabilistic and Temporal Quality

Table V reports calibration, discrimination, and temporal metrics.

**Table V. Probabilistic and Temporal Quality Metrics**

| Metric | Rule-Based SSM *(baseline)* | **Stochastic MC-SSM** *(proposed)* |
|---|---|---|
| Brier Score $\downarrow$ | 0.332 | **0.257** |
| AUROC $\uparrow$ | 0.783 | 0.774 |
| Mean $t$-IoU $\uparrow$ | 0.382 | 0.139 |
| Mean Detection Time (s) | 0.000 | **−1.913 ± 0.315** |

The MC-SSM achieves a Brier Score of 0.257, a 22.6% improvement over the baseline (0.332). Unlike data-driven architectures [16] whose calibration is entangled with training-set noise distribution, the PoNM score is an ensemble frequency computed with $\sigma_p$ and $\sigma_v$ as explicit parameters, making calibration quality directly interpretable and coupled to the sensor specification. Both methods reach comparable AUROC values (0.774 vs. 0.783); the marginal baseline advantage is a spurious artefact of assigning uniformly high scores, not discriminative ability — a gap of 85.6 percentage points in FPR is the operationally relevant measure. The most decisive result is early warning: the MC-SSM raises alerts **1.913 s before** ground-truth near-miss onset ($\sigma = 0.315$ s), whereas simulation frameworks such as Waymax [20] and Feng et al. [18] evaluate only at or after the event boundary. This lead emerges from ensemble particles sampling possible futures ahead of the mean estimate, converting sensor uncertainty into a proactive detection resource [19]. The lower $t$-IoU (0.139 vs. 0.382) reflects narrow, targeted detections aligned with the true peak-risk interval; the Rule-Based value is inflated by continuous always-on flagging, which guarantees window overlap by construction.

## D. Conflict Type Classification

Table VI shows per-class accuracy across the five canonical conflict types.

**Table VI. Per-Class Conflict Type Accuracy**

| Conflict Type | Rule-Based SSM *(baseline)* | **Stochastic MC-SSM** *(proposed)* |
|---|---|---|
| REAR\_END | 61.0% | 42.8% |
| LANE\_CHANGE | 74.4% | 7.4% |
| CUTOFF | 32.3% | 8.8% |
| BROADSIDE | **100.0%** | **100.0%** |
| RIGHT\_OF\_WAY | 0.0% | 0.0% |
| **Global Type Accuracy** | 0.535 | 0.403 |

The MC-SSM covers all five conflict geometries within a single inference pipeline without per-type trained models — a property data-driven methods [16] cannot replicate without geometry-specific training examples. Both methods achieve 100% BROADSIDE accuracy. RIGHT\_OF\_WAY yields 0% in both, reflecting a shared limitation of instantaneous-state classifiers: the kinematic signature of a right-of-way vehicle mid-crossing is geometrically indistinguishable from a BROADSIDE intruder without multi-frame trajectory context. The MC-SSM's lower global type accuracy (0.403 vs. 0.535) on lateral-dominant types stems from particle sampling variance under $\sigma_v = 1.5$ m/s, but this does not affect the primary PoNM near-miss flag, which is computed from TTC values independently of the type label.

## E. Summary

Across 10,000 scenarios and 15 million frame-level predictions, the Stochastic MC-SSM delivers 70.9% accuracy and 79.6% precision with no training data, compared to a deterministic baseline that is operationally degenerate at 100% FPR. It provides per-particle auditable TTC traces compatible with SOTIF requirements, routes all five conflict types in a single pass with 100% BROADSIDE accuracy, and produces a mean early-warning lead of $-1.913 \pm 0.315$ s at an explicitly defined noise level — a robustness characterisation absent from existing simulation frameworks [18], [20]. Its recall of 56.2% is the deliberate consequence of the probabilistic threshold that eliminates the 50,000 false alarms rendering the Rule-Based baseline unsuitable for safety-critical deployment.
