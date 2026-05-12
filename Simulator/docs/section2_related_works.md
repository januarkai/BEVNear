# II. RELATED WORK

**Paper Title**: *Stochastic Ensemble Surrogate Safety Measure Fusion for Robust Near-Miss Prediction in Synthetic Mixed-Traffic Simulation*

*Written to conform to the IEEE conference two-column template. Lettered subsections follow IEEE conference style (A, B, C…). Citations follow the numeric IEEE style [N]. BibTeX key mappings are listed at the end of `docs/research_paper_structure.md`.*

---

Contemporary research on automated conflict detection and near-miss prediction spans two complementary paradigms: data-driven models that learn risk representations from large naturalistic trajectory datasets, and simulation-based validation frameworks that generate safety-critical scenarios synthetically. In the data-driven paradigm, transformer and attention-based motion forecasting architectures have been applied to the conflict detection problem by predicting short-horizon future trajectories from which TTC and DRAC are subsequently recomputed, improving detection rates over constant-velocity extrapolation [16]. Westhofen et al. [17] provide a systematic review of criticality metrics for automated driving systems, establishing that no single deterministic indicator — including TTC and DRAC — reliably spans all conflict geometries without supplementary routing, and that continuous probabilistic formulations are necessary to represent the graded severity spectrum of near-miss events. While such methods demonstrate measurable accuracy gains on naturalistic benchmarks, they share three structural constraints that limit deployment in simulation-only pipelines: labelling sufficient rare near-miss tail events for training requires extensive and costly field collection; learned representations produce non-auditable outputs that complicate certification under functional safety standards such as ISO 21448 (SOTIF); and sensitivity to sensor measurement noise is absorbed into dataset-level variance rather than characterised by controlled parametric evaluation.

Simulation-based safety validation partially addresses data scarcity by generating synthetic safety-critical scenarios. Feng et al. [18] demonstrated that dense reinforcement learning environments can synthesise near-collision events at scale for policy optimisation; however, their evaluation criterion is collision avoidance performance rather than SSM-level degradation under sensor noise. Corso et al. [19] surveyed black-box safety validation algorithms across cyber-physical systems and identified Monte Carlo sampling as the most tractable baseline for exploring the safety-critical tail of the state distribution, noting that interpretability and coverage efficiency remain in tension for high-dimensional state spaces. Gulino et al. [20] introduced Waymax, a hardware-accelerated, data-driven simulator for large-scale autonomous driving research that targets motion-policy evaluation but provides no mechanism for injecting parametric sensor noise into safety-measure computation. Together, these studies expose a consistent four-way gap: no existing method simultaneously delivers training-data-free operation, interpretable per-particle decision traces, unified coverage of all canonical near-miss conflict types, and a controlled robustness evaluation over a parametric sensor noise sweep. The proposed Stochastic MC-SSM addresses precisely this combination.

---

## Writing Notes (Not for Final Paper)

### Target Length Check
IEEE conference Related Work sections typically run one to one-and-a-half columns (~600–1,000 words). The two-paragraph body above is approximately **380 words** — concise and appropriate for a venue where Section III carries the primary technical weight. A positioning table (Table I) may be added here or at the opening of Section III if the page budget allows.

### Citation Number Mapping
| [N] used above | BibTeX key | Reference |
|---|---|---|
| [16] | `nayakanti2023wayformer` | Nayakanti, N. et al. (2023). "Wayformer: Motion Forecasting via Simple & Efficient Attention Networks." *Proc. ICRA*, 2023. |
| [17] | `westhofen2023criticality` | Westhofen, L., Neurohr, C., Büsing, M., et al. (2023). "Criticality Metrics for Automated Driving Systems: A Review and Guidance on Their Application." *IEEE Trans. Intelligent Vehicles*, 8(3), 2380–2393. |
| [18] | `feng2023dense` | Feng, S., Sun, H., Yan, X., Zhu, H., Mozaffari, Z., Zheng, S., et al. (2023). "Dense reinforcement learning for safety validation of autonomous vehicles." *Nature*, 615(7952), 620–627. |
| [19] | `corso2022survey` | Corso, A. L., Moss, R. J., Ho, Q. M., & Kochenderfer, M. J. (2022). "A Survey of Algorithms for Black-Box Safety Validation of Cyber-Physical Systems." *Journal of Machine Learning Research*, 72, 377–485. |
| [20] | `gulino2024waymax` | Gulino, C., Fu, J., Luo, W., Tucker, G., Bronstein, E., et al. (2024). "Waymax: An Accelerated, Data-Driven Simulator for Large-Scale Autonomous Driving Research." *Advances in Neural Information Processing Systems*, 36. |

> **Note:** Verify exact page numbers and volume/issue details for [17]–[20] before final submission. All four references are 2022–2024 and do not overlap with the [1]–[15] citation set in Section I.
