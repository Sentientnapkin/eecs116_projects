# K5 translation research cycle

The [task](TASK.md) starts from the epoch-74 [matched displacement
analysis](../next/information/RESULTS.md) and [oracle-fusion
pilot](../next/oracle_fusion/README.md).

| Workstream | Output directory |
| --- | --- |
| Dense predictions and production clone timing | `schedule/` |
| Matched-prior and measurement placement diagnostics | `shadow/` |
| IMU, A2, and constant-velocity information | `information/` |
| Whole-flight stochastic and matched perturbation controls | `perturbations/` |

Share read-only caches. Use immutable flight, anchor exposure ns, and
endpoint exposure ns as event keys, then record actual application time,
anchor retention, and acceptance separately. Preserve the production
adaptive clone policy and A2 for the first tests. Start on the existing
development flights, including the warehouse noise outlier. Verify
matched translation-off behavior and review evidence before larger
trajectory sweeps. Host-injected scores measure estimator behavior and
guest filter fuel only. Production depth is disabled.
