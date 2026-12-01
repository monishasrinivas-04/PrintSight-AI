**dev set, pdf+jpeg:** 100 synthetic pages (16 clean), detector: classical.

| Defect | Precision | Recall | Predicted | Ground truth |
| --- | --- | --- | --- | --- |
| streak | 0.594 | 0.844 | 64 | 45 |
| banding | 0.7 | 1.0 | 50 | 43 |
| spot | 0.721 | 0.891 | 86 | 46 |
| misregistration | 0.964 | 0.97 | 28 | 33 |
| **all** | **0.711** | **0.922** | | |

| Check | Result |
| --- | --- |
| Pages with defects flagged | 1.0 |
| False alarms on clean pages | 0.062 |
| Colour drift flagged (drifted pages) | 1.0 |
| Drift attributed to the right ink and direction | 1.0 |
| Drift wrongly flagged (no drift) | 0.0 |
| Alignment error, mean / p95 (px) | 0.526 / 1.488 |
| Time per page (s, 2-core CPU) | 1.11 |
| Alignment failures | 0 |
