**test set, in-memory:** 200 synthetic pages (29 clean), detector: classical.

| Defect | Precision | Recall | Predicted | Ground truth |
| --- | --- | --- | --- | --- |
| streak | 0.567 | 0.757 | 104 | 74 |
| banding | 0.761 | 1.0 | 109 | 106 |
| spot | 0.628 | 0.833 | 156 | 66 |
| misregistration | 0.96 | 0.955 | 75 | 88 |
| **all** | **0.703** | **0.901** | | |

| Check | Result |
| --- | --- |
| Pages with defects flagged | 0.994 |
| False alarms on clean pages | 0.0 |
| Colour drift flagged (drifted pages) | 1.0 |
| Drift attributed to the right ink and direction | 1.0 |
| Drift wrongly flagged (no drift) | 0.008 |
| Alignment error, mean / p95 (px) | 0.585 / 2.021 |
| Time per page (s, 2-core CPU) | 1.09 |
| Alignment failures | 0 |
