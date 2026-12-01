**test set, pdf+jpeg:** 200 synthetic pages (29 clean), detector: classical.

| Defect | Precision | Recall | Predicted | Ground truth |
| --- | --- | --- | --- | --- |
| streak | 0.436 | 0.757 | 133 | 74 |
| banding | 0.741 | 1.0 | 112 | 106 |
| spot | 0.539 | 0.833 | 180 | 66 |
| misregistration | 0.935 | 0.955 | 77 | 88 |
| **all** | **0.618** | **0.901** | | |

| Check | Result |
| --- | --- |
| Pages with defects flagged | 0.988 |
| False alarms on clean pages | 0.138 |
| Colour drift flagged (drifted pages) | 1.0 |
| Drift attributed to the right ink and direction | 1.0 |
| Drift wrongly flagged (no drift) | 0.008 |
| Alignment error, mean / p95 (px) | 0.646 / 2.121 |
| Time per page (s, 2-core CPU) | 1.11 |
| Alignment failures | 0 |
