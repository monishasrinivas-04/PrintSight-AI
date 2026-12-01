**dev set, in-memory:** 100 synthetic pages (16 clean), detector: classical.

| Defect | Precision | Recall | Predicted | Ground truth |
| --- | --- | --- | --- | --- |
| streak | 0.722 | 0.867 | 54 | 45 |
| banding | 0.745 | 1.0 | 47 | 43 |
| spot | 0.653 | 0.891 | 95 | 46 |
| misregistration | 0.964 | 0.97 | 28 | 33 |
| **all** | **0.728** | **0.928** | | |

| Check | Result |
| --- | --- |
| Pages with defects flagged | 1.0 |
| False alarms on clean pages | 0.0 |
| Colour drift flagged (drifted pages) | 1.0 |
| Drift attributed to the right ink and direction | 1.0 |
| Drift wrongly flagged (no drift) | 0.0 |
| Alignment error, mean / p95 (px) | 0.464 / 1.381 |
| Time per page (s, 2-core CPU) | 1.08 |
| Alignment failures | 0 |
