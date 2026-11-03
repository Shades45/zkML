# Phase 6: CNN scaling with EZKL

| k | parameters | FP32 test acc | status | circuit rows | logrows | setup s | pk MB | prove s | verify ms | proof KB | peak RSS MB | top-1 agreement | circuit acc (n rows) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 5258 | 98.43% | ok | 409152 | 19 | 33.3 | 4598 | 27.61 | 289.9 | 134.7 | 12046 | 1.000 | 99.0% (100) |
| 16 | 12810 | 98.77% | **killed (memory limit or out-of-memory) at prove (image 0)** | | | | | | | | 19040 | | |

Largest size proven: k=8. First failure: k=16 (killed (memory limit or out-of-memory) at prove (image 0)).
