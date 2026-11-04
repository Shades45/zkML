# Phase 6: CNN scaling with EZKL

| k | parameters | FP32 test acc | status | circuit rows | logrows | setup s | pk MB | prove s | verify ms | proof KB | peak RSS MB | top-1 agreement | circuit acc (n rows) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 540 | 94.53% | ok | 47713 | 16 | 7.1 | 575 | 4.04 | 45.8 | 134.7 | 1633 | 1.000 | 98.0% (100) |
| 2 | 1106 | 96.69% | ok | 92709 | 17 | 11.2 | 1150 | 7.66 | 82.1 | 134.7 | 3040 | 1.000 | 99.0% (100) |
| 4 | 2346 | 98.11% | ok | 189478 | 18 | 20.8 | 2299 | 15.00 | 176.0 | 134.7 | 6247 | 0.990 | 99.0% (100) |
| 8 | 5258 | 98.43% | ok | 409152 | 19 | 33.3 | 4598 | 27.61 | 289.9 | 134.7 | 12046 | 1.000 | 99.0% (100) |
| 16 | 12810 | 98.77% | **killed (memory limit or out-of-memory) at prove (image 0)** | | | | | | | | 19040 | | |

Largest size proven: k=8. First failure: k=16 (killed (memory limit or out-of-memory) at prove (image 0)).

Source run per size:
- k=1: phase6_cnn_scaling-20261102T032944Z
- k=2: phase6_cnn_scaling-20261102T033050Z
- k=4: phase6_cnn_scaling-20261102T033050Z
- k=8: phase6_cnn_scaling-20261102T093437Z
- k=16: phase6_cnn_scaling-20261102T093437Z
