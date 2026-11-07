# Phase 6: CNN scaling with EZKL

| k | parameters | FP32 test acc | status | circuit rows | logrows | setup s | pk MB | prove s | verify ms | proof KB | peak RSS MB | top-1 agreement | circuit acc (n rows) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 540 | 94.53% | ok | 47713 | 16 | 4.8 | 575 | 3.57 | 45.7 | 134.7 | 1651 | 1.000 | 98.0% (100) |
| 2 | 1106 | 96.69% | ok | 92709 | 17 | 9.0 | 1150 | 6.99 | 77.4 | 134.7 | 2968 | 1.000 | 99.0% (100) |
| 4 | 2346 | 98.11% | ok | 189478 | 18 | 16.9 | 2299 | 13.74 | 148.0 | 134.6 | 6098 | 0.990 | 99.0% (100) |
| 8 | 5258 | 98.43% | ok | 409152 | 19 | 33.2 | 4598 | 27.49 | 304.0 | 134.7 | 11836 | 1.000 | 99.0% (100) |
| 16 | 12810 | 98.77% | ok | 953996 | 20 | 68.8 | 9196 | 57.78 | 597.0 | 134.7 | 23762 | 1.000 | 100.0% (100) |

Largest size proven: k=16. No failure within the sizes tried.

Source run per size:
- k=1: phase6_cnn_scaling-20261106T131353Z
- k=2: phase6_cnn_scaling-20261106T131353Z
- k=4: phase6_cnn_scaling-20261106T131353Z
- k=8: phase6_cnn_scaling-20261106T131353Z
- k=16: phase6_cnn_scaling-20261106T132343Z
