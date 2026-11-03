# Phase 5 follow-up: decision flips under quantization

A flip is a test row whose predicted class differs between the FP32 model and the quantized circuit (logit > 0). 'Band' = rows with |FP32 logit| no larger than the variant's largest logit error.

## logreg

| scale | flips | FP32 pos to neg | neg to pos | broken (right to wrong) | fixed (wrong to right) | net accuracy change (pp) | max abs logit err | band rows | flips per band row |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 13 | 13 | 0 | 9 | 4 | -0.031 | 3.42e-02 | 123 | 0.11 |
| 9 | 0 | 0 | 0 | 0 | 0 | +0.000 | 6.65e-03 | 21 | 0.00 |
| 11 | 0 | 0 | 0 | 0 | 0 | +0.000 | 3.11e-03 | 4 | 0.00 |
| 13 | 0 | 0 | 0 | 0 | 0 | +0.000 | 5.25e-04 | 0 | 0.00 |
| 15 | 0 | 0 | 0 | 0 | 0 | +0.000 | 1.11e-04 | 0 | 0.00 |
| 17 | 0 | 0 | 0 | 0 | 0 | +0.000 | 3.72e-05 | 0 | 0.00 |

Scale 7: flips per group (rate = flips / group size)

| group | n | flips | rate |
|---|---|---|---|
| sex=Female | 5421 | 0 | 0.000% |
| sex=Male | 10860 | 13 | 0.120% |
| race=Amer-Indian-Eskimo | 159 | 0 | 0.000% |
| race=Asian-Pac-Islander | 480 | 0 | 0.000% |
| race=Black | 1561 | 1 | 0.064% |
| race=Other | 135 | 0 | 0.000% |
| race=White | 13946 | 12 | 0.086% |

## mlp

| scale | flips | FP32 pos to neg | neg to pos | broken (right to wrong) | fixed (wrong to right) | net accuracy change (pp) | max abs logit err | band rows | flips per band row |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 34 | 13 | 21 | 16 | 18 | +0.012 | 1.56e-01 | 537 | 0.06 |
| 9 | 15 | 14 | 1 | 7 | 8 | +0.006 | 2.27e-02 | 74 | 0.20 |
| 11 | 3 | 3 | 0 | 3 | 0 | -0.018 | 8.34e-03 | 29 | 0.10 |
| 13 | 0 | 0 | 0 | 0 | 0 | +0.000 | 1.47e-03 | 6 | 0.00 |
| 15 | 0 | 0 | 0 | 0 | 0 | +0.000 | 4.02e-04 | 0 | 0.00 |
| 17 | 0 | 0 | 0 | 0 | 0 | +0.000 | 1.09e-04 | 0 | 0.00 |

Scale 7: flips per group (rate = flips / group size)

| group | n | flips | rate |
|---|---|---|---|
| sex=Female | 5421 | 4 | 0.074% |
| sex=Male | 10860 | 30 | 0.276% |
| race=Amer-Indian-Eskimo | 159 | 0 | 0.000% |
| race=Asian-Pac-Islander | 480 | 0 | 0.000% |
| race=Black | 1561 | 2 | 0.128% |
| race=Other | 135 | 0 | 0.000% |
| race=White | 13946 | 32 | 0.229% |

Scale 9: flips per group (rate = flips / group size)

| group | n | flips | rate |
|---|---|---|---|
| sex=Female | 5421 | 0 | 0.000% |
| sex=Male | 10860 | 15 | 0.138% |
| race=Amer-Indian-Eskimo | 159 | 0 | 0.000% |
| race=Asian-Pac-Islander | 480 | 1 | 0.208% |
| race=Black | 1561 | 1 | 0.064% |
| race=Other | 135 | 0 | 0.000% |
| race=White | 13946 | 13 | 0.093% |

Scale 11: flips per group (rate = flips / group size)

| group | n | flips | rate |
|---|---|---|---|
| sex=Female | 5421 | 0 | 0.000% |
| sex=Male | 10860 | 3 | 0.028% |
| race=Amer-Indian-Eskimo | 159 | 0 | 0.000% |
| race=Asian-Pac-Islander | 480 | 0 | 0.000% |
| race=Black | 1561 | 1 | 0.064% |
| race=Other | 135 | 0 | 0.000% |
| race=White | 13946 | 2 | 0.014% |

Notes: a flip can only happen inside the band, so 'flips per band row' shows how many of the rows that COULD flip actually did. Group rates rest on few events; compare them with the group sizes before reading anything into them.
