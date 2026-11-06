| mode | input | weights | output | verifier can read | circuit rows | setup s | prove s (median) | verify ms (median) | proof KB | pk MB | vk KB | peak RSS MB | max logit err | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_public | public | fixed | public | inputs (45 values); outputs (1) | 282 | 1.0 | 0.87 | 18.0 | 23.8 | 138 | 67 | 284 | 3.78e-04 | 5/5 |
| private_input | private | fixed | public | outputs (1) | 282 | 1.0 | 0.85 | 17.4 | 17.4 | 138 | 67 | 285 | 3.78e-04 | 5/5 |
| hashed_input | hashed/public | fixed | public | hash of inputs; outputs (1) | 1847 | 3.0 | 1.39 | 24.9 | 21.8 | 329 | 80 | 658 | 3.78e-04 | 5/5 |
| private_weights | public | private | public | inputs (45 values); outputs (1) | 282 | 1.0 | 0.85 | 17.2 | 23.8 | 138 | 67 | 280 | 3.78e-04 | 5/5 |
| hashed_weights | public | hashed/public | public | inputs (45 values); hash of weights; outputs (1) | 1888 | 2.9 | 1.40 | 24.7 | 28.2 | 329 | 80 | 650 | 3.78e-04 | 5/5 |
| private_input_hashed_weights | private | hashed/public | public | hash of weights; outputs (1) | 1888 | 2.8 | 1.39 | 24.3 | 21.8 | 329 | 80 | 645 | 3.78e-04 | 5/5 |
| polycommit_weights | public | polycommit | public | inputs (45 values); outputs (1); weight commitment carried in the proof (how to check it: UNVERIFIED) | 282 | 1.0 | 0.88 | 19.1 | 24.4 | 145 | 67 | 293 | 3.78e-04 | 5/5 |
| hashed_output_private_input | private | hashed/public | hashed/public | hash of weights; hash of outputs | 1931 | 3.6 | 1.40 | 23.5 | 21.8 | 329 | 80 | 642 | 3.80e-04 | 5/5 |
