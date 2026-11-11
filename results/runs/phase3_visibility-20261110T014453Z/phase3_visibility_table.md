| mode | input | weights | output | verifier can read | circuit rows | setup s | prove s (median) | verify ms (median) | proof KB | pk MB | vk KB | peak RSS MB | max logit err | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_public | public | fixed | public | inputs (45 values); outputs (1) | 282 | 1.2 | 0.84 | 18.8 | 23.8 | 138 | 67 | 280 | 3.78e-04 | 5/5 |
| private_input | private | fixed | public | outputs (1) | 282 | 1.0 | 0.85 | 17.7 | 17.4 | 138 | 67 | 283 | 3.78e-04 | 5/5 |
| hashed_input | hashed/public | fixed | public | hash of inputs; outputs (1) | 1847 | 2.8 | 1.40 | 27.0 | 21.8 | 329 | 80 | 652 | 3.78e-04 | 5/5 |
| private_weights | public | private | public | inputs (45 values); outputs (1) | 282 | 1.0 | 0.85 | 19.1 | 23.7 | 138 | 67 | 285 | 3.78e-04 | 5/5 |
| hashed_weights | public | hashed/public | public | inputs (45 values); hash of weights; outputs (1) | 1888 | 2.9 | 1.41 | 27.6 | 28.2 | 329 | 80 | 645 | 3.78e-04 | 5/5 |
| private_input_hashed_weights | private | hashed/public | public | hash of weights; outputs (1) | 1888 | 2.9 | 1.46 | 25.8 | 21.9 | 329 | 80 | 656 | 3.78e-04 | 5/5 |
| polycommit_weights | public | polycommit | public | inputs (45 values); outputs (1); weight commitment carried in the proof (how to check it: UNVERIFIED) | 282 | 1.0 | 0.84 | 18.8 | 24.5 | 145 | 67 | 294 | 3.78e-04 | 5/5 |
| hashed_output_private_input | private | hashed/public | hashed/public | hash of weights; hash of outputs | 1931 | 3.7 | 1.40 | 24.3 | 21.8 | 329 | 80 | 655 | 3.80e-04 | 5/5 |
