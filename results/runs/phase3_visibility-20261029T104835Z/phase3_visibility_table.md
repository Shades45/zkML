| mode | input | weights | output | verifier can read | circuit rows | setup s | prove s (median) | verify ms (median) | proof KB | pk MB | vk KB | peak RSS MB | max logit err | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_public | public | fixed | public | inputs (45 values); outputs (1) | 282 | 2.2 | 0.89 | 18.5 | 23.7 | 138 | 67 | 278 | 3.78e-04 | 5/5 |
| private_input | private | fixed | public | outputs (1) | 282 | 2.1 | 0.88 | 18.7 | 17.4 | 138 | 67 | 285 | 3.78e-04 | 5/5 |
| hashed_input | hashed/public | fixed | public | hash of inputs; outputs (1) | 1847 | 3.3 | 1.50 | 26.9 | 21.8 | 329 | 80 | 720 | 3.78e-04 | 5/5 |
| private_weights | public | private | public | inputs (45 values); outputs (1) | 282 | 1.7 | 0.95 | 19.4 | 23.7 | 138 | 67 | 282 | 3.78e-04 | 5/5 |
| hashed_weights | public | hashed/public | public | inputs (45 values); hash of weights; outputs (1) | 1888 | 3.4 | 1.45 | 24.6 | 28.2 | 329 | 80 | 654 | 3.78e-04 | 5/5 |
| private_input_hashed_weights | private | hashed/public | public | hash of weights; outputs (1) | 1888 | 3.3 | 1.42 | 24.1 | 21.8 | 329 | 80 | 635 | 3.78e-04 | 5/5 |
| polycommit_weights | public | polycommit | public | inputs (45 values); outputs (1); weight commitment carried in the proof (how to check it: UNVERIFIED) | 282 | 1.5 | 0.88 | 18.3 | 24.5 | 145 | 67 | 293 | 3.78e-04 | 5/5 |
| hashed_output_private_input | private | hashed/public | hashed/public | hash of weights; hash of outputs | 1931 | 4.0 | 1.44 | 25.5 | 21.8 | 329 | 80 | 646 | 3.80e-04 | 5/5 |
