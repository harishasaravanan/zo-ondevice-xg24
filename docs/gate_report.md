# Simulation gate (UCI HAR, 90-degree z rotation, 5 seeds)
| Version | FP16 | INT8 | Gap | FP16 wins |
| --- | --- | --- | --- | --- |
| V1 | 65.2 | 61.3 | 3.9 | 4/5 |
| V2 | 70.6 | 65.0 | 5.6 | 5/5 |

Decision: narrow pass for V2; V1 kept as comparison.

Limits:
- Simulation only; trained-part activations and INT8 biases kept in float.
- Backbone float with INT8-rounded features.
- Some best settings lie on the search-grid edge.
- PyTorch random generator, not the board PRNG.
- Shift axis chosen using exact-gradient test accuracy on these subjects.
