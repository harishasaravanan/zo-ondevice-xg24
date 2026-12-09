# Related work and novelty statement (draft, first-pass search)

| Source | Relevance |
| --- | --- |
| QScheduler, arXiv 2607.18802 | ZO on STM32N6 INT8 NPU; energy profiling listed as future work |
| Poor Man's Training on MCUs, arXiv 2411.05873 | Quantized ZO training on microcontrollers |
| ElasticZO / ElasticZO-INT8, arXiv 2501.04287 | Integer-only ZO on Raspberry Pi Zero 2 |
| Reduced Precision FP Optimization for ODL on MCUs, arXiv 2305.19167 | FP16 vs FP32 on-device training with energy figures; first-order |
| MDPI systematic review of edge training (2026) | Names energy/convergence-to-target on the same device as an open gap |
| TI C2000 integer on-device training guide | Vendor INT8 training on MCU |

Novelty statement: measured forward passes and energy to a fixed accuracy for ZO adaptation with FP16 vs INT8 weight storage on a Silicon Labs xG24 MVP, with an exact-gradient baseline on the same board.
Not claimed: first quantized ZO, first INT8 ZO, first FP16 on-device training.

Caveats: two searches only; no prior FP16-vs-INT8 ZO energy study found (absence is not proof); read sources before citing.
