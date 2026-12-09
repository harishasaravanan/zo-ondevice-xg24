# System Architecture Document: Zero-Backprop On-Device Learning on Silicon Labs MVP

Draft 1.0 - 8 December 2026 - Owner: TBD

| Field | Value |
| --- | --- |
| Document ID | ZO-MVP-SAD-001 |
| Status | Design draft. Simulation gate (Sec. 10) and board checks (Sec. 14) pending |
| Platform | xG24 Pro Kit xG24-PK6009A (EFR32MG24, 1536 kB flash, 256 kB RAM) |
| Languages | C on board; Python and PyTorch on PC |
| Team assumption | One person, full-time, 12 weeks including 2 weeks buffer |

All numbers marked as targets or estimates are not measurements.

## 1. Executive summary

A backbone is trained on a PC, quantized to INT8 and frozen. A small trainable part adapts on the board using zeroth-order (ZO) training, which needs only forward passes.

Research question: for ZO on the xG24, how do INT8, FP16 and hybrid weight handling compare in accuracy, forward passes and energy to reach a fixed accuracy target?

Limits of the claim:

- On-board training is not expected to beat PC training in accuracy. Its value is privacy, offline operation and field adaptation.
- For the final layer alone, an exact gradient is cheap, so it is a required baseline.
- The MVP computes internally in FP16 for INT8 inputs too. The comparison is about weight storage, rounding and software path.

## 2. Scope and requirements

**Version 1 (mandatory):** train the final dense layer. **Version 2 (only if gate and schedule allow):** train both dense layers.

**Out of scope:** training from scratch, training convolution layers on the board, large models, wireless features, production firmware.

| ID | Requirement | Acceptance |
| --- | --- | --- |
| R1 | PC simulation of all modes | Gate report per Sec. 10 |
| R2 | Frozen INT8 backbone on board | Features match PC TFLite within 1 LSB on 100 samples, or the difference is explained |
| R3 | Runtime weight changes take effect | Changed RAM weights change MVP output as predicted, INT8 and FP16 |
| R4 | Reproducible perturbations | Same seed gives identical z on PC and board |
| R5 | FP16-native ZO | Loss on a fixed validation set falls over a run |
| R6 | INT8-only and hybrid ZO | Same data, batch order and seeds as R5 |
| R7 | Exact-gradient baseline (final layer) | Gradient matches PyTorch within numerical tolerance |
| R8 | Memory fits | Measured peak RAM and flash reported; RAM at most 200 kB |
| R9 | Energy measured | At least 5 seeds per mode, mean and standard deviation |
| R10 | Failures reported | Runs missing the target are listed as failures with no energy-to-target value |
| R11 | Reproducible repository | A clean clone builds and runs from the README |
| R12 | Live demo (optional) | LCD shows loss and accuracy; mode selectable |

## 3. Problem and approach

Backpropagation needs stored activations and backward kernels. The Silicon Labs tooling reviewed offers inference only. ZO needs forward passes, at the price of noisier gradients and more steps.

| Option | Weakness | Decision |
| --- | --- | --- |
| Train everything from scratch | Slow convergence, low accuracy | Rejected |
| Final layer only | Exact gradient is better | Version 1, as a measured comparison |
| Both dense layers | More steps, more risk | Version 2 |

## 4. System architecturePC xG24 board
Train FP32 model Flash: backbone, initial weights, data
Quantize backbone to INT8 --flash--> Backbone (TFLM + MVP), INT8, frozen
Simulate ZO modes -> 64 features
Analyse logs <--serial-- Trainable part: INT8 or FP16
                                         ZO engine (CPU) + forward pass (MVP)
                                       AEM measures energy; LCD for demo


| Component | Where | Responsibility |
| --- | --- | --- |
| Model training, quantization, export | PC | Weights and test vectors |
| Simulator | PC | Gate and parameter sweeps |
| Backbone inference | Board, MVP | Features |
| ZO engine, loss, update | Board, CPU | Training |
| FP16 forward pass | Board, MVP math library | FP16 and hybrid training |
| Logger and analysis | Board and PC | CSV, tables, plots |

## 5. Dataflow

1. PC trains the full model on the training subjects.
2. PC exports the INT8 backbone, initial weights and normalisation constants.
3. PC applies the shift to data from the held-out subjects and splits it into adaptation, validation and test sets with no shared windows. Windows overlap by 50%, so split by subject or contiguous block, never by random window.
4. Board computes backbone features once per sample, or loads features precomputed by the same INT8 backbone.
5. Board adapts on the adaptation set, stops using the validation set and reports on the test set.

## 6. Dataset and model

**Dataset (proposed):** UCI Human Activity Recognition: 6 activities, 30 subjects, windows of 128 samples. Use the 9 inertial signal channels.

**Shift:** rotate each 3-axis group by 90 degrees, applied to raw values before normalisation.

| Stage | Shape | Trainable on board |
| --- | --- | --- |
| Input | 128 x 9, INT8 | No |
| Small 1D CNN backbone (fixed in week 1) | output 64 features | No |
| Dense 1 + ReLU | 64 -> 32, 2,080 parameters | Version 2 |
| Dense 2 | 32 -> 6, 198 parameters | Version 1 and 2 |

Version 1 trains 198 parameters; Version 2 trains 2,278. Loss is softmax cross-entropy, computed on the CPU in FP32.

Risk: rotation may damage the frozen convolution features so much that dense layers cannot recover. The gate tests this; if so, choose and document a milder shift.

## 7. Subsystem specifications

### 7.1 ZO step

For batch B, perturbation size mu and q random directions z with entries +/-1:

for i in 1..q:
    z = prng(seed, step, i)
    Lp = loss(master + muz, B)
    Lm = loss(master - muz, B)
    c[i] = (Lp - Lm) / (2mu)
g = (1/q) * sum_i c[i] * z(seed, step, i) # regenerate z
v = betav + g
master = master - eta*v


- Perturbed weights are written to a working buffer. The master is never perturbed and restored.
- L+ and L- use the same batch.
- Cost per step: 2 x q x batch size forward passes of the trainable part.
- g is accumulated one weight at a time, so z is never stored.

### 7.2 Perturbation generator

xorshift32 or equivalent, with identical code on PC and board. The state must never be zero. Experiments use a fixed, logged seed list. The demo may take its seed from the hardware TRNG.

### 7.3 Modes

| Mode | Master weights | Perturbation | Forward path | Deployment |
| --- | --- | --- | --- | --- |
| INT8-only | INT8 with fixed scale s | +/-1 integer step (mu = s) | TFLM or INT8 kernel | INT8 |
| FP16-native | FP16 | mu from sweep | MVP math library | FP16 |
| Hybrid | FP16 | mu from sweep | MVP math library | INT8, s = max abs(w) / 127 |

- INT8 updates round to nearest and clip to [-127, 127]. Momentum is FP32. Count updates that round to zero.
- Hybrid shares FP16 training with FP16-native; only conversion and deployment differ. A zero maximum must be handled.
- Diagnostic variant: FP32 master with FP16 forward pass, to isolate update rounding. Report it separately.
- Biases follow each framework's convention and are documented per mode.

### 7.4 Forward-path notes

- FP16 dense layers use sl_math_mvp_matrix_vector_mult_f16, with bias add and ReLU written separately. Align buffers to 4 bytes.
- Check MVP error status after math calls.
- TFLM weights normally sit in read-only memory. Runtime-modified weights must pass R3. Fallback: a hand-written INT8 dense kernel, documented as a change of path.

### 7.5 Exact-gradient baseline

For Dense 2 with input h, logits y and label t: dW = (softmax(y) - onehot(t)) h^T and db = softmax(y) - onehot(t).

### 7.6 Run log (CSV)

run_id, git_commit, platform, mode, version, seed, mu, eta, beta, q, batch, step, forward_passes, train_loss, val_acc, rounded_zero_updates, time_ms

## 8. Memory budget (estimate)

| Item | Version 2 size |
| --- | --- |
| FP16 master weights, 2,278 x 2 B | 4,556 B |
| FP16 working buffer | 4,556 B |
| FP32 momentum, 2,278 x 4 B | 9,112 B |
| 2,000 cached feature vectors x 64 B, in flash | 128,000 B |
| Backbone tensor arena, stack, SDK, LCD buffer | Not yet known; measure in week 3 |

Trainable-part buffers total about 18 kB, excluding activations and gradient scratch. Raw input windows are 1,152 B each in INT8, so 2,000 of them (about 2.3 MB) exceed internal flash.

## 9. Experiment protocol

**Baselines:** no adaptation; PC backpropagation on the same adaptation data; PC float ZO; on-board exact gradient (Version 1).

**Variables:** mode, mu, q, learning rate, version. Batch size is fixed after the gate.

**Fairness:** same backbone, data, shift, batch order, seeds and stopping rule. Tune each mode with the same search budget on validation data only.

**Target:** 95% of the mean final validation accuracy of PC float ZO, fixed before board runs. Declare it reached at the first of two consecutive evaluations at or above it, within a fixed forward-pass limit.

**Metrics:** test accuracy on shifted and original data, forward passes to target, wall-clock time, energy in mJ, peak RAM, flash.

**Energy:** first find the stopping step in a logged run. Replay the same seed for that many steps with LCD, serial output and evaluation off, and measure with AEM. Report total energy and energy above idle baseline. Confirm the replayed final weights match. State whether backbone feature extraction is included.

## 10. Simulation gate (weeks 1-2)

1. Train float model and confirm the shift lowers accuracy by at least 10 points.
2. Adapt with exact gradient, then float ZO.
3. Add FP16 and INT8 storage and rounding.
4. Sweep mu, learning rate and q over at least 5 seeds.

| Result | Decision |
| --- | --- |
| Float ZO fails to improve clearly on no adaptation | Fix model, shift or tuning before continuing |
| FP16 beats INT8 by 5 points or more at equal forward passes | Continue; consider Version 2 |
| Gap under 5 points | Version 1; main comparison becomes ZO against exact gradient |

The thresholds are project choices. The simulator approximates MVP arithmetic, so board results may differ.

## 11. Timeline and milestones

| Week | Work | Milestone and pass condition |
| --- | --- | --- |
| 1 | Literature note, repo, model, board checks | M0: R3 tried, novelty statement drafted |
| 2 | Simulation gate | M1: gate decision recorded |
| 3 | INT8 backbone on board, memory budget | M2: R2 and R3 pass |
| 4-5 | PRNG, FP16 forward, ZO engine, exact gradient | M3: R4, R5, R7 pass |
| 6-7 | INT8-only and hybrid | M4: R6 passes |
| 8-9 | Energy and accuracy runs | M5: R8-R10 pass |
| 10 | Report, demo, README | M6: R11 passes |
| 11-12 | Buffer | Slippage only |

Version 2 is estimated to add 3-5 weeks.

## 12. Deliverables

| ID | Deliverable | Done when |
| --- | --- | --- |
| D1 | Related-work and novelty note | Prior quantized ZO work compared |
| D2 | Simulator and gate report | Curves regenerate from one command |
| D3 | Firmware | All modes run on the board |
| D4 | Data preparation scripts | Splits and shift reproduce exactly |
| D5 | Raw logs and analysis scripts | Every table traces to raw data |
| D6 | Final report | Each requirement marked achieved or not, with evidence |
| D7 | Demo video | Shows a real board run |

## 13. Risks and debugging

| Risk | Mitigation |
| --- | --- |
| INT8 is close to FP16 | Use the gate decision table |
| TFLM cannot use changing weights | Hand-written INT8 kernel |
| Small FP16 updates round away | Log them; run the FP32-master diagnostic |
| ZO too slow or noisy | Raise q or batch, reduce trainable size |
| Cortex-M33 FP16 handling costs more than expected | Profile conversions in week 3 |
| Energy readings vary | Repeat runs, fixed clock and supply setup, radio off |
| Prior work already covers the question | Narrow the claim to what is measured here |
| Schedule slips | Drop demo, then Version 2 |

**Debugging order:** board blinks; backbone matches PC; runtime weight test; PRNG match; one FP16 forward pass; one ZO step matches PC; full run; other modes; energy.

## 14. Open items

| ID | Item | Needed by |
| --- | --- | --- |
| O1 | Board obtained and kit model confirmed | Week 1 |
| O2 | SDK version chosen and pinned; MVP math API checked against it | Week 1 |
| O3 | Runtime weights work with MVP kernels | Week 3 |
| O4 | Cortex-M33 FP16 support and conversion cost confirmed | Week 3 |
| O5 | Literature search completed | Week 1 |
| O6 | Dataset licence and citation checked | Week 1 |
| O7 | Owner and reviewer named | Week 1 |

## 15. Definition of done

- All mandatory requirements (R1-R11) are marked achieved or not achieved with evidence.
- No simulated result is presented as a board result.
- Failed runs are reported.
- A new user can build the project from the repository.

## 16. Start guide

1. Install Simplicity Studio, Python and PyTorch.
2. Initialise the repository with folders docs, sim, data, firmware, tools, results.
3. Build and flash a blink example, then the MVP math demo.
4. Record SDK version, board revision and toolchain in docs/device_checks.md.
5. Start the simulator.

## 17. Sources

- Project handoff document, 7 December 2026.
- QScheduler paper, https://arxiv.org/pdf/2607.18802, as summarised in the handoff.
- Silicon Labs MVP math library, https://docs.silabs.com/gecko-platform/latest/platform-compute-math
- MVP matrix functions, https://docs.silabs.com/gecko-platform/latest/platform-compute-math/math-mvp-matrix
- xG24-PK6009A Pro Kit, https://www.silabs.com/development-tools/wireless/efr32xg24-pro-kit-10-dbm?tab=overview
