# Experiment inventory and execution plan

**Repository state reviewed** — `upgrade` at `ea7e9f0`. See [Section 9](#9-execution-by-iteration) for the staged execution plan.

This document is an inventory of the experiments defined by the current code and YAML. **It is not a results report.** No required study run, real occlusion/explanation study, comparative production benchmark, or final-test evaluation has completed. The distinction between synthetic software tests, tiny real-image pilots, and actual scientific experiments is intentional.

Primary sources:

- Assignment: `assingment.md`.
- Research plan: `plan.md`.
- Required study: `configs/studies/finger_vein.yaml`.
- Optional subdivision study: `configs/studies/finger_vein_subdivision.yaml`.
- Matrix construction and execution: `src/experiments.py`, `scripts/reproduce_results.py`.
- Protocols and metrics: `src/protocols.py`, `src/evaluation.py`, `src/statistics.py`.
- Occlusion and explanations: `src/occlusion.py`, `src/evaluation.py`, `src/explanation_evaluation.py`, `src/explain.py`.
- Resource measurements: `src/benchmark.py`, `scripts/benchmark.py`.

## 1. Research questions

The required study asks:

1. How do two transformer architectures compare with a CNN for finger-vein recognition?
2. How do scratch training and ImageNet initialization compare?
3. How does performance change with 25%, 50%, and 100% of the training people?
4. How do 224 and 288 input resolution affect recognition and resource cost?
5. How does embedding width affect the selected transformer?
6. Do a parameter-matched CNN, blocked/occluded probes, explanation-masking tests, and measured inference cost change the engineering recommendation?

The optional subdivision study asks a separate question: **does refining a small subset of DeiT patches add useful recognition performance relative to its computational and inference overhead?** It is not a fourth backbone and must not delay the required study.

## 2. Models and fixed controls

Required model configurations are under `configs/experiments/`; the matched CNN is under `configs/controls/`.

| Study alias | timm model | Representation | Deployed parameters at d=256 | Role |
|---|---|---|---:|---|
| `deit_tiny` | `deit_tiny_patch16_224.fb_in1k` | DeiT-Tiny, patch 16, CLS representation; native feature width 192 | 5,574,208 | Baseline transformer and subdivision host |
| `shvit_s1` | `shvit_s1.in1k` | Hierarchical single-head/partial-spatial attention; native feature width 320 | 6,091,984 | Second, structurally different transformer |
| `convnext_femto` | `convnext_femto.d1_in1k` | ConvNeXt-Femto CNN; native feature width 384 | 4,932,112 | Stock CNN comparison; scratch or ImageNet |
| `convnext_matched` | Same timm source as `convnext_femto` | Width-adjusted CNN, feature width 416; scratch only | 5,767,420 | Parameter-aware supplemental control |

The parameter counts above were checked by constructing the current scratch models offline and summing their parameters at the baseline embedding width. They describe architecture/configuration, not recognition performance or completed ImageNet weight retrieval.

The common deployed representation is a **256-dimensional, L2-normalized embedding**. The ImageNet classifier is not the deployed recognition head. Larger or smaller widths occur only in the conditional embedding-width study.

### Parameter-aware control

The enabled `matched_control` adds nine runs:

- `convnext_matched`;
- scratch initialization;
- data fractions 0.25, 0.5, and 1.0;
- seeds 42, 67, and 69;
- 224 input resolution and d=256.

The configured gate target is 10% relative parameter mismatch, with a 20% ceiling. At d=256, the matched control differs from SHViT by about 5.3%. The stock CNN/SHViT gate mismatch is about 23.52%, hence the explicit matched control.

**Reporting caution:** the stock CNN remains in the primary 54-run matrix. A plot or table that includes it is not automatically a parameter-matched comparison. Use the nine `matched` control entries together with the corresponding scratch DeiT and SHViT rows, matched by fraction, seed, 224 resolution, and width. There is no global CLI flag that turns every report into a matched-control-only report; filter using the study/setting columns.

### Resolution and tokenization semantics

- DeiT at 224 with patch 16 has a **14×14 = 196** patch grid plus CLS.
- DeiT at 288 with patch 16 has an **18×18 = 324** patch grid plus CLS, after positional resampling.
- SHViT has hierarchical spatial attention; its stages are not a DeiT patch grid.
- ConvNeXt's `patch_size: 4` describes its CNN stem, not a transformer token count.

Consequently, the required 224/288 comparison varies both spatial input information and transformer token count. It does not isolate those two effects. The optional patch-8 overlay can investigate finer DeiT patches at fixed image size, but is not a substitute for completing the required resolution runs.

## 3. Required experiment matrix

### 3.1 Core matrix: 54 runs

The Cartesian product is:

| Axis | Values |
|---|---|
| Backbone | DeiT-Tiny, SHViT-S1, stock ConvNeXt-Femto |
| Initialization | Scratch, ImageNet |
| Training fraction | 0.25, 0.50, 1.00 |
| Random seed | 42, 67, 69 |
| Input size | 224 (fixed for this matrix) |
| Embedding width | 256 (fixed for this matrix) |

Calculation: **3 × 2 × 3 × 3 = 54 runs**.

### 3.2 Resolution study: 9 additional runs

- All three core models.
- ImageNet initialization, full training data.
- Input size **288**, d=256.
- Seeds 42, 67, 69: **3 × 3 = 9 additional runs**.

The existing full-data/ImageNet/224/d=256 runs are the resolution controls. The planner also tags those nine entries `resolution`; that does not create nine more runs.

### 3.3 Conditional embedding-width study: 6 additional runs

The planner first writes the width **rule**, not six runnable width entries. Selection uses the full-data/224/d=256 core baselines for:

- DeiT and SHViT;
- both scratch and ImageNet initialization;
- all three seeds.

The winning `(model, initialization)` pair minimizes **mean macro validation FNMR**, maximizes mean macro validation rank-1 as the secondary criterion, and uses the model alias only as the final deterministic tie-break.

After selection:

1. Reuse the winner's three existing d=256 checkpoints and runs.
2. Train new **d=128** and **d=512** variants for each of those three seeds.
3. Evaluate the resulting 3 × 3 = **9 width-study runs**, of which only **6 are additional training runs**.

The selection file binds the expanded run set to the original plan ID. A partly trained or deadline-stopped run is not sufficient: selection requires completed training and closed-set validation linked to the best checkpoint.

### 3.4 Unique-run accounting

| Planned set | Unique entries |
|---|---:|
| Core matrix | 54 |
| Additional resolution | +9 |
| Additional embedding widths | +6 |
| **Core/resolution/width scientific total** | **69** |
| Enabled matched CNN control | +9 |
| **Fully expanded manifest, including the supplemental control** | **78** |

Before embedding selection, the study has **72 immediately runnable entries**: 54 core, 9 additional resolution, and 9 matched CNN. The six width runs are pending, not silently disabled completed runs.

For progress reporting, **69 required scientific runs** means core/resolution/width. Report the **9 supplemental parameter-matched CNN controls separately**, rather than either double-counting them or treating stock ConvNeXt results as their replacement.

**Current execution: 0/63 core-plus-resolution runs, 0/6 additional width runs, and 0/9 matched-control runs.**

## 4. Data, training, and evaluation shared by the matrix

### 4.1 Data and protocols

The configured source aliases are `finger_vein_database`, `mmcbnu`, `fv_usm`, and `thu`, with the selected THU `FV2` view and NUPT exclusion. Data relocation must not change scientific identities or run IDs.

The current prepared-data summary contains:

| Split | Images | People | Finger identities |
|---|---:|---:|---:|
| Train | 10,459 | 564 | 1,406 |
| Validation | 3,471 | 188 | 468 |
| Test | 3,432 | 187 | 464 |

These are source-manifest totals. The configured source/view filters retain **10,181 train, 3,394 validation, and 3,349 test images** in this snapshot. Protocol construction further excludes ineligible fingers, duplicate pixels, and acquisitions lacking a valid disjoint gallery/probe pairing. Report actual usage and exclusions.

Rules:

- Retain existing **person-disjoint** train/validation/test assignments. Never rerun splitting per model.
- The 25%, 50%, and 100% subsets affect **training people only**, are nested, and are generated with fixed data/subset/sampler seeds. Holdout protocols do not shrink with the training fraction.
- Generate model-independent closed and open protocols once per study configuration; validation comes before any test protocol preparation in the normal workflow.
- Use one eligible gallery acquisition per finger identity and disjoint probe acquisitions. Open-set enrollment selects approximately two-thirds of eligible people; unknown probes belong to unknown people.
- Similarity is cosine similarity of normalized embeddings. Deterministic identity ordering resolves exact rank ties.
- Report metrics per database and as an equally weighted **macro average across databases**.

The default study sets `protocol.validation_calibration_fraction: 0.5` and freezes person-disjoint selection and calibration pools, stratified by database. Checkpoint selection uses the selection pool and thresholds estimated from the calibration pool. The base config uses `null`, so standalone training with a single validation protocol shares selection and calibration data. To match the study in standalone training, pass both frozen protocols explicitly. Validation scores from the selection pool inform model selection and should be interpreted accordingly.

### 4.2 Common training recipe

| Setting | Required-study default |
|---|---|
| Maximum training | 200 epochs; validation every epoch |
| Loss | Classification plus batch-hard triplet loss |
| Triplet margin / weight | 0.2 / 1.0 |
| Optimizer | AdamW, weight decay 0.05 |
| Warmup | 5 epochs |
| Scratch and projection-head LR | 3e-4 |
| Fine-tuned backbone LR | 3e-5 |
| P×K sampling | 16 finger identities × 4 acquisitions |
| Gradient clipping | 1.0 |
| Mixed precision | Enabled, subject to hardware/provider behavior |
| Augmentation | Small training-only rotation, translation, and brightness perturbations; no augmentation for deterministic validation/inference |
| Checkpoint selection | Minimize macro validation FNMR at target FMR; maximize macro validation rank-1 on a tie |
| Test use | No scoring, tuning, or threshold calibration |

A stopped run can be resumed, but a wall-clock stop is not a completed required run. Every planned model/fraction/initialization retains its own full configured epoch schedule and valid checkpoint; do not promote a pilot or an early stopped model into a completed matrix entry.

### 4.3 Calibration and reported metrics

Validation calibrates a threshold **per database**, with a target **FMR of 0.01** and acceptance `score >= threshold`. Calibration uses conservative tie handling and records achieved FMR, false-accept count, impostor-pair count, and finite FMR resolution. FNMR at this operating point is important; it is not interchangeable with EER.

| Output | Meaning |
|---|---|
| FMR, FNMR | Pairwise false-match and false-non-match rates at the calibrated operating point |
| Rank-1, rank-5, CMC | Closed-set identification without applying the acceptance threshold to determine rank |
| DIR | Correctly identified and accepted enrolled probes |
| FPIR | Unknown/open-set probes accepted into the gallery |
| Unknown rejection | `1 - FPIR` where unknown probes exist |
| EER, ROC, DET | Descriptive verification operating characteristics; EER is linearly interpolated where needed |

Closed protocols normally have no unknown probes, so their FPIR is unavailable rather than a meaningful zero. Use the actual clean comparison when interpreting acceptance-aware rank metrics.

The study runner emits immutable raw pair/rank facts, ROC/DET/CMC curves, and **person-cluster bootstrap intervals**: 100 resamples for ordinary validation and 200 for final test, seeded by the run seed. Macro bootstrap replicates give each database equal weight. These intervals resample independent people, not individual correlated pairs.

The standard study reports means/sample standard deviations over three seeds and paired model deltas. They are descriptive: three seeds are weak evidence of robustness, the FMR grid is finite, and there is no automatic multiple-comparison-corrected hypothesis test. Do not convert tiny pilot performance, synthetic study scores, or a zero observed FPIR into a universal security claim.

## 5. Occlusion and explanation experiments

These experiments are selected by `analysis` in the study YAML, **not automatically run for every matrix entry**.

### 5.1 Required-study analysis selection

Both default analysis groups use full training data, 224 resolution, d=256, seeds 42/67/69, and no subdivision selector.

| Initialization | Compared models | Occlusion | Explanation deletion |
|---|---|---:|---:|
| ImageNet | DeiT-Tiny, SHViT-S1, stock ConvNeXt-Femto | 9 runs | 9 runs |
| Scratch | DeiT-Tiny, SHViT-S1, parameter-matched ConvNeXt | 9 runs | — |

The total is **18 occlusion runs and nine explanation-deletion runs**, each evaluated under closed and open protocols. The proposed 25% ImageNet extension in Section 9 uses nine existing core checkpoints.

### 5.2 Rectangular-occlusion grid

`evaluate_occlusion_grid()` defines the complete grid:

| Occlusion type | Rectangles | Requested percentages | Placements per image | Seed |
|---|---:|---|---:|---:|
| `block` | 1 | 10%, 25%, 40%, 60% | 5 | 42 |
| `scattered` | 5 | 10%, 25%, 40%, 60% | 5 | 42 |

Per selected run and protocol, this means **8 severity/type conditions × 5 placements = 40 corrupted-probe evaluations**. The clean protocol is evaluated separately.

Mask semantics are precise:

- Rectangles are reproducible from the seed, placement, and stable sample key.
- Blocks are positioned randomly within resized content tiles; multiple rectangles occupy disjoint tiles.
- Only content-mask pixels are replaced, with zero in **normalized image space**. Preprocessing normalizes the image before `RectangleOcclusion.apply()` masks it.
- The nominal percentage targets resized image area and rounding/geometry can change actual coverage. Achieved `covered_percent` is recorded as mean/min/max; it must not be assumed equal to the request.
- The gallery stays clean, the frozen validation threshold stays unchanged, and only probes are occluded.
- Results include per-database and macro metrics, placement statistics, and deltas versus clean; no threshold retuning is allowed per corruption.

Normal execution always runs all eight conditions. A manual subset may be useful for debugging but is not the complete required occlusion experiment.

### 5.3 Explanation and regional-deletion grid

The fixed primary methods are architecture-dependent:

| Backbone | Primary map |
|---|---|
| DeiT | Last-CLS attention rollout, `deit_cls_rollout`; standalone exports can additionally save the native last-layer CLS grid, but the deletion study uses rollout |
| SHViT | Mean incoming attention, `shvit_mean_incoming_attention`, with unit-mass maps resized/averaged at the finest observed attention resolution |
| ConvNeXt | Positive gradient×input contribution to cosine similarity against the nearest clean gallery embedding, `cosine_gradient_x_input` |

These are different explanation targets and architectures. Do not interpret a similar heat-map appearance as method equivalence, and do not pool them as one universal “attention accuracy.”

For every selected run/protocol, the evaluator:

1. Computes a fixed ranking map on each clean prepared probe.
2. Upsamples that map for ranking valid pixels, but aggregates ranking scores over a **fixed 14×14 grid**.
3. Selects exactly the same valid-pixel count—rounded to 20% of valid content—for each of the three region types:
   - **top-ranked** region;
   - **bottom-ranked** region;
   - **random** region, with **five** seeded repetitions (seed 42).
4. Applies two fills to each mask:
   - **zero** in normalized image space;
   - **blur**, using an 11×11 content-weighted average that excludes letterbox pixels.
5. Re-encodes only the modified probes, retaining the clean gallery and validation threshold.

This produces **2 fills × 3 region summaries = 6 comparable conditions per run/protocol**, with the five raw random repetitions retained behind `random_mean`. The report records coverage, metric changes relative to clean, genuine/impostor pair-score changes, and the fixed-clean-match score change.

The study normally runs the explanation experiment on both clean closed and open validation protocols for the nine selected runs. A visually plausible map alone is not evidence: useful faithfulness should show a distinguishable effect of top versus bottom/random deletion, while retaining appropriate fill and coverage controls. Standalone exports additionally save overlays, original masks, geometry, and native grids for audit.

### 5.4 Expected analysis artifacts

For each selected run, the expected files include:

```text
occlusion-val-closed.json
occlusion-val-open.json
explanations-val-closed.json
explanations-val-open.json
```

Only validation is planned for model/protocol development. Final-test versions may be produced only after the entire final configuration is frozen, using unchanged validation calibration. Individual calls to `src.extraction.extract()` or `src.explain.export_explanations()` are useful for debugging/inspection, but do not replace the complete condition grids across all required seed runs.

## 6. Latency, FLOPs, memory, and robustness observations

### 6.1 Inference benchmark

The benchmark requires a real trained best checkpoint and one fixed image. Defaults are CPU, fp32, 30 warmup iterations, and 200 measured iterations; explicit supported precisions are fp32, bf16, and fp16.

The measured boundaries are separate:

| Measurement | Boundary |
|---|---|
| Preprocessing | Image preparation on the source image |
| Device transfer | Prepared CPU tensor to device/dtype |
| Resident encoding | Batch-one normalized `model.encode()` |
| End-to-end | Preparation + transfer + encoding |
| FLOPs | One batch-one encode, as intercepted by `torch.utils.flop_counter.FlopCounterMode` |
| Memory | Model parameter bytes, process high-water RSS, and device allocator observations where supported |

Do not sum asynchronous or separately measured stages and call the result full wall time. `MACs` are deliberately unavailable; FLOPs are not divided by two to manufacture them. Unregistered/custom operations require scrutiny before treating profiler FLOPs as complete.

Before comparing models, freeze and use the same:

- host/device, CPU thread count, dtype/precision, float32-matmul mode, and software versions;
- source non-test image SHA-256, batch size 1, input size, and preprocessing;
- warmup and measured-iteration counts.

For subdivision benchmarks, the same explicit stable key and prepared content mask feed latency and FLOP calls. Random draws remain inside the measured work. Guided inference must include its base-attention pass; a plain backbone timing is not a fair subdivision timing.

Existing cohort metadata prevents accidental mixing of unlike measurements, but **no real comparative benchmark artifact exists yet**. CPU tests and a synthetic FLOP profiler check are not the assignment's production measurements. Training epoch/validation timing and sampler telemetry exist, but consolidated training-cost/MetaCentrum resource tables still need real cluster measurements.

### 6.2 Operational stress tests, not recognition benchmarks

Before large-scale training, deliberately test:

- CUDA tensor execution and the chosen precision, rather than assuming CPU tests imply AMP correctness;
- scheduled validation, checkpoint publication, wall-clock stopping, restart, and exact resume;
- multiworker data loading and nonzero-worker sampler determinism;
- scratch-storage relocation without changing scientific hashes;
- dynamic 224/288 inputs, attention capture, and bounded extraction memory;
- checkpoint size, decoder/preprocessing throughput, validation time, and actual GPU/host memory use.

A short real-data run or synthetic dry run during this work is operational evidence, not a completed recognition condition.

## 7. Optional and auxiliary experiments

### 7.1 SubViT-inspired DeiT subdivision: 6 additional runs

`configs/studies/finger_vein_subdivision.yaml` extends the required manifest without changing original entries or run IDs. It adds:

| Selector | Initialization/data/input/width | Seeds | New runs |
|---|---|---|---:|
| `random` | ImageNet, full data, 224, d=256 | 42, 67, 69 | 3 |
| `guided` | ImageNet, full data, 224, d=256 | 42, 67, 69 | 3 |

The plain DeiT comparison already exists in the core matrix and must be reused. The optional plan therefore has **78 entries before embedding-width selection**, versus 72 in the required plan; applying the same six additional width runs would make 84, but those width runs are not newly authorized subdivision experiments.

Frozen selector settings:

- Select `K = ceil(10% of eligible base patches)` per image.
- Subdivision factor **2**, hence four refined subpatches per selected parent patch.
- All original base patches remain active; ineligible patches are excluded from refinement, not removed from the base representation.
- Eligibility is `any_content_pixel`; the content mask controls refinement rather than erasing base information.
- Stable per-image keys, selector seed 2026, three inference draws, mean of normalized embeddings followed by L2 normalization.
- Guided training samples a last-layer CLS-attention head; guided inference averages last-layer CLS-to-patch attention over heads.
- Guided inference is an explicit **two-pass** attention-guided fallback. No learned router experiment is present.

Use these group labels and aliases:

- `subdivision_random`, alias `deit_tiny-random-subdivision`;
- `subdivision_guided`, alias `deit_tiny-guided-subdivision`;
- `base_model: deit_tiny`.

The extended ImageNet analysis selects `selector: [none, random, guided]`, yielding 15 runs with both occlusion and explanation deletion. The nine scratch occlusion runs also remain in this preset, giving 24 occlusion runs in total. Report `selector_mode` and summarize each selector mode across its own seeds.

Backbone explanations use the base-token grid. Selected-parent maps, fine-grid selector traces, and guided-head scores are separate diagnostics, not backbone attribution. Claims of efficiency must include real token/allocation/latency/FLOP observations and the complete guided inference path, not merely a configured small K.

**Current execution: 0/6 subdivision runs. Synthetic forward/backward and orchestration tests are the only evidence.**

### 7.2 Other optional overlays and pilots

| Configuration | Planned use | Part of the required matrix? |
|---|---|---|
| `configs/ablations/deit_patch8.yaml` | DeiT patch 8 at fixed input size; at 224 gives 28×28 patches plus CLS | No; no complete study manifest or executed ablation |
| `configs/preprocessing/lee_mask.yaml` | Enable automatic Lee-mask ROI/background suppression through `preprocessing.roi: auto` | No; needs a separately frozen matched protocol/study |
| `configs/preprocessing/no_augmentation.yaml` | Disable training-time augmentation, useful for controls/overfitting | No; the pilot uses it, but the required matrix does not sweep it |
| `configs/data/fv_usm.yaml` | Restrict the training source to FV-USM while preserving its saved splits | No; useful for scoped debugging or a separately justified study |
| `configs/data/quarter.yaml`, `half.yaml`, `full.yaml` | Training-fraction controls also represented in the core matrix | Only through their study-matrix expansion |
| `configs/pilots/overfit.yaml` | Bounded real-data overfit/resume/validation pipeline check | No; explicitly not a model benchmark |
| `configs/future/experiments.yaml` | Lists seeds 42, 67, 69 as planning notes only | No; not runnable by the current planner |
| `configs/runtime/small_extraction.yaml`, tracking configs | Loader/logging operational settings, not architecture hypotheses | No recognition experiment by themselves |

The patch-8 overlay defaults to **scratch**. A separately declared ImageNet variant can load the learned patch-16/224 source strictly and then adapt its projection kernel and positional embeddings, with recorded provenance. A scratch run must not be described as evidence of pretrained patch transfer.

Optional overlays are not automatically valid ablations. Any new comparison must retain the same data splits, protocols, calibration discipline, model-selection rule, seeds, and appropriate resource comparisons. Add it explicitly to a custom study rather than overwriting the frozen required results.

## 8. What has actually been run

### Real artifacts found in the repository workspace

| Item | Actual evidence | Scientific interpretation |
|---|---|---|
| `runs/pilots/overfit-foundation-v1/report.json` | A deliberately tiny real-image FV-USM pilot: 4 training images, 2 classes, one update per epoch for 40 configured epochs; resume/matching smoke; `overfit_passed: true`, best epoch index 39 | A pipeline/overfit check only; validation is capped at two people/database and one probe/identity |
| `checkpoints/overfit-foundation-v1/best.pt` | A best checkpoint belonging to that tiny pilot | Not an eligible 200-epoch study checkpoint |
| Other small preprocessing/manifest pilot snapshots | Bounded pipeline artifacts, including `latest.pt` files | Not a completed architecture/data comparison |
| `runs/protocols/<id>/*.json` | Model-independent validation/test assignments exist | Protocol presence does not mean test scoring has happened; filenames such as `test-closed.json` are protocol inputs |

At the time of inspection there were **zero study `trained.json` completion markers**, zero embedding-selection files, zero real occlusion/explanation study JSON files, zero study latency artifacts, and zero real final-test evaluation results. The tiny pilot explicitly records `test_evaluation_run: false`.

Temporary automated studies exercise training, evaluation, selectors, final-test serialization, and reporting using synthetic fixtures. Their outputs are not real-data scientific results.

### Software verification during this inventory

The offline command:

```bash
HF_HUB_OFFLINE=1 .tools/bin/uv run python -m unittest discover -s tests -v
```

completed **97/97 tests in 38.596 seconds** in the earlier inventory at `f49cec5`. The follow-up audit at `ea7e9f0` ran offline unittest discovery in the local WSL environment and passed **100/100 CPU tests in 35.808 seconds**. The default plan and all four d=256 parameter counts were checked directly.

These tests establish no recognition accuracy, no real CUDA/AMP behavior, no latency comparison, and no scientific conclusion. `/tmp` is not durable experiment storage.

## 9. Execution by iteration

The first complete comparison uses seed 42 across all core settings. Completing the same settings for seeds 67 and 69 gives the three-seed results needed to select the embedding-width baseline. The counts below are completed trainings in the default study.

### Verified P0 results and next submission

MetaCentrum verified CUDA AMP smoke (`25887593.pbs-m1.metacentrum.cz`), all six A40 profiles and a real DeiT epoch-boundary pause/resume in a new process (`25887646.pbs-m1.metacentrum.cz`), and per-run exclusion with shared artifact publication across two PBS nodes (`25887941.pbs-m1.metacentrum.cz`). Each returned exit status 0. The settings, measured times, memory and estimated GPU hours are in the [A40 resource baseline](jobs/README.md#a40-resource-baseline). All 78 formal runs are still pending.

The data and corrected study runner are available in `~/attention-is-all-you-face-lockfix-20261123`. The measured checkpoints and validation protocols remain in `~/attention-is-all-you-face-p0-20261123/runs/profile-20261123T140412Z`. That directory contains `profile-summary.json`, `protocols.json`, and the six `best.pt` checkpoints under `quarter/` and `full288/`.

1. **Run the letterbox audit first.** Use the real-validation subset and the six existing checkpoints. Measure padding by database at 224 and 288, check the masks and DeiT patch counts, and compare normalized-zero fill with a predefined alternative on the same probes. Keep the clean galleries and validation thresholds fixed for the fill sensitivity comparison. The profiling job did not run this audit. A small audit runner is still needed for the paired probe comparison. Run the coverage checks in a CPU allocation and the embedding comparison in a GPU allocation. Record the preprocessing decision before freezing the study. [Letterbox audit](plan.md#p0-verify-letterbox-padding-before-scaling-up-training)
2. **Freeze and submit `plan`.** In the corrected checkout, make a private copy of `configs/studies/finger_vein.yaml`. Add `overrides.runtime.device: cuda:0` and `num_threads: 4`, preserving `overrides.protocol.validation_calibration_fraction: 0.5`. Decide before planning whether to include the 25% occlusion rule. Use a fresh output directory and verify that the default plan has 72 runnable entries and six pending width runs.
3. **Submit the first three formal runs.** Use the study IDs for DeiT, SHViT and stock ConvNeXt at **25% / ImageNet / seed 42 / 224 / d=256**. For each, submit `train`, check `trained.json` and its matching `best.pt`, then submit `evaluate --split val` for the same ID. A paused run resumes with the same ID, output directory, code and configuration. Start with one training job and use at most two concurrent training jobs with distinct run IDs after the first formal run is verified. Use the same frozen validation protocols. [PBS commands](jobs/README.md#first-formal-training-batch)
4. **Complete the study in the order below.** Finish the other 18 seed-42 runs, add 42 runs for seeds 67 and 69, then add nine resolution runs and six width runs. The 12 completed closed-validation candidates drive the width selection. On the retained settings, verify occlusion/deletion outputs and run the controlled latency benchmark. Freeze the final artifacts, run held-out test scoring once and generate the report.

### Training counts

| Iteration | Work | Added trainings | Cumulative |
|---|---|---:|---:|
| 0 | Prepare data, validation protocols, CUDA and PBS. Measure letterbox padding. | 0 | 0 |
| 1 | Run GPU pilots, finish the padding audit and freeze the study recipe | 0 | 0 |
| 2 | Complete the seed-42 core and matched CNN runs | 21 | 21 |
| 3 | Repeat the same settings at seeds 67 and 69 | 42 | 63 |
| 4 | Train the 288-resolution and selected embedding-width variants | 15 | 78 |
| 5 | Audit occlusion, explanations and resource measurements | 0 | 78 |
| 6 | Freeze the study, score held-out test data and generate the report | 0 | 78 |

### Iteration 0 — Data, validation and job setup

- Verify the prepared manifest, eligible views, person separation, and gallery/probe counts and exclusions per database. Generate and inspect the person-disjoint selection and calibration protocols. Check training-subset coverage and sampler exposures.
- Start the [P0 letterbox audit](plan.md#p0-verify-letterbox-padding-before-scaling-up-training). Measure padding by database at 224 and 288, inspect content-mask overlays and count all-padding and boundary patches for DeiT. Verify that occlusion and deletion exclude letterbox pixels.
- Prepare the pinned CUDA environment, pretrained weights and persistent job output. Follow [the MetaCentrum guide](jobs/README.md) and preserve the validation split when adding the CUDA runtime override. The runtime device is fixed at plan time.
- Run the first GPU profiles sequentially. Before parallel jobs use targeted run IDs and verify the shared study lock, per-run exclusion and immutable artifact publication on the target storage with `jobs/check-locks.pbs`. Conflicting jobs exit immediately. The application deadline starts after acquiring the study lock. Gate downstream evaluation on `trained.json` and the matching checkpoint because a wall-time pause can exit successfully.

**Ready for iteration 1 when** the validation protocols are reproducible, the first padding and mask checks are recorded, and the target checkout, weights and job storage are ready.

### Iteration 1 — GPU pilots and preprocessing decision

- Run one CUDA smoke test, then profile **DeiT-Tiny, SHViT-S1 and stock ConvNeXt-Femto** at **25% / ImageNet / seed 42 / 224 / d=256**, using the same validation protocols. Check AMP, learning curves, epoch and validation time, peak memory, and checkpoint time. Stop and resume a real run and verify its history and validation artifacts.
- Profile **100% / 288** before estimating full-matrix cost. On completed validation pilots at 224 and 288, change only the padding fill outside the content mask. Keep the resized content, gallery and thresholds fixed. Compare embedding and score changes, rank-1, DIR and FPIR by database. If padding materially affects the comparison, validate one alternative before freezing preprocessing. Retrain and recalibrate retained runs if the preprocessing policy changes.
- Use [the PBS profile job](jobs/README.md#profile-gpu-training-before-choosing-resources) for the first measurements. It records training, validation and checkpoint times, separately measured CUDA peaks and AMP update counts. Its two-epoch 25% runs and one-epoch 288 runs are diagnostic.
- Use the measurements to settle epoch budget, validation frequency, loader settings and PBS requests. Record the primary comparisons and decide whether to add the 25% occlusion rule before planning. Freeze the final code, runtime, inputs and study configuration. A pilot counts in iteration 2 only if it completes under the official plan with the exact configuration, protocols and checkpoint provenance.

**Ready for iteration 2 when** all three architectures train and validate on GPU, resume is verified, the padding decision is recorded, and the plan reports 72 ready runs plus six pending width runs.

### Iteration 2 — First complete comparison at seed 42

- Complete the three **25% / ImageNet** baselines first. Fill the rest of the **18 core runs** at 224 and d=256 across all three architectures, both initializations and all three data fractions. Add the **three scratch matched ConvNeXt runs**, one per fraction.
- Evaluate completed runs in closed and open validation. Review learning curves, exclusions, exposure counts, and the difference between target and achieved FMR. Use this seed to catch pipeline or reporting issues before repeating the full set. Treat performance differences as preliminary.

**Ready for iteration 3 when** all 21 runs have valid checkpoints, calibration and both validation reports.

### Iteration 3 — Replication at seeds 67 and 69

- Repeat the same settings at seeds **67 and 69**, adding **36 core and six matched CNN runs**. Preserve the data subsets, protocols and trained settings across paired comparisons.
- Review paired seed deltas and per-database variability. Present stock CNN and parameter-matched scratch comparisons separately. Report the number of training people, optimizer updates and image exposures for each data fraction.

**Ready for iteration 4 when** all 54 core and nine matched runs have completed validation. That includes the 12 full-data DeiT/SHViT candidates at 224 and d=256 needed by `select`.

### Iteration 4 — Resolution and embedding width

- **Resolution.** Train the nine **288 / ImageNet / 100% / d=256** runs. Reuse their nine 224 baselines. Interpret the results as the combined effect of input resolution and token count.
- **Embedding width.** Run `select` when all 12 candidates have closed-set validation. Train **d=128 and d=512** for the selected transformer and initialization across three seeds. Reuse its three d=256 baselines. This can start while the 288 runs are still pending because selection uses only the 224 candidates.

**Ready for iteration 5 when** all 78 planned trainings and their closed/open validation are complete, and the selected model and reused baselines are recorded.

### Iteration 5 — Robustness, explanations and cost

- Audit the default **18 occlusion runs and nine explanation-deletion runs** in both protocols. The current evaluator runs these analyses when it evaluates a matching checkpoint, so budget that time during iterations 2–4. Verify the four severities, two patterns, achieved coverage, clean galleries, frozen thresholds and top/bottom/random deletion controls.
- **Recommended extension.** Add the 25% ImageNet occlusion grid at 224 and d=256 for all three architectures and seeds. This uses **nine existing checkpoints**. Compare both absolute performance and drops from clean within each fraction. For orchestration through the study evaluator, add its analysis rule before freezing the official plan in iteration 1.
- **Optional training extension.** Compare **DeiT patch-8 vs. patch-16 at 224** using scratch, 100% data, d=256 and three seeds. The overlay exists and the patch-16 baselines are already in the matrix. This adds **three runs** in a supplementary ablation. Record whether it is included before freezing the final evaluation. Measure recognition, latency, memory and token count.
- Benchmark retained checkpoints on the same hardware, image and precision. Report deployed parameters, extraction latency, memory and training cost. Consider ROI-constrained occlusion after checking finger masks by database, and use a common score attribution method if directly comparing explanation faithfulness. Leave equal-updates controls and SubViT to the remaining budget. Add a separately calibrated FPIR operating point only if the unknown-person and probe counts can support it.

**Ready for iteration 6 when** all retained validation analyses and resource comparisons are complete and the scope of supplementary experiments is fixed.

### Iteration 6 — Final test and reproducible report

- Review completion markers, best-checkpoint hashes, calibration and protocol IDs, raw-score provenance and report warnings. Freeze the run list, primary comparisons, analysis rules and benchmark cohort. If increasing the bootstrap count for final intervals, predeclare it and reproduce the intervals from frozen scores.
- Run the held-out evaluation for the full frozen study. Apply the validation-calibrated thresholds to closed/open test scores and retained perturbations. Report achieved FMR/FNMR, rank-1, DIR/FPIR, per-database and macro results, paired deltas and uncertainty.
- Generate reproducible tables and figures. Check the prediction demo with a fixed checkpoint and calibrated gallery, including the embedding, decision and explanation export. Base the recommendation on measured recognition, robustness and cost.

### Orchestrator commands

`runs/` is private/ignored experiment storage. The study config is frozen on `plan`. Use a private study YAML with the CUDA runtime override from [the PBS guide](jobs/README.md). Use IDs emitted by `plan` to select the current iteration's runs and repeat `--run-id` to select a batch. Evaluate completed runs after checking their completion markers.

```bash
export STUDY=runs/finger-vein-study
export STUDY_CONFIG=runs/meta-study.yaml

python scripts/reproduce_results.py --mode plan \
  --manifest "$STUDY_CONFIG" --output "$STUDY"

# Repeat for the current iteration's run IDs.
python scripts/reproduce_results.py --mode train --output "$STUDY" \
  --run-id RUN_ID --max-wall-hours 20
# Evaluate after the selected training run has completed.
python scripts/reproduce_results.py --mode evaluate --split val --output "$STUDY" \
  --run-id RUN_ID

# After closed-set validation for the 12 selection candidates.
python scripts/reproduce_results.py --mode select --output "$STUDY"

# Repeat train and evaluate for the 288 and new embedding-width IDs.
# Benchmark retained runs under one hardware/image/precision cohort.
python scripts/reproduce_results.py --mode benchmark --output "$STUDY" \
  --image /private/path/to/a/non-test-image.png \
  --device cuda:0 --precision fp32 --warmup 30 --iterations 200

python scripts/reproduce_results.py --mode report --output "$STUDY"
```

Both training PBS wrappers default to `JOB_MAX_WALL_HOURS=20` and request 25 hours from PBS. For every PBS submission, set walltime to the expected elapsed time plus 25%, rounded up to the next second. Use `bash jobs/walltime.sh HH:MM:SS` for overrides. After a pause, resubmit the same run and check completion before evaluation. See the [MetaCentrum runbook](jobs/README.md) for smoke, setup and submission commands.

After **all** validation, selection, occlusion/explanation, comparison, and resource decisions are frozen:

```bash
# Deliberately no --run-id: this covers the full frozen run list.
python scripts/reproduce_results.py --mode evaluate --split test \
  --final-test --output "$STUDY"
```

This gate requires explicit final-test intent, completed frozen selection/validation, and full-run evaluation; immutable/validated artifacts reject provenance mismatches. It cannot by itself prove good research discipline or that a result is scientifically meaningful. Any later change in model choice, calibration, or protocol requires an explicitly new experiment—not quiet overwriting of a test result.

### Study outputs to inspect

Relative to `STUDY`:

```text
study.json                         # Frozen initial plan and analysis selection
inputs.json                        # Manifest, code revision/source and dependency-lock hashes
val-protocols.json                 # Frozen validation assignments
embedding-selection.json          # Validation-only width winner and expanded runs
final-test.json                    # Final manifest, only after explicit authorization
runs/<run_id>/trained.json         # Complete configured training + best-checkpoint hash
runs/<run_id>/calibration.json     # Validation-only per-database thresholds
runs/<run_id>/val-{closed,open}.json
runs/<run_id>/scores/*.pt          # Immutable raw score/rank facts
runs/<run_id>/latency-*.json       # Hardware- and precision-bound measurements
report/runs.csv                    # Completion/status inventory
report/metrics.csv                 # Per-database and macro metrics/intervals
report/summary.csv                 # Seed means/std and completed/planned counts
report/paired-deltas.csv           # Matched setting contrasts
report/occlusion.csv               # Severity/type/placement coverage and clean deltas
report/explanations.csv            # Method/fill/region deletion effect tables
report/latency-summary.csv         # Comparable measurement cohorts
report/provenance.csv              # Checkpoint/protocol/calibration/raw-score identity
report/warnings.json               # Incomplete runs and missing analyses/intervals
```

An existing JSON or image is not automatically a completed experiment: inspect its protocol, checkpoint, planned setting, seed, execution status, and actual data provenance first.
