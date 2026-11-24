# Implementation plan

Implement in this order. Preserve the existing dataset-preparation pipeline and
prepared splits. Keep run artifacts and biometric data in ignored directories.

## P0. Verify letterbox padding before scaling up training

Letterboxing preserves aspect ratio and fills the remaining area with zero in
normalized space. The standard backbones receive the padded image. The content
mask constrains occlusion and deletion, but does not remove padding from the
standard model's input. Padding may affect embeddings or expose differences
between source views. Treat this as a hypothesis to check in the first pilots.

1. **Measure padding on real samples.** For each database at 224 and 288,
   summarize the fraction of padded pixels and inspect representative mask
   overlays, including extreme aspect ratios. For DeiT, count patches made
   entirely of padding and patches that straddle the content boundary.
2. **Check whether the trained models depend on padding.** On the same
   validation probes and completed pilot checkpoints, vary only the fill
   outside the content mask. Keep the resized pixels, their locations, gallery,
   and calibrated thresholds fixed. Compare embedding and cosine-score
   changes, closed-set rank-1, and open-set DIR/FPIR by database. Use the same
   fill variants across backbones and include a 288 pilot before freezing
   preprocessing.
3. **Verify the masks used for analysis.** Exclude letterbox padding from
   occlusion and top/bottom/random deletion. Verify requested versus achieved
   coverage and inspect attention or attribution on padded areas before
   clipping maps for display. Treat a finger foreground mask as a separate
   denominator for any finger-only occlusion experiment.
4. **Freeze the preprocessing decision before the full matrix.** Review the
   per-database pilot results and record the resize, fill, and mask policy
   alongside the resolved config. If padding materially changes rankings or
   robustness, validate one alternative on the same pilot conditions and repeat
   training and calibration for any retained change to the preprocessing.
   Apply the chosen policy to the final test only after it has been frozen.

## 1. Scope and repository structure

- Use Python 3.12, PyTorch, torchvision, timm, and the existing uv environment.
  Update `pyproject.toml`, `uv.lock`, and the requirements export together if
  dependency changes are needed. CPU must support tests and smoke runs; make
  the device configurable for GPU training.
- Train finger-identity embeddings with cross-entropy + batch-hard triplet loss.
  Do not implement ArcFace, pretrained face encoders, or facial alignment.
- Core backbones: DeiT-Tiny, SHViT-S1, ConvNeXt-Femto. Implement SubViT-inspired
  subdivision as a later DeiT ablation, not a fourth independent architecture.
- Defer MAE, synthetic pretraining, additional backbone families, and broader
  subdivision grids. Keep the optional patch-size ablation separately enabled.
- Keep `possible-plan.md` ignored. Keep this implementation plan trackable.

Create modules with these responsibilities; keep CLI scripts thin:

| Files | Responsibilities |
| --- | --- |
| `src/config.py`, `src/experiments.py` | Validated configs, seeds, experiment expansion, run IDs, provenance, resume state. |
| `src/data.py`, `src/protocols.py` | Manifest dataset, transforms, samplers, nested subsets, saved gallery/probe/pair definitions. |
| `src/models.py`, `src/losses.py` | Backbone adapters, embedding/classifier heads, parameter counting, shared loss and miner. |
| `src/training.py` | Optimization, validation selection, checkpoint save/resume, logs. |
| `src/evaluation.py`, `src/occlusion.py` | Embedding caches, calibration, verification/identification metrics, uncertainty, deterministic masks. |
| `src/explain.py`, `src/benchmark.py` | Attention and score attribution, masking validation, extraction timing and memory. |
| `src/subdivision.py` | Random/attention-guided subtokens and optional learned router. |
| `src/reporting.py` | Tables, plots, aggregation from recorded results. |
| `configs/base.yaml`, `configs/experiments/*.yaml` | Shared defaults and explicit experiment overrides. |
| `scripts/*.py`, `tests/*.py` | CLI entry points and protocol/model integration tests. |

## 2. Shared configuration

Implement typed validation for paths, source filters, initialization, input
size, embedding dimension, seed, loss, optimizer, protocol, and selector options.
Persist the fully resolved configuration for every run.

Initial defaults:

```yaml
data:
  root: datasets/prepared
  manifest: datasets/prepared/manifest.csv
  subset_fractions: [0.25, 0.5, 1.0]
  split_seed: 42
  subset_seed: 42
  protocol_seed: 42
  thu_view: FV2
model:
  embedding_dim: 256
  input_size: 224
  initialization: imagenet
training:
  seeds: [42, 43, 44]
  optimizer: adamw
  max_epochs: 200
  warmup_epochs: 5
  head_warmup_epochs: 0
  weight_decay: 0.05
  scratch_lr: 0.0003
  backbone_lr: 0.00003
  head_lr: 0.0003
  gradient_clip_norm: 1.0
  identities_per_batch: 16
  acquisitions_per_identity: 4
  triplet_margin: 0.2
  triplet_weight: 1.0
  mixed_precision: true
protocol:
  target_fmr: 0.01
  enrolled_person_fraction: 0.6666666667
```

Treat optimization defaults as pilot settings. Expose equal-size validation
search spaces per architecture/initialization. Record physical batch size,
gradient accumulation, updates, image exposures, elapsed time, and precision.

## 3. Manifest dataset, transforms, and training sampler

- Read `datasets/prepared/manifest.csv`; its existing columns are:
  `archive, member, database, subject, finger, view, session, identity, group,
  split, path, sha256, pixel_sha256, width, height, mode`.
- Resolve `path` relative to the prepared root. Fail with an actionable error
  if required metadata or files are missing; do not silently prepare or resplit
  data. Check the summary but derive filtered counts from the manifest.
- Keep the existing train/val/test assignment. Assert `group`, `identity`, and
  `pixel_sha256` are disjoint between splits. Use `group` for person grouping
  and `identity` for finger classes; preserve the prepared database namespaces.
- Use the same source/view filter for every model: existing eligible vein
  sources, MMCBNU `ROIs`, FV-USM `extractedvein`, THU `FV2` only. Keep NUPT
  excluded while person mapping is unavailable. Do not mix alternate views
  as independent acquisitions.
- Generate deterministic nested 25/50/100% subsets of training people,
  stratified by database. Retain every eligible finger/acquisition of selected
  people. Share these subsets across all model seeds and configurations.
- Build contiguous training labels from the selected training identities.
  Persist that mapping privately. Never use split-local ImageFolder integers
  to match validation/test identities to training classes.
- Resize while preserving aspect ratio, then symmetrically pad to 224 or 288.
  Return a valid-image content mask and geometry for mapping explanations back
  to the original image. The content mask excludes padding; do not claim it
  is an anatomical vein segmentation.
- Repeat grayscale into three channels. Use the verified checkpoint
  normalization for both scratch and transfer; record it in config/checkpoint.
- Apply mild training-only rotation, translation, brightness, and contrast
  augmentation, initially within 5 degrees / 5% translation. Keep augmentations
  configurable. Validation/test transforms must be deterministic. Disable
  flips, random crops, MixUp, CutMix, erasing, and CLAHE in the core defaults.
- Implement a person-safe P x K finger-identity sampler. Draw each physical
  batch from one database and rotate databases using a fixed recorded policy.
  Target 16 identities x 4 distinct acquisitions. Adapt P/K to available data
  while retaining at least two identities and two acquisitions per identity.
  Do not manufacture a distinct acquisition by duplicating one source image.
- Save filtered counts, exclusions, subset IDs, and sampler settings under
  `runs/`; do not put private identity lists into tracked configs.

## 4. Frozen evaluation protocols

Generate and persist protocols independently inside validation and test, using
stable sample keys and protocol IDs. Share them across models and seeds.

- Closed set: one gallery acquisition per eligible finger identity; probes
  contain different acquisitions of those identities. Require at least two
  eligible acquisitions and record exclusions.
- FV-USM: select gallery from session 1 and probes from session 2. Sources
  without verified session metadata use fixed seeded acquisition selection.
- Open set: enroll approximately two thirds of people per database; keep the
  remaining people unknown. Put all fingers of a person on the same side.
  Only enrolled fingers enter the gallery; probes include known and unknown
  fingers. Require nonempty known/unknown groups.
- Verification: genuine probe/gallery pairs and wrong-finger pairs within the
  same database. Include different fingers of the same person as impostors.
  Define pair selection once, independently of model scores; chunk computation
  if necessary. Do not inflate performance with cross-database impostors.
- Assert no acquisition or identical decoded image is both gallery and probe.
  Validate that unknown identities are absent from the open-set gallery.
- Keep source-specific metrics and a macro average. Save gallery sizes, known/
  unknown counts, acquisition/session policy, and pair counts.
- Support separate validation selection/calibration people when configured.
  If the same validation pool is reused, record that explicitly.
- Training and calibration may read validation protocols, never test metrics.
  Access test performance only through an explicit final-evaluation phase.

## 5. Backbone adapters and parameter gate

Use these exact timm identifiers:

| Internal name | Checkpoint |
| --- | --- |
| `deit_tiny` | `deit_tiny_patch16_224.fb_in1k` |
| `shvit_s1` | `shvit_s1.in1k` |
| `convnext_femto` | `convnext_femto.d1_in1k` |

- `scratch`: instantiate without pretrained weights and initialize all heads.
  `imagenet`: load the named public weights, replace the original classifier,
  initialize the new projection/classifier, and fine-tune the full backbone.
  Do not reuse a full-data vein model for a smaller training subset.
- Use native pooled features: DeiT CLS; native pooled SHViT/ConvNeXt features.
  Verify feature widths/shapes, initially expected as 192/320/384. Do not flatten
  all spatial tokens into an enlarged extra head.
- Define `u = Linear(LayerNorm(backbone_features), d)`,
  `z = normalize(u, p=2, dim=-1)`, and training logits from `Linear(u)` into
  training finger classes. Expose `encode(images) -> z`; training returns
  `u`, `z`, and `logits`. Discard the identity classifier at deployment.
- Support 224 and 288 without changing depth/width. Interpolate DeiT positional
  embeddings through the library-supported path. Record all missing/unexpected
  keys and fail on unintended backbone omissions.
- Before training, measure deployed parameters including normalization and
  projection, excluding the identity classifier. Report training-only counts
  separately. Count routers only when deployed.
- Compute `abs(P_transformer - P_CNN) / P_CNN` for each core transformer.
  Target <=10%; use 20% as the declared ceiling for calling a stock comparison
  matched. Store counts and mismatch values; do not assume stock totals pass.
- If the stock CNN fails the ceiling, retain it as the near-size pretrained
  reference and implement a narrowly width-adjusted scratch-only CNN control.
  Fix its widths from measured counts before training; run the three subset
  sizes. Do not add unused parameters or imply custom-width pretrained weights.
- Record the CNN implementation provenance as a timm Femto variant of ConvNeXt,
  with its timm-trained checkpoint. Measure compute consistently rather than
  mixing paper-reported FLOP/MAC conventions.

## 6. Loss, training, and checkpoint selection

```text
loss = cross_entropy(logits, training_identity)
     + triplet_weight * batch_hard_triplet(z, training_identity)
```

- Use Euclidean distance on normalized embeddings. For each valid anchor,
  choose the farthest same-finger positive and nearest different-finger
  negative; exclude the anchor itself. Start with margin 0.2 and weight 1.
  Skip invalid anchors; return a differentiable zero triplet term if none are
  valid. Never emit NaN for singleton/invalid batches.
- Mine within the physical batch. Gradient accumulation must not be reported
  as a larger mining pool or larger BatchNorm batch.
- Use AdamW, separate transfer backbone/head learning rates, warmup + cosine
  decay, gradient clipping, and device-appropriate mixed precision. Support
  optional frozen-head warmup before unfreezing; count it in the epoch budget.
- Validate using embedding enrollment/matching, not training-class logits.
  Select checkpoints by macro validation FNMR at calibrated 1% validation FMR;
  break ties with higher macro closed-set rank-1. Keep the rule fixed.
- Persist best/latest weights, optimizer/scheduler/scaler state, RNG states,
  sampler/epoch state, class mapping, resolved config, and selection metrics.
  Resume must reproduce the next batch/update for the recorded settings.
- Log selected epoch, convergence history, training time, updates, and exposures.
  Keep validation tuning budgets comparable across architectures/initializations.
- Implement an explicit dry run and a training-only tiny-batch overfit check
  before long experiment runs.

## 7. Experiment manifest

Generate deduplicated configurations and stable run IDs. Separate protocol,
subset, mask, and model-training seeds.

| Group | Configurations before seed replication |
| --- | --- |
| Core: 3 backbones x scratch/imagenet x 25/50/100%, 224 input, d=256 | 18 |
| Resolution: each backbone at 288, imagenet, 100%, d=256; reuse 224 controls | +3 |
| Embedding size: validation-selected full-data 224 transformer condition at d=128/512; reuse d=256 | +2 |
| Required total | 23 configurations / 69 runs at 3 seeds |
| 2026 extension: random/guided subdivision, 224, imagenet, 100%, d=256 | +2 backbone configurations / 6 runs |
| Optional router: train on each frozen guided backbone | +3 router jobs |
| Optional patch-8: DeiT at 224, scratch/imagenet, 100%, d=256 | +2 configurations / 6 runs |
| Conditional matched CNN: scratch-only at 25/50/100%, 224, d=256 | +3 configurations / 9 runs if required |

- Freeze the architecture/initialization selected for the dimension study using
  aggregated validation results before training the dimension variants.
- Keep optional groups disabled in the default core manifest; expose flags to
  include them. Do not automatically enable MAE or synthetic pretraining.
- For optional patch-8 transfer, explicitly resample patch-16 projection
  kernels and positional embeddings, verify loaded tensors, and record the
  adaptation. Train variants separately; do not substitute a test-time resize.
- Freeze the retained experiment/protocol manifest before final test evaluation.
  Resume completed runs rather than silently rerunning or overwriting them.

## 8. Calibration, scoring, and metrics

- Cache embeddings with checkpoint/config, manifest/filter, preprocessing,
  protocol, split, and selector hashes. Reject incompatible caches.
- Match L2-normalized embeddings with cosine similarity. Use stable identities
  for matches and deterministic tie-breaking.
- Calibrate a threshold per extractor and database on validation impostor
  scores for target FMR=0.01. Accept iff `score >= threshold`. Implement ties
  conservatively so achieved validation FMR <= target; handle zero allowable
  false accepts using a boundary above the largest impostor score.
- Serialize thresholds, score convention, target/achieved FMR, comparison counts,
  calibration checkpoint/protocol hashes, and split. Calibration must reject
  test input. Apply the serialized threshold unchanged to clean/occluded test.
- Report verification FMR, FNMR, ROC/DET, descriptive EER, raw counts, and the
  frozen operating point. Never replace its threshold with test EER's threshold.
- Closed set: report CMC, rank-1, and rank-5 when gallery size permits.
- Open set: nearest enrolled identity above threshold, otherwise `unknown`.
  Report correctly identified-and-accepted known-probe rate (DIR/TPIR), unknown
  rejection, and FPIR (unknown probes accepted as any gallery identity).
- Keep pairwise FMR and search FPIR distinct. An optional FPIR-calibrated
  threshold requires a separately named validation-only calibration based on
  maximum-gallery scores; it must not replace the required FMR operating point.
- Report each database and macro aggregates, training-seed mean/std, and
  person-grouped bootstrap intervals. Do not treat correlated pairs as
  independent observations. Record sample counts and empirical FMR resolution.

## 9. Occlusion

- Set the target coverage and rectangle count with `--occlusion-percent` and
  `--occlusion-rectangles` in the evaluation CLI. Each evaluation reports clean
  metrics and five reproducible placements for the requested settings.
- Evaluate clean probes plus block/scattered masks at 10/25/40/60% of valid
  content area. Keep the gallery clean and exclude letterbox padding from area.
- Use one rectangle for a contiguous block and multiple nonoverlapping
  rectangles for scattered coverage. The placement seed and sample key are
  independent of the model tokenizer. Record the measured coverage after rounding.
- Fill masked normalized pixels with zero. Core training has no synthetic
  occlusion. Actual transformer token removal is a separately labeled optional
  experiment, not the common CNN comparison.
- Evaluate rank-1, FMR/FNMR, open-set DIR/FPIR, and degradation from clean using
  the same clean-validation threshold at every severity.

## 10. Explanations and extraction benchmarks

- DeiT: expose CLS-to-patch attention and rollout, excluding special tokens
  from spatial grids. Disable fused attention only as required for capture.
- SHViT: expose hierarchical attention grids and a documented spatial
  aggregation; do not reuse a CLS-token implementation.
- Add attribution to probe/gallery cosine similarity. Use similarity-conditioned
  feature attribution for the CNN; label it as attribution, not raw attention.
- Save native grids, original-image overlays, content masks, score targets,
  and mapping geometry. Keep source images and explanations private.
- Independently mask the top 20% of content area, bottom 20%, and repeated
  random equal-area regions, using the original fixed map for selection.
  Include at least two replacement styles. Measure genuine/impostor score
  changes, FNMR, and rank-1 across people/sources.
- For subdivision, save router/selection and backbone-attention maps separately.
  Held-out identity decisions and masking controls must validate explanations;
  reproducing router training targets is not independent validation.
- Benchmark batch-1 extraction with warmup, accelerator synchronization, fixed
  precision/device/threads/resolution. Report median/p95 latency, peak memory,
  deployed parameters, consistent compute counts, and training cost.
- Include every token-selection pass in extraction latency. Exclude optional
  explanation rendering and gallery search; time preprocessing separately.

## 11. 2026 extension: SubViT-inspired subdivision

Implement after the required core. Use configuration prefix
`deit_tiny_subdivision`. Reference construction/training details in
https://arxiv.org/html/2607.09086v2, sections 3.2-3.3.

- Start at full training data, 224 input, ImageNet initialization, d=256, and
  the same three seeds as the core. Reuse plain DeiT as no-subdivision control.
- Keep all base tokens. Select K=10% of eligible content patches, with fixed
  rounding, padding exclusions, and subdivision factor f=2.
- Enlarge each selected patch by f, split it into f x f subpatches of the
  original projection input size, apply shared patch-projection weights, and
  append tokens with position-aware embeddings. Preserve spatial metadata.
- Train separate random- and attention-guided subdivision copies from the
  same pretrained initialization, with matched additional token counts,
  data, augmentations, losses, and backbone-update/tuning budgets.
- Random mode: uniform eligible-patch selection during training; seeded
  per-image selection and repeated draws during evaluation.
- Guided mode: obtain base-grid attention, select regions, then embed the
  augmented sequence. Define a deterministic inference aggregation, initially
  mean CLS attention over last-layer heads, and record its policy. Training
  may sample attention heads as in the referenced method.
- Handle different selected-token counts by bucketing equal-length samples or
  padding with an attention mask. Padded sequence tokens must not influence
  attention or pooling. Preserve equal added-token counts for each paired
  random/guided input.
- Preserve the two-pass guided implementation as the working fallback.
- Optional router: freeze the guided backbone/projection; derive supervision
  from training-only feature degradation; adapt router width/grid to DeiT-Tiny.
  Follow map/ranking/top-K distillation from the reference. Start with 30 epochs,
  AdamW, lr=1e-4; expose coefficients and temperature.
- Compare attention selection and router selection on the same frozen backbone.
  Save separate calibration and inference metadata for each selector. Report
  router training separately and include deployed router parameters.
- If the router is unstable or impractical, retain two-pass guided inference
  with accurate latency. Do not block core completion or claim one-pass speed.
- Expansion to another K, training subset, or initialization is optional and
  must be configured before final test evaluation.

## 12. CLI and artifact contracts

Create these entry points:

| Script | Required behavior |
| --- | --- |
| `scripts/prepare_protocols.py --config PATH` | Validate/filter the prepared manifest; save subsets, protocols, and dataset audit. |
| `scripts/inspect_models.py --config PATH` | Report shapes, checkpoint compatibility, deployed/training parameter counts, and mismatch gate. |
| `scripts/train.py --config PATH [--resume PATH] [--dry-run]` | Train or validate a configuration; select using validation only. |
| `scripts/evaluate.py --mode calibrate --split val ...` | Write immutable, extractor-specific calibration artifacts. Reject test calibration. |
| `scripts/evaluate.py --mode evaluate --split val\|test ...` | Apply saved protocols/thresholds; emit metrics, scores, occlusion and explanation results. |
| `scripts/enroll.py --checkpoint PATH --protocol PATH ...` | Build a gallery embedding cache with stable identity/person metadata and provenance. |
| `scripts/infer.py --image PATH --checkpoint PATH --gallery PATH --calibration PATH --database NAME ...` | Return embedding, nearest identity/person and score or unknown, plus explanation artifact paths. |
| `scripts/train_router.py --config PATH --teacher PATH` | Run the optional frozen-teacher router stage. |
| `scripts/reproduce_results.py --manifest PATH --mode plan\|train\|evaluate\|plots` | Expand/resume explicit experiment phases or regenerate reports from existing records. |

- Keep protocols, subset IDs, identity lists, metrics, scores, plots, embeddings,
  and explanations under `runs/` or `outputs/`; checkpoints under `checkpoints/`.
- Store code revision, dependency-lock hash, manifest/filter/subset/protocol IDs,
  exact checkpoint revision, resolved config, seeds, selected epoch, calibration,
  device/precision, durations, and completion status with every run.
- Reject gallery/calibration/model mismatches. Inference must not use the
  training classifier for enrolling new fingers. Report finger identity and
  associated person metadata without implying cross-finger vein equivalence.
- Separate report regeneration from training. Generate architecture, data-size,
  initialization, resolution, vector-size, and subdivision tables; ROC/DET,
  CMC, occlusion, attribution-masking, and accuracy/latency figures. Distinguish
  scratch matched controls from released pretrained references.
- Update README with setup, GPU-build selection, data/protocol commands, smoke
  runs, training/resume, enrollment/inference, final evaluation, and reports.

## 13. Tests and completion checks

- Test person/finger/pixel disjointness, nested subsets, stable labels, protocol
  reproducibility, gallery/probe separation, unknown-person exclusion, and
  cross-session selection with synthetic metadata fixtures.
- Test hard-triplet positive/negative selection, anchor exclusion, invalid
  anchors, finite gradients, and training-only classifier exclusion from counts.
- Test threshold ties and empty/insufficient score handling, validation-only
  calibration, frozen thresholds under occlusion, FMR versus FPIR, and correct
  closed/open-set decisions using hand-computable score fixtures.
- Test deterministic mask reuse, realized fractions, padding exclusion,
  resolution mapping, and matched random/guided token budgets.
- Smoke-test each random-initialized backbone at 224/288, unit-length embeddings,
  head/backbone gradients, attention hooks, and similarity attribution. Keep
  tests offline; test public-weight loading separately when weights are present.
- Run a small synthetic end-to-end dataset through protocol generation,
  training/resume, calibration, enrollment, inference, evaluation, and report
  regeneration. Mark fixture metrics as synthetic; do not claim real accuracy.
- Run existing preparation tests unchanged. When real data are available,
  verify loading and a training-only overfit/pilot before the experiment matrix.
- Completion: core CLIs work together; loss and preprocessing are shared;
  parameter mismatches are recorded/handled; calibration never uses test;
  all retained variants have frozen-protocol evaluation and reports; the 2026
  random/guided extension works, with a documented router outcome or fallback.

## 14. Historical handoff summary

This records the pre-upgrade snapshot. See [TODO.md](TODO.md) for current status.

The training/data/protocol foundation is implemented. Complete these evaluation
and automation features alongside the first baseline training runs:

| Missing feature | Purpose | Integration point |
| --- | --- | --- |
| Occlusion: block/scattered, 10/25/40/60% | Compare robustness using clean galleries and unchanged validation thresholds. | Add `src/occlusion.py`; connect `src/evaluation.py` / `scripts/evaluate.py`; configure masks in YAML. |
| Attention maps and independent masking checks | Explain identity decisions and compare high-attention regions with low/random regions. | Add `src/explain.py`; connect model hooks, cosine-score attribution, inference output and evaluation. |
| Embedding extraction latency | Support the accuracy/compute recommendation required by the assignment. | Extend `src/benchmark.py` using shared extraction, warmup, synchronization, batch 1, median/p95 and recorded hardware. |
| Experiment matrix and reproducible reports | Expand model/initialization/subset/resolution/dimension/seed combinations and regenerate results. | Add `src/experiments.py`, `src/reporting.py` and `scripts/reproduce_results.py`; store axes once in YAML and reuse saved metrics/checkpoints. |

Sections 7-10 and 12 describe the intended behavior. Keep additions small;
retain working baseline checkpoints and keep test scoring for the final phase.

## 15. Optional finger ROI and image-preprocessing ablations

- Basic grayscale conversion, three-channel repetition, letterboxing,
  normalization and mild training-only brightness/contrast augmentation already
  exist. Add optional deterministic variants in the shared preprocessing.
- Inspect training samples first. MMCBNU ROIs, FV-USM extracted-vein images and
  THU FV2 already use selected views; further finger/background cropping is a
  candidate to evaluate, not a mandatory second crop for every source.
- If useful, add configurable finger ROI extraction and grayscale intensity /
  contrast processing (for example gamma or contrast enhancement). Keep the
  existing pipeline as the baseline and compare retained variants separately.
  Choose methods/settings on training/validation only.
- Implement in `src/preprocessing.py`, before final resize/normalization.
  `src/data.py`, `src/extraction.py` and raw-image inference must share the same
  deterministic processing. Keep random augmentation training-only.
- Expose options in preprocessing YAML and config validation. Save them in the
  checkpoint and `preprocessing_id`; preserve crop coordinates, content masks
  and original-image geometry for attention overlays and occlusion.
- Preserve prepared images, manifest identities, acquisition hashes and splits.
  Train retained preprocessing variants separately; do not silently change the
  input contract of baseline checkpoints. Tokenization/patch size belongs to
  the model configuration, independently of finger cropping.

## 16. MetaCentrum PBS deployment and first training batch

The P0 smoke, six resource profiles, epoch-boundary resume and cross-node
lock verification have completed, along with the padding audit, the study
freeze and the first three formal runs. All 78 formal trainings have since
finished. This section records the initial deployment procedure. See
[the remaining MetaCentrum jobs](#17-remaining-metacentrum-jobs) for the
current execution plan. [MetaCentrum audit](runs/audit-23-11-2026-.md)

- Connect to `xsajko01@skirit.metacentrum.cz`. Discover persistent storage, quota,
  modules and PBS limits. Use the frontend for staging/job management and PBS
  compute jobs for profiling/training.
- Transfer the current local repository by rsync or archive + scp; record its
  revision/relevant local changes. Do not assume origin contains local commits.
  Exclude `.venv`, `.tools`, caches and `.env`. Transfer prepared private data
  separately with manifest/summary and verify completeness; preserve splits.
- Add a reproducible CUDA environment while keeping local CPU setup functional.
  Current PyTorch sources are CPU-only. Pin compatible versions, verify CUDA on
  an allocated GPU, cache backbone weights once and prevent later uv commands
  from reinstalling CPU wheels.
- Add MetaCentrum YAML overrides for CUDA, CPU threads, extraction batch and
  storage. Separate operational job limits from experiment settings. Initially
  use AMP, P=16, K=4 and extraction batch 16; finalize from measurements.
- Create small `jobs/profile.pbs`, `jobs/train.pbs` and a submit/resume helper.
  Profile all three models including backward, validation and checkpoint writes.
  Initial profiling estimate: 1 GPU with minimum 8 GB VRAM, 4 CPUs, 8 GB RAM,
  5 GB local scratch and 30 minutes. Verify these estimates rather than treating
  them as measured needs; check current queue routing and resource syntax.
- Measure GPU allocated/reserved peaks, actual GPU/RAM use and epoch/validation
  time. Select resources with roughly 20-30% headroom. Reduce extraction batch
  first for validation OOM; keep training P/K comparable across models. Avoid
  requesting large GPUs without measured need.
- Prefer measured 2-4-hour allocations when appropriate; every job must stay
  strictly below 24 hours, including 25% PBS headroom. Use
  `jobs/walltime.sh` for allocation overrides and split longer work into
  resumable jobs. Use epoch/time-budget controls in the existing trainer
  for stopping between epochs, with time reserved for validation/saving. Keep
  total `max_epochs` and LR schedule unchanged across continuation jobs.
- Stage image reads to `$SCRATCHDIR`; save checkpoints/results persistently
  each epoch. Allow runtime data-path relocation while checking unchanged
  manifest/protocol fingerprints. Verify resume and later evaluation after
  scratch disappears: checkpoints must not require manual path edits. Clean
  scratch after necessary results are safe; do not rely on a final signal trap
  to copy the only checkpoint.
- After profiling succeeds, actually submit three ImageNet fine-tuning runs:
  DeiT-Tiny, SHViT-S1 and ConvNeXt-Femto; 25% training people, 224 input, d=256,
  seed 42 and shared frozen validation protocols. Use full validation protocols,
  not pilot caps. Allow at most two training jobs concurrently and one writer
  per run. Resume unfinished runs from `latest.pt`.
- Submit with `qsub`, monitor progress and report job IDs, queued/running/paused/
  complete states, remote paths, resource measurements and submit/resume commands.
  Calibrate/evaluate completed runs on validation only. Defer the full matrix
  and final test scoring.
- Retain logs, resolved YAML, code/dependency revisions, GPU/driver information,
  selected epochs and completion state. Add targeted checks for job budgets,
  resume and path relocation; document the workflow in README. Use existing
  training code and a few PBS scripts; no new framework/custom scheduler.

Follow current [GPU rules](https://docs.metacentrum.cz/en/docs/computing/gpu-comput/gpu-job),
[queue routing](https://docs.metacentrum.cz/en/docs/computing/resources/queues),
[scratch/signal handling](https://docs.metacentrum.cz/en/docs/computing/jobs/trap-command)
and [uv CUDA setup](https://docs.astral.sh/uv/guides/integration/pytorch/)
when implementing this deployment milestone.

## 17. Remaining MetaCentrum jobs

Continue the existing frozen study at
`~/attention-is-all-you-face-study.SJzjaE/runs/studies/finger-vein`.
All required training is complete. The evaluation and benchmark phases below
use the saved `best.pt` checkpoints.

1. **GPU — Complete validation and the scheduled analyses.** Run
   `JOB_MODE=evaluate,JOB_SPLIT=val` with `JOB_RUN_ID` for each run that needs
   output. The 66 missing clean validation exports cover 42 core, nine matched
   CNN, nine resolution and six embedding-width runs. Each needs
   checkpoint-specific calibration, closed/open metrics and raw scores.
   The frozen analysis rules also require occlusion for 18 runs and
   explanation-deletion for nine of those runs, in both protocols. Six of the
   66 clean-export runs also need occlusion, and three of those six need
   explanation-deletion. The other 12 already have clean exports. Run the same
   validation mode on those 12 IDs to add occlusion and, for six of them,
   explanation-deletion. The evaluator verifies and reuses their saved clean
   outputs and thresholds. With one ID per job, this is 78 targeted
   validation submissions in total.
2. **GPU — Benchmark the retained comparison cohort.** Run
   `JOB_MODE=benchmark` with the retained run IDs and a fixed non-test image.
   Keep hardware, precision, CPU threads, warmup and measured iterations
   consistent, preferably in one allocation. Record deployed parameters,
   FLOPs, resident and end-to-end latency, and peak memory. Choose the run IDs
   on validation and record the cohort before submitting this phase.
3. **CPU — Generate and review the validation report.** Run `JOB_MODE=report`
   after the GPU phases. Check coverage and provenance, compare FNMR,
   rank-1, DIR and FPIR across seeds, then freeze the final comparisons,
   embedding-width decision, checkpoints, protocols and validation-calibrated
   thresholds.
4. **GPU — Score the held-out test split.** After the freeze, run
   `JOB_MODE=evaluate,JOB_SPLIT=test,JOB_FINAL_TEST=1` for the full frozen list
   of 78 runs. Omit `JOB_RUN_ID`. This phase records the final-test manifest
   and scores both protocols plus the frozen analysis rules using the saved
   validation thresholds. Size the allocation from the measured validation
   and analysis times. If interrupted, continue the same frozen invocation
   with the existing result files.
5. **CPU — Regenerate the final report and collect artifacts.** Run
   `JOB_MODE=report` again after test scoring. Download the new metrics, raw
   scores, benchmark and analysis outputs, PBS logs and report to the local
   archive.

Reporting can also run locally from the downloaded study artifacts.

Use the frozen source checkout, environment and validation protocols for these
jobs. If staging data to scratch, pass a valid `JOB_DATA_ROOT` with the
unchanged prepared manifest. Measure clean validation, occlusion and explanation
deletion on representative run IDs from the queue before assigning walltime to
the remaining jobs. Use the project's below-24-hour PBS walltime limit and
leave the configured headroom. [Study job commands](jobs/README.md#run-a-study)

The six full random/guided subdivision trainings belong to the optional study.
Schedule them only if retained after the required comparisons. The separate
PBS recovery check in TODO can use a pilot allocation to verify resume across
allocations and relocated scratch. [Remaining verification](TODO.md#2-runtime-artifacts-and-reproducibility)
