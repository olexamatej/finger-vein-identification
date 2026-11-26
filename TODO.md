# Upgrade TODO

Derived from `assingment.md`, `plan.md`, and `current-state.md`.

Status key — `[ ]` pending, `[x]` complete for the stated scope, `[~]` partial. Software items use focused checks. Experiment items use archived run artifacts and PBS evidence.

## Current checkpoint

- The MetaCentrum study trained all **72 initial configurations and 6 embedding-width variants** for 200 epochs each. All 78 have `best.pt`, `latest.pt` and per-epoch validation history. All 69 training jobs and the embedding-selection job returned exit code 0. [MetaCentrum audit](runs/audit-23-11-2026-.md)
- **78 of 78** archived runs completed standalone closed-set and open-set validation, checkpoint-specific calibration, raw scores, **18 occlusion analyses**, **nine explanation-deletion analyses**, and **final held-out test scoring** on 25 Nov 2026 (`runs/finalne-vysledky/`). [Validation results](docs/vysledky-validacie.md) · [Final test audit](docs/priprava-finalneho-testu.md#overenie-po-dokončení)
- The matched inference benchmark is complete for **36 checkpoints in 12 full-data settings**. One RTX 2080 Ti allocation covered all three seeds with a fixed validation image, FP32 and four CPU threads. [Latency and memory results](docs/benchmark-latencie.md)
- The validation review recomputed 156 exports and verified the integrated report. The final lock covers **78 checkpoints, 78 calibrations, two test protocols and 46 paired comparisons**. DeiT-Tiny uses 512 dimensions as the preferred width and 256 for matched comparisons. [Validation review and lock](docs/porovnania-validacia.md)
- The separate optional `configs/studies/finger_vein_subdivision.yaml` preset adds six DeiT subdivision runs. Short patch-8 and random/guided subdivision variants passed in the GPU smoke matrix. The six full optional runs are pending. [Pilot and profiling results](runs/audit-23-11-2026-.md#piloty)
- Focused study tests passed **3/3**, including default-plan preservation, explicit `none/random/guided` analysis selection, and synthetic subdivision training/evaluation/benchmarking/reporting.
- The preprocessing suite passed **7/7** and the subdivision suite passed **12/12** after the extraction-mask compatibility correction.
- After the post-audit upgrades (Fix 1/Fix 2 ROI, `orientation: horizontal`, mixed-DB batching, `deit_patch8`, `docs/fmr.md`, and `$SCRATCHDIR` PBS staging), **117/117 offline CPU tests pass** in `.venv`. Raw-image extraction returns `[B,1,H,W]` masks and normalizes them internally for active selectors.
- The bulk implementation is commit `2417989`. The ordinary extraction mask fix is commit `f49cec5`.

## 1. Correct evaluation, statistics, and one-source-of-truth reporting

- [x] Export immutable raw verification/search scores bound to checkpoint, protocol, preprocessing, and calibration provenance.
- [x] Add descriptive EER, ROC/DET curves, and complete CMC data without changing the frozen validation operating point.
- [x] Add deterministic person-grouped bootstrap intervals, achieved rates, independent-person/sample counts, and FMR/FNMR resolution metadata.
- [x] Extend reports with ROC/DET/CMC, occlusion degradation, explanation masking, provenance, paired-seed deltas, and missing-run/uncertainty warnings.
- [x] Make study reproduction orchestrate the frozen eight-condition occlusion grid and explanation validation for explicitly selected analysis runs.
- [~] The default study uses person-disjoint selection and calibration pools. The audit records FMR resolution and paired-seed variation for available results. Define the primary comparisons and account for multiple comparisons before drawing final conclusions. [Validation audit](runs/audit-23-11-2026-.md#validacia)
- [~] The 12 completed standalone validations have real ROC, DET, CMC and person-grouped intervals. The audit has validation tables and a training figure from completed runs. Generate the full study report as the remaining evaluations become available.

## 2. Runtime, artifacts, and reproducibility

- [x] Bind studies to the manifest, dependency lock, executable file contents and Git revision, and bind resume to that code and environment. Pin the ImageNet source revisions before planning.
- [~] Add deterministic, content-addressed caches. Prepared-image, occlusion-image, and explanation caches have source/model/contract hashes, defensive copies, immutable entries, concurrency-safe publication, source-missing checks, and bounded writes. A general reusable embedding-cache/score-chunking layer and broader clean-embedding reuse remain outstanding.
- [x] Make protocol/gallery/history/checkpoint publication atomic and protect immutable artifacts such as galleries from accidental overwrite.
- [~] Configurable loader workers, deterministic augmentation per epoch and sample, sampler exposure logs and validation profiling are implemented. Persistent-worker replay is covered on CPU. The formal GPU runs recorded training and validation times and memory, and the audit sums PBS walltime. Comparable throughput and cost measurements across the retained models are pending. [Training audit](runs/audit-23-11-2026-.md#trening)
- [x] Add wall-clock-aware training stops, publication before stopping, pending-validation recovery, persistent deadlines, stopping records, and synthetic fault/deadline tests.
- [x] Preserve scientific identity when datasets/artifacts move, with runtime-only relocation overrides and a synthetic relocation test.
- [ ] Add `reproduce_results.py status` with complete/partial/resumable/running phases and next actions; the current CLI does not expose that mode.
- [x] Require a frozen final-test manifest and explicit authorization for standalone test evaluation as well as study evaluation.
- [x] Exercise CUDA/AMP training, fresh-process epoch-boundary resume, scratch-staged data relocation and concurrent formal training on MetaCentrum. The formal jobs used node-local copies of the prepared data, and nine jobs each trained two configurations concurrently.
- [ ] Verify recovery of an interrupted formal training run across PBS allocations, including resume after scratch and checkpoint artifacts are relocated.

## 3. Explanation, inference, and benchmarking improvements

- [x] Add a single prediction/demo result with an embedding artifact and row reference, explicit accepted/unknown decision, nearest identity/person and score, accepted identity/person compatibility fields, calibration identity, and optional explanation paths.
- [x] Separate resident `model.encode()`, preprocessing, device-transfer, and end-to-end timings; support fp32/bf16/fp16, record memory observations, and count FLOPs with an explicit batch-1 scope. Do not infer MACs by dividing FLOPs by two or describe profiler sums as full wall time.
- [~] Test fixed-map deletion, source binding, cache tampering, defensive copies, and base-grid versus selector-map explanations. Remaining work includes broader real-model/source-hook fidelity checks, real explanation-masking experiments, and cautious interpretation of limited-scope attention/positive-gradient maps.
- [x] Measured the retained models on one GPU and recorded validation accuracy, latency, inference memory, compute counts and observed training cost. Training cost comes from the original heterogeneous training allocations. [Benchmark tables](docs/benchmark-latencie.md)

## 4. Tokenization and optional DeiT extension

- [x] Implement DeiT patch-16-to-patch-8 projection/position adaptation at 224/288. Strictly load the named pretrained source checkpoint before adapting; compare compatible tensor hashes, record source/adapted projection hashes, interpolation methods, and revision/provenance. The scratch-default patch-8 preset records initialization adaptation and must not be called pretrained transfer evidence.
- [x] Implement DeiT random and attention-guided K=10%, f=2 subdivision with retained base tokens, shared modules, positional/spatial metadata, equal token budgets, attention-masked padding, and zeroed invalid query rows.
- [x] Add stable-key seeded inference draws, separate marker-bound selector diagnostics, original-base-grid backbone attention/rollout maps, deterministic embedding aggregation, compact JSON traces, subdivision evaluation, parameter-count support, and extraction benchmark integration.
- [x] Add optional matched random/guided study groups, explicit base-model identity for analysis, separate `analysis.selector` and report `selector_mode` handling, and 224/288 budget/mechanics tests. Omitting the `subdivision` study section preserves the default matrix and IDs.
- [~] Record in config/source that there is no learned one-pass router and that guided inference is the explicit two-pass fallback. Complete the user-facing documentation and final narrow-contract review; do not imply that the router experiment or real inference/recognition study has occurred.
- [ ] Only after the required matrix and conclusions are complete, execute the six optional subdivision runs, validate real selection/attention/masking behavior, compare resource cost and recognition against matched plain DeiT, and decide whether a learned router is worth implementing.

## 5. MetaCentrum operations

- [x] Run PBS smoke, bounded profiling with `jobs/profile.pbs`, DeiT epoch-boundary resume in a fresh process, and cross-node study lock checks on MetaCentrum. [Successful PBS jobs and logs](runs/audit-23-11-2026-.md#uspesne)
- [ ] Add focused PBS-shell/job-injection tests and jobs documentation covering staging, wall-time limits, safe restart, log/artifact collection, and recovery of incomplete or corrupt runs.
- [x] Profile the six ImageNet settings and derive repeat-profile requests from measured GPU, RAM and elapsed time. The completed matrix used 119.0 GPU-hours based on PBS-reported walltime.
- [x] Close the P0 padding audit and freeze the study with aspect-ratio letterbox and padding value 0 after normalization. Geometry and six checkpoint-specific padding probes informed the decision. [Padding audit](runs/audit-23-11-2026-.md#piloty)
- [x] Require PBS requests below 24 hours including headroom. Document the padding probe with checkpoint-specific validation calibration and matching frozen protocol inputs.

## 6. Verification and documentation

- [x] Cover statistics, cache concurrency, relocation, subdivision, the frozen final-test gate and interruption while publishing the best checkpoint in the offline CPU suite.
- [x] CPU end-to-end and local cached-pretrained model checks passed. MetaCentrum exercised FP16/BF16 training, 224 and 288 px inputs, DeiT resume, GPU explanation capture and synchronized CUDA benchmark timing. [Validation](docs/vysledky-validacie.md) · [Benchmark](docs/benchmark-latencie.md)
- [x] Mark the original audit and plan handoff as historical. Document frozen inputs, standalone test authorization, and PBS runtime overrides in README and the jobs guide.
- [~] Keep the DeiT subdivision adapter scoped to its supported topology and verify the full inference and benchmark path on real hardware.

Command for the full CPU suite:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .tools/bin/uv run python -m unittest discover -s tests -v
```

## 7. Real experiments and deliverables

- [x] Profile all three backbones on MetaCentrum at 25% / 224 and 100% / 288, and record measured GPU/RAM/epoch/validation/checkpoint results. [A40 resource baseline](jobs/README.md#a40-resource-baseline)
- [x] Train the initial three 25% ImageNet/seed-42 baselines for 200 epochs with the shared validation protocols and save their histories and checkpoints.
- [x] Enable the conditional matched CNN control in the default study; its plan comparison and configuration are tested.
- [x] Train all **9 matched-control runs** and verify their completed histories and checkpoint hashes.
- [x] Train all **69 required core/resolution/embedding-dimension runs** and verify their completed histories and checkpoint hashes.
- [x] Export calibration, closed-set/open-set validation and raw scores for the 12 width-selection candidates. Select the architecture and initialization for the width ablation. DeiT-Tiny with ImageNet weights was selected.
- [x] Verify the recorded backbone and head learning-rate schedule for every epoch of all 78 formal runs against the frozen settings. [Training audit](runs/audit-23-11-2026-.md#trening)
- [x] Check all 78 learning curves for late-epoch overfitting on validation. Comparing epochs 101–150 with 151–200 found seven runs with decreasing training loss and increasing validation FNMR. Rank-1 also fell in four of those seven. [Overfitting check and learning curves](runs/audit-23-11-2026-.md#overfit)

### Remaining MetaCentrum jobs

Continue the existing frozen study with its saved `best.pt` checkpoints. [Execution order and PBS modes](plan.md#17-remaining-metacentrum-jobs)

- [x] GPU — Exported standalone calibration, closed/open validation and raw scores for the remaining **66 runs**, for **78** complete runs in total. [Validation results](docs/vysledky-validacie.md)
- [x] GPU — Completed the frozen validation analyses for **18 occlusion runs** and **nine explanation-deletion runs** in both protocols. The 12 IDs with existing clean exports reused their saved calibration and scores. [Occlusion and explanation results](docs/vysledky-validacie.md#oklúzie)
- [x] GPU — Benchmarked the retained comparison cohort with matched GPU, precision, CPU threads and validation input. All 36 formal measurements passed their provenance checks. [Benchmark results](docs/benchmark-latencie.md)
- [x] CPU — Completed the integrated validation report, selected the shared references and preferred width, and locked the comparisons, checkpoints, protocols and calibration. [Verified manifests and decisions](docs/porovnania-validacia.md)
- [x] Preflight — Verified all formal inputs and the scratch archive. Rehearsed GPU scoring, restart and report generation with synthetic acquisitions on MetaCentrum. [Final test readiness](docs/priprava-finalneho-testu.md)
- [x] GPU — Final test job `25932510.pbs-m1.metacentrum.cz` completed all **78 runs** with both held-out protocols. [Completion audit](docs/priprava-finalneho-testu.md#overenie-po-dokončení)
- [x] CPU — Report job `25932511.pbs-m1.metacentrum.cz` completed after the test. Verified and collected the aggregate tables and figures. [Completion audit](docs/priprava-finalneho-testu.md#overenie-po-dokončení)

### Pipeline fixes & study upgrades (post-audit)

- [x] Fixed `LeeMask` ROI cropping (`src/lee_mask.py`, `src/preprocessing.py`, `configs/preprocessing/lee_mask.yaml`) to extract an inscribed interior ROI on raw captures only (`only_views: ["raw"]`) with `bright_foreground` polarity and rail trimming, leaving pre-cropped ROI views (`MMCBNU`, `FV-USM`, `THU`) untouched.
- [x] Added canonical horizontal orientation (`preprocessing.orientation: horizontal`) rotating portrait ROIs (`FV-USM`, `THU`) 90° CCW with matching inverse rotation in `save_overlay()`.
- [x] Fixed training dynamics in `configs/base.yaml`, `src/training.py`, `src/data.py`, `src/losses.py`, `src/models.py`: AdamW `no_weight_decay_1d: true`, mixed-database `P×K` batches (`batch_mixing: mixed_databases`) + optional `freeze_backbone_bn`, cosine LR floor (`min_lr_ratio: 0.01`), `triplet_warmup_epochs: 15`, `scratch_drop_path_rate: 0.1`, updated LRs (`backbone_lr: 1e-4`, `shvit_s1 backbone_lr: 2.5e-4`, `head_lr: 5e-4`, `scratch_lr: 8e-4`), **300 epochs**, optional `configs/training/plateau.yaml` and `configs/training/arcface.yaml`, and validation-only `scripts/tune_lr.py` (Optuna / grid).
- [x] Pinned `THU` cross-session direction (`gallery_sessions: {fv_usm: 1st_session, thu: Train}`, `probe_sessions: {fv_usm: 2nd_session, thu: Test}`) in `configs/base.yaml`.
- [x] Added pure tokenization ablation (`deit_patch8` at 224 px, 3 seeds) to `configs/studies/finger_vein.yaml` (75 ready runs + 6 pending embedding-width runs = 81 total).
- [x] Added fused Conv+BN inference benchmarking (`timm.utils.reparameterize_model`) in `src/benchmark.py` and `latency-summary.csv` (fuses all 73 `BatchNorm2d` layers in `SHViT-S1`).
- [x] Added secondary stricter operating point (`extra_target_fmrs: [0.001]` -> `operating-points.csv` / `operating-points-summary.csv`), exact open-set FPIR–DIR curves (`dir_at_fpir_05`, `dir_at_fpir_01`, `fpir-dir-*.png`), cleaned up ROC/DET/CMC report plots, and documented FMR threshold statistical resolution in [`docs/fmr.md`](docs/fmr.md).
- [x] Completed second 4-job MetaCentrum validation pilot: confirmed `SHViT-S1 ImageNet` (`backbone_lr: 0.00025`) jumps to `93.78%` Rank-1 / `5.06%` FNMR / `0.0065` loss (ep80: `94.24%`), confirmed clean horizontal input (`roi: null`, `intensity: none`, `97.43%` Rank-1 / `3.11%` FNMR) beats both untuned `LeeMask` and `local_norm`, reverted `scratch_lr: 0.0008` and mild augmentation (`5°/0.05/0.05/0.0`) after catching the scratch stall at `1e-3 + local_norm`, and added per-epoch validation `EER`, summary `FMR`/`EER` plots, and `operating-points-summary.csv`.
- [x] Added **Fix 1** deskewed LeeMask ROI (`configs/preprocessing/lee_mask_deskewed.yaml`, `src/lee_mask.py`) and **Fix 2** SHA-256-verified offline ROI lookup table (`configs/preprocessing/roi_table.yaml`, `src/roi_table.py`, `scripts/build_roi_table.py` with SlimSAM and Otsu/morph backends + `deskewed_lee` fallback), plus inverse deskew projection in `src/explain.py`.
- [x] Enforced mandatory node-local `$SCRATCHDIR` compute + single exit stage-out + `clean_scratch` in all PBS scripts (`jobs/common.sh`, `jobs/experiments-pair.pbs`, `jobs/experiments.pbs`, `jobs/train.pbs`, `jobs/evaluate.pbs`), documented in [`jobs/README.md`](jobs/README.md) and [`AGENTS.md`](AGENTS.md).
- [~] Pre-ROI 81-run MetaCentrum wave (`runs/studies/finger-vein-2026-final`, audited in `runs/final-2026-control/`) completed **54/75 trainings** and **17/75 full validations** before cancellation (confirming massive scratch gains: `SHViT-S1` scratch 100% hit `96.43%` Rank-1 / `4.02%` FNMR / `2.02%` EER on `s67`; `deit_patch8` dropped to `92.65%` vs `97.66%` patch-16). Preserved as pre-ROI baseline; 0 held-out test runs executed.
- [~] RTX 6000 ROI + scratch validation study (`runs/rtx6000-scratch-roi/`): wave 1 (150 epochs, seed 42) audited `Deskewed LeeMask` (Fix 1) vs `SlimSAM` (Fix 2) vs `None` and selected `Deskewed LeeMask` on validation; 300-epoch wave 2 runs pending.
- [ ] Pull locked `master` (`a2efe85`+) on MetaCentrum and launch full ROI-standardized 81-run study matrix (`300` epochs, full `$SCRATCHDIR` workflow) + matched benchmark (incl. fused SHViT BN) + single final held-out test + report.

### Remaining research decisions and checks

- [x] The preflight measured letterbox coverage and generated overlays. A follow-up used 16 real training images and the resolved settings from all 78 runs to verify whole-image letterboxing and quantify affine border clipping. The final lock records the same preprocessing policy. [Validation lock](docs/porovnania-validacia.md#rozsah-finálneho-testu)
- [~] The audit covers achieved calibration rates, seed variability and observed memory/runtime. Assess selection/calibration pool sensitivity, source/source-pair composition and bottlenecks on matched hardware before final interpretation.
- [ ] If retained, run the six optional random/guided subdivision trainings after the required comparisons.
- [ ] Write measured architecture/tokenization/pretraining/data-size/occlusion/explanation/vector-size conclusions and the transformer-versus-CNN recommendation.

## Deliberately deferred optional research

These ideas from `current-state.md` are not prerequisites for a valid core submission and must not displace the required matrix: extra realistic corruptions, cross-database/domain transfer, compute-matched secondary comparisons, FPIR-specific supplementary calibration, additional seeds for close comparisons, an additional open-set operating point, and a learned token-selection router. Each needs a separately frozen validation-only study design if retained. Patch-8 and random/guided subdivision remain optional ablations, not a fourth backbone or substitutes for required experiments.
