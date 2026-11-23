# Historical project audit

Reviewed: **2026-11-22**, Git revision `321fe42`, including the uncommitted additions in `plan.md`.

For implementation and execution status on `upgrade`, see [TODO.md](TODO.md).

This assessment distinguishes **software that exists and is tested** from **experiments that have actually been run**. The latter distinction matters: a working training/evaluation pipeline is not yet evidence that the assignment's research questions have been answered.

## Executive summary

- **Core software implementation: roughly 75–80% complete.** Data preparation/loading, person-safe protocols, three model adapters, training/resume, validation calibration, closed/open evaluation, inference, basic occlusion, explanations, latency measurement, and experiment orchestration all exist.
- **Required experiment execution: effectively 0%.** No full run from the planned experiment matrix has completed. Existing checkpoints are small smoke/overfit pilots, not reportable architecture comparisons.
  - **0 / 69** required core, resolution, and embedding-dimension runs completed.
  - **0 / 9** additional matched-CNN runs completed; these are required by the measured parameter gate unless the plan is deliberately changed.
  - **0** final test evaluations, real occlusion studies, explanation-masking studies, or comparative latency artifacts found.
- **If one overall number is needed: approximately half of the complete assignment is done.** This is a qualitative estimate, not a test-coverage metric: much of the engineering exists, but nearly all measured scientific results and conclusions are still missing.
- **The project is not submission-ready yet.** The next bottleneck is running and analyzing experiments, not implementing another backbone.

## Verification performed

The full offline unit/integration suite was run with:

```bash
HF_HUB_OFFLINE=1 .tools/bin/uv run python -m unittest discover -s tests -v
```

Result: **76 tests passed** in 25.9 seconds.

The tests exercise model forwards/gradients at 224/288, resume reproducibility, data and protocol safeguards, calibration, closed/open metrics, enrollment/matching, occlusion, attention/score maps, explanation masking, study automation, reports, preprocessing, and benchmarking. Passing tests establish implementation behavior, not biometric accuracy on the real dataset.

## Assignment requirements

The source assignment is `assingment.md` (the filename is misspelled in the repository).

| Assignment requirement | Current state | What remains |
| --- | --- | --- |
| **1. At least two transformers, one recent, plus a similarly sized CNN** | **Implemented, not experimentally fulfilled.** DeiT-Tiny, SHViT-S1, and ConvNeXt-Femto adapters exist. SHViT is the recent transformer. All return normalized identity embeddings. Deployed parameter counts are measured at d=256: DeiT 5,574,208; SHViT 6,091,984; stock ConvNeXt 4,932,112; custom matched ConvNeXt 5,767,420. | Train and compare them under the required conditions. The stock CNN differs from SHViT by **23.52%**, above the plan's 20% ceiling, so enable and run the matched scratch-only CNN control (currently disabled in `configs/studies/finger_vein.yaml`). |
| **2. Compare at least two tokenization/input variants** | **Configuration support exists; comparison not run.** All models support 224/288 inputs. A scratch-only DeiT patch-8 preset also exists. | Run the 224/288 comparison and analyze whether finer tokenization/resolution helps identity textures. If patch-8 is retained as a comparison, implement and validate the planned pretrained patch-kernel/position adaptation too; the current preset is scratch-only. |
| **3. Compare at least two pretraining strategies and at least three training-set sizes** | **Training and study machinery exists; no full comparison exists.** Scratch and ImageNet initialization, nested 25/50/100% person subsets, three seeds, and validation-selected embedding widths are supported. | Complete 54 core runs, 9 resolution runs, then select the baseline from validation and complete 6 embedding-dimension runs. Report seed mean/std and conclusions; do not use test data for selection. |
| **4. Occlusion: at least four severities and two types** | **Basic mechanism implemented and tested.** `src/occlusion.py` supports one-rectangle blocks and multi-rectangle scattered masks, five seeded placements, valid-content/padding handling, clean galleries, and unchanged calibration thresholds. | Automate the full **10/25/40/60% × block/scattered** matrix in study evaluation, include degradation in reports/plots, and run it for the retained models in closed and open protocols. No real occlusion results currently exist. |
| **5. Closed- and open-set evaluation with validation-only FMR threshold** | **Core protocol and scoring are substantially implemented.** Person-safe frozen protocols, per-database validation thresholds at target FMR=1%, conservative ties, FMR/FNMR, CMC rank-1/rank-5, DIR/FPIR, unknown rejection, deterministic ties, and macro averages exist. Test calibration is rejected and test scoring requires an explicit final phase. | Add ROC/DET, descriptive EER, full CMC reporting, and person-grouped bootstrap intervals. Produce actual validation and final test results for every retained variant. Keep the validation threshold unchanged for clean and occluded test probes. |
| **6. Attention interpretation and independent masking validation** | **Implementation exists; scientific analysis has not been performed.** DeiT CLS/rollout and SHViT hierarchical maps, CNN cosine-score attribution, original-image overlays, top/bottom/random 20% deletion, zero/blur fills, and score/metric changes are implemented and smoke-tested. | Run the analysis on held-out data, generate artifacts/figures, compare high-attention versus bottom/random regions across people/sources, and write the modality-specific interpretation. Attractive heatmaps alone are not independent validation. |
| **7. Evidence-based transformer/CNN recommendation with parameters and latency** | **Partial tooling only.** Parameter gating works. Batch-1 median/p95 embedding latency, separate preprocessing timing, CUDA/MPS synchronization, and hardware metadata are implemented. | Benchmark all retained models under identical conditions. Add consistent compute counts and peak memory (and preserve training cost). Generate accuracy/latency comparisons and write the measured recommendation; currently there is no defensible recommendation. |
| **Additional email requirement: compare embedding vector sizes** | **Automated in the study planner, but not run.** d=128/256/512 is supported, with d=256 baselines reused and the transformer's condition selected using validation results. | Complete validation selection, train six new d=128/512 runs, and analyze accuracy versus embedding width. |
| **Expected program output: embedding, nearest identity/unknown, attention map** | **Implemented.** `scripts/infer.py` supports `encode`, `enroll`, and `match`; calibrated rejection returns an unaccepted match with `identity: null` and retains the nearest identity/score. Explanation artifacts can be exported. | Demonstrate the final trained program on real samples and preserve private explanation outputs outside Git. |
| **Expected script regenerating all documented results** | **Partially implemented.** `scripts/reproduce_results.py` plans/trains/evaluates/selects/benchmarks/reports the main matrix. | It does not yet orchestrate the full occlusion/explanation/extension grids. Reports also lack several required curves/statistics. Final results have not been generated. |

## Status against `plan.md`

| Plan section | Status | Evidence and remaining work |
| --- | --- | --- |
| **1. Scope/repository structure** | **Mostly done** | Modules and CLIs exist for the core. `src/subdivision.py` and `scripts/train_router.py` do not exist, matching the still-missing extension. |
| **2. Shared configuration** | **Done for the core** | Typed validation, resolved YAML, model/data/training/protocol settings, preprocessing identity, and strict unknown-key checks are present. |
| **3. Dataset, transforms, sampler** | **Done for the core** | Existing splits are preserved; group/identity/pixel disjointness is checked; nested person subsets, stable class mappings, P×K sampling, deterministic evaluation, mild training-only augmentation, and real manifest verification are present. |
| **4. Frozen evaluation protocols** | **Mostly done** | Model-independent closed/open assignments and separate validation pools are implemented. Full-size val/test protocol assignment files exist; no test scoring has been performed. Complete persistent embedding-cache provenance is still limited. |
| **5. Backbones and parameter gate** | **Implemented** | Exact timm identifiers, native pooled features, shared projection/normalization head, both resolutions, strict pretrained loading, and measured control are present. The matched control still needs actual training. |
| **6. Loss/training/checkpoints** | **Core done** | CE + batch-hard triplet, AdamW parameter groups, warmup/cosine schedule, clipping, AMP, validation-based best checkpoint, RNG/optimizer/sampler state, exact resume tests, and pilot overfit support are present. PBS wall-clock-aware stopping is not wired into the CLI. |
| **7. Experiment manifest** | **Implemented but unexecuted** | The current study expands to 63 immediately planned runs plus 6 pending dimension variants. The required conditional matched-control grid is disabled. SubViT/router groups are absent. |
| **8. Calibration/scoring/metrics** | **Partial** | Required operating-point logic and main rates work. Missing: ROC/DET, EER, full CMC, person bootstrap intervals, and comprehensive cache/score artifacts. |
| **9. Occlusion** | **Mechanism done; study integration/results missing** | Direct CLI works for one requested severity/rectangle count and five placements. The required multi-severity/type matrix and report generation are absent. |
| **10. Explanations and benchmarks** | **Substantial implementation, incomplete acceptance criteria** | Attention/attribution, independent masking, median/p95 latency are present. Missing: actual study integration/results, attribution/occlusion figures, peak memory, consistent FLOP/MAC counts, and full training-cost comparison. |
| **11. SubViT-inspired subdivision** | **Not implemented** | Config explicitly rejects non-`none` selectors. Random/guided subdivision, token-budget handling, two-pass inference, optional router, and related tests/artifacts remain. |
| **12. CLI and artifact contracts** | **Mostly done for the core** | Main commands are documented and connected. Remaining gaps include complete report types, comprehensive per-run code/dependency/provenance metadata, full caching, and the optional router CLI. |
| **13. Tests/completion checks** | **Good automated foundation; project completion pending** | 76 tests pass, including synthetic end-to-end flows and pilots. The final acceptance condition—every retained variant trained, evaluated on frozen protocols, and reported—has not been met. |
| **14. Handoff summary** | **Outdated/stale** | It lists occlusion, attention/masking, latency, and experiment reports as missing. Their first implementations now exist in `src/occlusion.py`, `src/explain.py`, `src/explanation_evaluation.py`, `src/benchmark.py`, `src/experiments.py`, and `src/reporting.py`. Treat their integration/results gaps above as current, not the claim that the modules are absent. |
| **15. Optional preprocessing/ROI ablations** | **Code largely done; optional experiments not run** | Fixed/automatic LeeMask ROI, fixed intensity changes, autocontrast, shared inference/checkpoint transforms, geometry, and tests exist. Sample inspection and any retained validation-only ablations remain. |
| **16. MetaCentrum deployment/first batch** | **Early/partial** | Generic PBS train/evaluate/study scripts and CUDA setup documentation exist. No profiling results, job IDs/logs, resource measurements, actual three-model first batch, scratch image staging/relocation proof, `jobs/profile.pbs`, wall-time budget controls, or targeted PBS tests were found. Requests remain unmeasured starting values, including 24-hour jobs. |

## What is already concretely done

### Data and protocols

- The prepared manifest contains **17,362 images / 939 people / 2,338 finger identities** across four eligible sources:
  - train: 10,459 images, 564 people, 1,406 identities;
  - validation: 3,471 images, 188 people, 468 identities;
  - test: 3,432 images, 187 people, 464 identities.
- The preparation code excludes alternate views, non-vein inputs, ambiguous mappings, NUPT, and duplicates while preserving person-disjoint existing splits.
- Full-size closed/open validation and test **assignment protocols** have been generated under `runs/protocols/cc7eccf434685e0007d9/`. Generating assignments is not test evaluation; no test metrics were found.

### Training and inference

- Real-manifest loader/resume smoke checkpoints and a bounded overfit/validation pilot exist under `checkpoints/` and `runs/`.
- The overfit pilot reached its tiny real-data training objective and produced limited validation-only smoke metrics. Its own report explicitly labels it a pipeline check, not a recognition benchmark.
- Enrollment, cosine matching, unknown rejection with validation calibration, score/identity metadata, embedding/content-mask geometry, and raw-image explanation export work through CLIs.

### Engineering quality

- The main data, protocol, training, calibration, inference, and reporting behaviors have automated tests.
- The parameter gate has already identified why the custom matched CNN is needed: both transformers are within 10% of that control, while stock SHViT/CNN mismatch exceeds the allowed 20%.
- Private prepared data, runs, checkpoints, and explanations are ignored by Git.

## What still needs to be done, in priority order

### P0 — required to answer and submit the assignment

1. **Freeze the retained comparison plan before tuning final results.** Decide which resolution/tokenization and preprocessing variants are retained, enable `matched_control.enabled: true`, and freeze shared protocols/settings. Do not use existing test assignments to tune anything.
2. **Finish the MetaCentrum operational minimum:** profile the three backbones, measure actual resources/timing, add bounded jobs and safe resume behavior, then run the planned initial 25%/ImageNet/seed-42 baseline jobs. Preserve logs and measured provenance.
3. **Execute the full experiment matrix:** 69 required runs plus 9 matched-control runs. Use validation only for checkpoint selection, hyperparameters, baseline selection for the width study, and any preprocessing choice.
4. **Complete evaluation/report automation:** add the full occlusion grid, explanation validation, and comparable benchmark stages to reproduction; implement ROC/DET/EER/CMC and person-grouped bootstrap uncertainty; generate every documented table/plot from saved artifacts.
5. **Only after freezing completed models and protocols, run final test evaluation.** Apply the unchanged validation thresholds to clean and every occluded condition. Do not retune using achieved test FMR/FNMR.
6. **Write the scientific outputs:** per-database and macro tables, seed variability, actual achieved FMR/FNMR, degradation curves, attention/masking conclusions, embedding-size conclusions, parameter/latency/compute comparison, and a measured recommendation for transformer versus CNN use.

### P1 — required by the full implementation plan

7. **Implement the SubViT-inspired extension:** random and attention-guided K=10%, f=2 subdivision with equal token budgets, padding/mask correctness, saved selection/attention maps, independent masking checks, tests, and extraction timing. Then run its six planned runs and compare against plain DeiT. The optional router can fall back to documented two-pass guided inference if impractical.
8. **Complete reproducibility/provenance:** comprehensive embedding caches, code/dependency revisions for every run, final frozen run/checkpoint manifest, and one-command regeneration of all retained report artifacts.

### P2 — optional or conditional

9. Decide whether to retain the DeiT patch-8 transfer ablation, learned router, additional subdivision grids, and ROI/intensity preprocessing variants. Do not let these optional additions delay the required core results.
10. Refresh `plan.md` section 14 and README status text after the remaining integration work, so they describe actual current gaps rather than already-created modules.

## Practical next milestone

A sensible immediate milestone is **three completed, validation-only baseline comparisons at 25% data (DeiT, SHViT, stock ConvNeXt), plus resource/latency measurements and resume verification**. That will expose training/evaluation problems before committing to the full 78-run conditional matrix. It is a milestone only; it must not be mistaken for completion of the assignment.

## Additional possible issues and improvement ideas

The points below are **audit hypotheses and enhancement ideas**, not claims that all of them are confirmed bugs. The current 76 tests pass. They should be checked before expensive training, with correctness and methodological issues taking priority over optional optimizations.

### Possible issues and risks to audit

1. **Run identity does not fully identify the executable code.** Current study run IDs are derived mainly from resolved configuration, while code-revision and dependency-lock details are not part of every checkpoint/run identity. A code change could therefore leave the same run ID and invite an unintended resume. Bind each run to the Git revision (including dirty-tree diff hash), dependency lock/CUDA environment hash, and timm checkpoint revision; either include those in the ID or reject incompatible resume attempts.
2. **The default shared selection/calibration pool can be optimistic.** It is documented and permitted by the plan, but best-epoch selection and threshold calibration then use the same validation people. For important retained comparisons, use the implemented person-disjoint selection/calibration pools or report a sensitivity check. Keep the final test untouched.
3. **A nominal 1% FMR may have limited empirical resolution.** Threshold calibration correctly enforces achieved validation FMR at or below the target, but finite impostor counts can force achieved FMR well below 1%, sometimes zero. Verification pairs from the same people/acquisitions are correlated. Report the number of independent people, target versus achieved FMR, FMR resolution, and person-grouped intervals; do not present many correlated pairs as equally strong independent evidence.
4. **Sampler eligibility and effective class usage need a real-data audit.** Class mapping is built from selected training rows, while the P×K sampler can exclude singleton fingers and varies effective P/K to fit available acquisitions. Confirm how many classifier classes are actually sampled, log realized P/K distributions, and check that database round-robin scheduling does not give larger databases an unintended optimization advantage. Any change must preserve person safety and a fair shared policy.
5. **Full validation every epoch may dominate training cost.** Validation runs embedding extraction, full probe/gallery similarity matrices, calibration, and macro scoring. Profiling should separate backbone training from validation time. If the interval or protocol budget changes, use the same validation budget across compared runs and preserve the final full validation protocol.
6. **Pair generation and scoring may not scale indefinitely.** Protocols currently materialize all within-database probe/gallery pairs, and evaluation forms a full score matrix. This is acceptable at the present artifact sizes, but larger galleries can sharply increase JSON size and memory. Chunked pair generation/scoring should produce identical metrics and deterministic ties before being adopted.
7. **Explanation maps have limited scope.** SHViT maps describe attention blocks, not every convolutional pathway; DeiT rollout is not a causal explanation; positive gradient-times-input attribution discards negative contributions. Independent deletion controls already help, but conclusions should remain qualified. Validate hook outputs against source-model behavior and consider a second attribution method only after the required masking study works.
8. **ROI fallback can hide data-quality problems.** LeeMask intentionally passes an image through when detection fails. Mixed masked/unmasked inputs could create an unnoticed source-dependent distribution shift. Audit `applied` and `foreground_fraction` per source and visually inspect training-only samples before retaining automatic ROI; record fallback rates rather than relying only on aggregate accuracy.
9. **Absolute paths and environment changes need relocation tests.** Resolved artifacts contain absolute dataset/output paths. Normal jobs can use fresh YAML, but direct checkpoint/config reuse after moving storage or deleting scratch needs explicit testing. Prefer logical relative paths plus content fingerprints wherever absolute paths are not necessary.
10. **The standalone test CLI is easier to invoke prematurely than the study gate.** The study runner freezes a final-test manifest, but direct `evaluate.py --final-test` relies on operator discipline. Consider requiring the same frozen final manifest, or recording an immutable authorization/provenance artifact, for every test-scoring path.
11. **GPU behavior is not proven by the CPU suite.** AMP/scaler resume, CUDA determinism, memory pressure, dynamic input shapes, attention capture, and synchronization need small real-GPU smoke tests. Do this before launching several 200-epoch jobs.
12. **Final conclusions can be overfit to many comparisons.** Architecture, source, initialization, resolution, width, preprocessing, occlusion, and explanation comparisons create many opportunities to highlight a favorable result. Predeclare primary metrics/comparisons, show all retained settings rather than only winners, and use paired per-seed/per-person deltas where possible.

### Improvements to features that already exist

- **Data loading:** make worker count, pinned memory, prefetching, and persistent workers configurable, then verify seeded augmentation and exact resume with workers enabled. Cache only deterministic decoded/preprocessing intermediates by content and preprocessing hashes; still apply random augmentation per epoch.
- **Training visibility:** add a compact per-run summary of actual batch shapes, eligible/excluded fingers per database, validation cost, GPU allocated/reserved memory, throughput, and estimated remaining time. Keep the current `updates` and `image_exposures` logs.
- **Checkpoint/resume robustness:** add fault-injection tests that terminate jobs during/after checkpoint writes and resume after relocating data. Require clean compatibility errors for model/code/dependency changes rather than silently continuing.
- **Artifact safety:** publish galleries, protocol files, histories, and reports atomically and use run/scoped locks where jobs can overlap. Avoid accidental overwrites of manually created galleries and provide a clear `--resume`/`--force-new-output` distinction where appropriate.
- **Evaluation code sharing:** compute one immutable raw-score artifact per model/protocol/seed and derive FMR/FNMR, rank statistics, DIR/FPIR, ROC/DET, EER, and CMC from it. That reduces repeated embedding extraction and ensures all figures use exactly the same scores and threshold.
- **Occlusion/explanation efficiency:** share clean embeddings, fixed maps, and gallery embeddings across severity/type and fill runs. Cache only with checkpoint/protocol/preprocessing/sample-key hashes, and preserve the original fixed explanation map for all deletion conditions.
- **Benchmarking:** retain the current model-resident `encode()` measurement, but add an end-to-end measurement covering image decode, preprocessing, host-to-device transfer, and embedding extraction. Add explicit supported fp32/bf16/fp16 modes and peak memory so deployment cost is not inferred from kernel-only fp32 timing.
- **Inference usability:** add a single demonstration/prediction command that returns the embedding artifact, explicit `decision: "accepted"|"unknown"`, nearest identity/person and score, calibration identity, and explanation paths in one JSON result. Keep `identity: null` compatibility if scripts already consume it.
- **Reporting:** add paired seed deltas between models, confidence intervals, completed/planned-cell indicators, and warnings for missing runs or small samples. Link every table row/figure back to run ID, checkpoint hash, protocol ID, and calibration hash.
- **Study operations:** add a `status` mode listing missing/partial/running/completed phases and the next resumable jobs, plus a machine-readable cost/profile summary. This would make 70+ runs substantially easier to manage than repeatedly inspecting JSON files.
- **Tests:** preserve the fast offline suite and add a separate optional GPU suite, cluster path-relocation tests, cache tampering tests, interruption/resume tests, and hand-computed regression fixtures/person-grouped bootstrap tests.

### Additional experiments worth considering only after the required core

1. **Disentangle token size from token count.** Comparing 224 and 288 changes both image scale and sequence length. A properly validated patch-8 versus patch-16 comparison at fixed resolution would more directly test the fine-texture hypothesis; compare accuracy, latency, memory, and sequence length together.
2. **Add an open-set operating-point supplement.** Pairwise FMR=1% is required, but it does not directly control acceptance of an unknown probe across a whole gallery. If the application prioritizes unknown rejection, add a separately named validation-only maximum-gallery-score/FPIR calibration and report both operating points without replacing the required one.
3. **Test more realistic corruptions.** After the required block/scattered masks, consider sensor-like blur, contrast/exposure degradation, edge/finger-boundary occlusion, or missing regions based on observed acquisition failures. Freeze these variants before final evaluation and keep them separate from the required mask results.
4. **Report compute-matched as well as epoch-matched comparisons.** Current required runs share schedule settings, but equal epochs are not equal wall-clock or image-exposure cost. A secondary budget-matched comparison could make the transformer/CNN recommendation more practical without replacing the main matrix.
5. **Assess source transfer cautiously.** If cross-database deployment matters, an optional leave-one-source-out or train-on-one/test-on-another study would measure domain generalization. It should use a new explicitly designed protocol and must not contaminate the existing within-database frozen evaluation.
6. **Increase confidence for the closest comparisons.** Three seeds satisfy the plan but may not separate small differences reliably. For only the leading transformer/CNN conditions, additional seeds or more validation people may be more informative than adding another architecture.

### Recommended treatment of these ideas

First address **reproducibility identity, validation/calibration interpretation, sampler behavior, GPU/resume checks, and profiling**. Then improve caching, reporting, and runtime where measurements show a bottleneck. Defer extra corruptions, transfer studies, extra seeds, and additional tokenization experiments until the required matrix and conclusions are complete.
