# Historical project audit

## Current upgrade status

Current evidence follows the `upgrade` implementation, including the local extraction compatibility fix described in `UPGRADE_HANDOFF.md`. The original `321fe42` audit is retained in the historical section below. Its percentages, missing-feature statements, and execution counts describe that original snapshot, **not the current implementation**.

The distinction remains essential: **implemented and tested software is not executed science**.

### Git and verification snapshot

- The bulk upgrade was committed at **`2417989eeae7c3378b8d40586679b770250bed66`** (`feat: plan continuation`). At inspection time, local `upgrade` and `origin/upgrade` pointed there.
- Compared with the original base `321fe42`, that commit covers 40 source/config/script/test/documentation files. It also includes the pre-existing `plan.md` additions.
- A raw-inference mask-contract failure in that commit was corrected locally: ordinary extraction returns `[B,1,H,W]`, while only active-selector paths normalize masks internally to `[B,H,W]`.
- With that correction, focused preprocessing tests passed **7/7**, subdivision tests **12/12**, and the complete offline suite passed **97/97 tests in 34.165 seconds**. See `/tmp/upgrade-full-5.log` on the original machine and reproduce it on any new checkout.
- At latest inspection, `.gitignore`, `current-state.md`, and that extraction fix were staged but not committed. The new handoff and status updates are follow-up changes. **Do not treat bare `2417989` as a green checkout.** `UPGRADE_HANDOFF.md` records how to branch from the corrected published revision.
- `project.md` is a local ignored AI-context prompt. It is not a substitute for the historical audit, current TODO, or human handoff.

### What is implemented and covered by software checks

The upgrade substantially improved the core scientific software:

- **Evaluation/statistics:** reusable raw pair/probe/rank facts; immutable score artifacts; ROC/DET/EER/CMC; achieved-rate/resolution metadata; deterministic person-grouped bootstrap intervals; per-database/macro reports, provenance, and paired-seed deltas.
- **Study orchestration:** the required eight-condition non-clean occlusion grid, explanation-masking analyses, conditional embedding widths, and the matched-control grid are connected to study evaluation/reporting.
- **Test discipline:** explicit final-test authorization and a final manifest bound to the exact checkpoint/protocol are required for standalone and study evaluation. No real final-test scoring has occurred.
- **Resume:** atomic/immutable artifact publication, wall-clock stopping after validation/checkpoint publication, persistent deadlines, stopping records, and `validation_pending` recovery have deterministic synthetic checks.
- **Relocatability/runtime:** dataset relocation preserves scientific identity; Python/package versions and lock hash are bound. Host/GPU observations are environmental. **Git/dirty-tree compatibility is still missing.**
- **Loader/caching:** configurable worker/pinning options, sampler/exposure/exclusion observations, deterministic content-addressed preprocessing/occlusion/explanation caches, source-content validation, defensive copies, immutable entries, and concurrency-safe bounded writes are implemented.
- **Extract/benchmark:** extraction profiling, separate preprocessing/transfer/resident/end-to-end observations, memory/precision metadata, parameter counts, and scoped FLOP counting are implemented. MACs are not guessed by dividing FLOPs by two.
- **Prediction:** the unified `infer.py predict` result includes an embedding row reference, explicit accepted/unknown decision, nearest identity/person/score, calibration identity, and optional explanation paths.
- **Matched comparison:** the existing width-adjusted ConvNeXt control is enabled in the default study. The default planner reports **72 ready runs plus 6 conditional width variants**. The stock ConvNeXt/SHViT parameter mismatch remains 23.52%, which motivates this control; the custom-width control remains scratch-only.
- **Optional tokenization work:** patch-16→patch-8 transfer records strict source loading followed by projection/position adaptation. Random/guided DeiT subdivision, seeded draws, padding masks, stable traces, separate base-grid/selector explanations, bounded benchmarking, and an optional six-run preset are implemented. Omitting the optional preset preserves the original core entries and run IDs.

The subdivision source and tests passed the current CPU checks, including a synthetic end-to-end random-subdivision study. Guided inference is an explicit **two-pass fallback**. There is **no learned one-pass router**, no real subdivision recognition conclusion, and no evidence that subdivision is faster or more accurate than plain DeiT.

For module-by-module details, read `UPGRADE_HANDOFF.md`; for checklist status, read `TODO.md`.

### Assignment coverage now

| Requirement | Software state | Actual scientific completion |
| --- | --- | --- |
| Two transformers, one recent, plus a similar CNN | DeiT-Tiny, SHViT-S1, stock ConvNeXt-Femto, normalized embeddings, and a gated matched-CNN control exist. | Required controlled training and comparison have not run. |
| At least two tokenization/input variants | 224/288 support and optional patch-8/subdivision mechanics are implemented and functionally checked. | No retained real-data tokenization comparison or cost-qualified conclusion exists. |
| Two pretraining strategies and three data sizes | Scratch/ImageNet and nested 25/50/100% person subsets are supported by the study planner. | **0** full core training comparisons. |
| Four severities × two occlusion types | Fixed clean-gallery occlusion, immutable calibration, study integration, and degradation reports exist. | **0** required real occlusion studies. |
| Closed/open evaluation with validation-only fixed-FMR thresholds | Core metrics plus raw scores, curves/EER, achieved rates, person bootstrap uncertainty, and explicit final-test authorization exist. | Frozen assignments exist; no real final-test scoring and no completed required evaluation matrix exist. |
| Explanations and independent masking | DeiT attention/rollout, SHViT hierarchical maps, labeled CNN attribution, source-bound exports, fixed-map top/bottom/random masking, and zero/blur controls exist. | **0** real explanation-masking studies; no causal claim is established. |
| Evidence-based transformer/CNN recommendation | Parameter gating and richer latency/memory/FLOP/precision interfaces exist. | No measured real-hardware architecture conclusion is defensible yet. |
| Embedding-width comparison | d=128/256/512 is planned through validation-selected baseline conditions and baseline reuse. | **0** completed width runs. |
| Embedding, nearest identity/unknown, explanation map | The unified prediction flow and artifact contracts are implemented with focused checks. | A final trained-model demonstration on real data is still needed. |
| Regenerate documented results | Training/evaluation/selection/benchmark/report orchestration exists with synthetic integration checks. | No full real study report has been generated. Study `status` and parts of cluster/provenance automation remain missing. |

### Actual experiment execution remains the bottleneck

- **0/69** required core/resolution/embedding-dimension runs completed.
- **0/9** additional matched-control runs completed.
- **0** required real occlusion or explanation-masking studies.
- **0** optional real subdivision recognition/resource studies.
- **0** comparative production GPU benchmarks.
- **0** real final-test evaluations.

Existing tiny real-data smoke/overfit artifacts are pipeline checks, not biometric benchmarks. Passing synthetic tests does not change any of those execution counts. The project is still not submission-ready, but it is reasonable to begin **bounded validation-only operational verification and baseline training**.

### What remains before a large job array

1. Publish and audit the green extraction fix and handoff on an exact clean commit; record that revision manually because Git/dirty-tree run binding is not yet implemented.
2. Review the narrow subdivision native CLS/position/register/patch-dropping contract and unsupported/prototype paths. Subdivision is optional and must not block core experiments.
3. Prove CUDA/AMP/scaler resume, dynamic shapes/attention capture, actual memory headroom, timing synchronization, and nonzero/multiworker loader behavior on real hardware.
4. Verify PBS interruption and relocation on real jobs. Both training wrappers default to a 20-hour application deadline and a 25-hour PBS allocation. See [the current runbook](jobs/README.md#walltime-for-every-submission).
5. Decide whether complete embedding reuse/chunked score matrices are needed from measured bottlenecks; existing prep/occlusion/explanation caches are not a full embedding-cache solution.
6. Keep validation/test discipline: inspect shared selection/calibration-pool sensitivity, achieved FMR and finite resolution, sampler exclusions/exposure, source pair composition, seed variability, and ROI fallback before interpreting results.
7. Refresh README/jobs documentation and stale `plan.md` §14. The historical audit below is intentionally retained rather than rewritten as current evidence.

## Can something run on MetaCentrum now?

**Yes: a bounded, validation-only profiling/baseline run is the reasonable next step. No: the current evidence does not justify claiming a validated full Matrix/CUDA/PBS deployment, launching a large array, or scoring final test.**

### Prerequisites

- Publish/checkout the corrected commit, not bare `2417989`; keep the worktree clean and record its full hash.
- Put the project and prepared private data on shared storage. Keep checkpoints/runs/results private and persistent. If moving the manifest root, use the existing relocation mechanism and verify source identity rather than changing scientific data identity.
- Build the separate CUDA Python 3.12 environment as described in `jobs/README.md`. The lock-selected local environment is CPU PyTorch. Confirm CUDA can execute on the allocated GPU.
- Have cached public ImageNet weights or permitted access to Hugging Face; a missing checkpoint must fail rather than silently downgrade to scratch. No private image data should be uploaded to a model service.
- Prepare frozen **validation-only** protocols with the model and data overrides used for training. Existing local assignments are not automatically present on MetaCentrum.
- If `--validation` is supplied without a separate `--calibration-protocol`, best-epoch selection and calibration share validation people; record this explicitly. Preserve or design disjoint validation pools when retained comparisons warrant it.

The 16 GB GPU, 4 CPUs and 24 GB host memory are starting requests. Use a short interactive allocation for profiling. Set PBS walltime to the expected duration plus 25%.

```bash
qsub -I \
  -l select=1:ncpus=4:mem=24gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_75:scratch_local=2gb \
  -l walltime="$(bash jobs/walltime.sh 02:00:00)"
```

Inside the allocation, validate the environment and create an isolated runtime override:

```bash
cd "$PBS_O_WORKDIR"
source jobs/common.sh
export JOB_DEVICE=cuda:0 JOB_THREADS=4
job_init
printf 'runtime:\n  device: "cuda:0"\n  num_threads: 4\n  num_workers: 0\n' > "$job_tmp/runtime.yaml"
```

A cheap synthetic CUDA smoke check uses one random-initialized epoch and no real validation/test evaluation:

```bash
.venv-cuda/bin/python -u scripts/train.py \
  --config configs/experiments/deit_tiny.yaml \
  --override "$job_tmp/runtime.yaml" \
  --output checkpoints/meta-cuda-smoke --dry-run
```

The real baseline setup is DeiT, 25% training people, ImageNet (the base preset), seed 42 (the base preset), 224 input, and d=256. Generate its validation protocols on a CPU allocation before training:

```bash
.venv/bin/python scripts/prepare_protocols.py \
  --config configs/experiments/deit_tiny.yaml \
  --override configs/data/quarter.yaml --split val
# Replace ID with the printed directory; do not assume an old ID is present.
protocols=runs/protocols/ID
```

Then run the bounded baseline/profile attempt in the GPU allocation:

```bash
output=checkpoints/deit-meta-quarter-s42
.venv-cuda/bin/python -u scripts/train.py \
  --config configs/experiments/deit_tiny.yaml \
  --override configs/data/quarter.yaml \
  --override "$job_tmp/runtime.yaml" \
  --validation "$protocols/val-closed.json" \
  --output "$output" --max-wall-hours 2
```

Use the verified `$job_python` from `job_init` if a different interpreter is configured. The two-hour application deadline leaves 30 minutes before the PBS limit for setup, validation and checkpoint publication. Inspect the history and stopping record and verify `latest.pt` and `best.pt` before treating the run as complete.

Next, resume explicitly using the same configuration and protocol on a fresh allocation/later continuation:

```bash
# Same initialization/override/runtime setup as above.
.venv-cuda/bin/python -u scripts/train.py \
  --config configs/experiments/deit_tiny.yaml \
  --override configs/data/quarter.yaml \
  --override "$job_tmp/runtime.yaml" \
  --validation "$protocols/val-closed.json" \
  --resume "$output/latest.pt" --output "$output" --max-wall-hours 2
```

A new explicit `--max-wall-hours` extends the operational budget; it does not compress the original 200-epoch LR schedule. Do not change code, dependency versions, seed, data subsets, class/sampler settings, preprocessing, or protocol to make resume happen. Confirm the selected epoch, exposures, sampler state, metrics, stopping reason, and absence of repeated completed work. If compatibility fails, stop and investigate rather than treating it as success.

After at least one genuine `best.pt` exists, measure batch-1 fp32 extraction on a fixed, documented **non-test private image**:

```bash
.venv-cuda/bin/python scripts/benchmark.py \
  --checkpoint "$output/best.pt" \
  --image /absolute/path/to/private/validation-image.png \
  --device cuda:0 --precision fp32 --warmup 10 --iterations 50 \
  --num-threads 4 --output runs/deit-meta-quarter-s42/fp32-batch1.json
```

Keep the same image/conditions for the subsequent identical 25% ImageNet/seed-42 SHViT and stock ConvNeXt baselines. Record the PBS job ID, Git/diff identity, Python/CUDA/package versions, GPU model, data/protocol hashes, stderr/stdout, stopping/resume behavior, and actual host/GPU observations. These profiles are not yet full-run cost estimates. Use the documented validation calibration/open-set commands for validation-only analysis; do not select `--split test` or final-test flags.

### After this first run

1. If CUDA, checkpoint, and bounded resume work, run equivalent bounded DeiT/SHViT/ConvNeXt baselines and compare observed resource needs. A single seed/partial run is not an architecture conclusion.
2. Verify the cooperative stop and resume of a real PBS training job before relying on unattended execution. Keep the 20-hour application default or set an explicit pilot limit with 25% extra PBS walltime.
3. Freeze the study plan with the common protocol and selected baseline rules, then schedule the 69 required runs plus the nine applicable matched controls sequentially with one writer per run.
4. Run real retained-model occlusion/explanation studies and comparable benchmark conditions. Only after all choices are frozen should final test be scored once.
5. Run optional subdivision experiments only after the required comparison and its conclusions are complete. A learned router, wider subdivision grids, and extra corruptions are not prerequisites.

---

# Historical baseline audit — `321fe42` (preserved)

Reviewed: **2026-11-22**, Git revision `321fe42`, including the uncommitted additions in `plan.md`.

For implementation and execution status on `upgrade`, see [TODO.md](TODO.md).

This assessment distinguishes **software that exists and is tested** from **experiments that have actually been run**. The latter distinction matters: a working training/evaluation pipeline is not yet evidence that the assignment's research questions have been answered.

**Historical status only:** statements such as “not implemented,” “currently disabled,” or “76 tests” below refer to the original audit and may now be superseded by the current snapshot above and `UPGRADE_HANDOFF.md`. They are retained to preserve the original assessment and audit trail.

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
