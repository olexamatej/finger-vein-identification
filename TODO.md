# Upgrade TODO

Derived from `assingment.md`, `plan.md`, and `current-state.md`. Work is on branch `upgrade`.

Status key: `[ ]` pending, `[x]` implemented with focused automated checks, `[~]` partial or still requiring broader/operational verification. `[x]` does **not** mean that a real experiment, GPU/cluster run, or scientific conclusion has completed. External execution tasks remain unchecked until genuine artifacts exist; no metrics or results will be invented.

## Current checkpoint

- The default study has **72 ready runs and 6 conditional width variants**; the matched CNN control is enabled and its configuration is tested. An explicitly separate optional preset, `configs/studies/finger_vein_subdivision.yaml`, adds six DeiT subdivision runs while preserving the original core entries and run IDs.
- Focused study tests passed **3/3**, including default-plan preservation, explicit `none/random/guided` analysis selection, and synthetic subdivision training/evaluation/benchmarking/reporting.
- The preprocessing suite passed **7/7** and the subdivision suite passed **12/12** after the extraction-mask compatibility correction.
- After the audit fixes, **100/100 tests passed** in a CPU environment built from `uv.lock` with the DeiT weights cached. Raw-image extraction returns `[B,1,H,W]` masks and normalizes them internally for active selectors.
- The bulk implementation is commit `2417989`. The ordinary extraction mask fix is commit `f49cec5`.
- There are **no completed full required experiment runs, real occlusion/explanation study results, comparative real-GPU benchmarks, or real final-test scores**. Synthetic tests and tiny-data pipeline checks are not biometric-performance evidence.

## 1. Correct evaluation, statistics, and one-source-of-truth reporting

- [x] Export immutable raw verification/search scores bound to checkpoint, protocol, preprocessing, and calibration provenance.
- [x] Add descriptive EER, ROC/DET curves, and complete CMC data without changing the frozen validation operating point.
- [x] Add deterministic person-grouped bootstrap intervals, achieved rates, independent-person/sample counts, and FMR/FNMR resolution metadata.
- [x] Extend reports with ROC/DET/CMC, occlusion degradation, explanation masking, provenance, paired-seed deltas, and missing-run/uncertainty warnings.
- [x] Make study reproduction orchestrate the frozen eight-condition occlusion grid and explanation validation for explicitly selected analysis runs.
- [~] The default studies use person-disjoint selection and calibration pools. Document finite-FMR resolution, multiple comparisons and the primary comparisons before drawing real conclusions.
- [ ] Generate all reported curves, intervals, tables, and figures from actual completed runs; current fixtures validate software, not scientific conclusions.

## 2. Runtime, artifacts, and reproducibility

- [x] Bind studies to the manifest, dependency lock, executable file contents and Git revision, and bind resume to that code and environment. Pin the ImageNet source revisions before planning.
- [~] Add deterministic, content-addressed caches. Prepared-image, occlusion-image, and explanation caches have source/model/contract hashes, defensive copies, immutable entries, concurrency-safe publication, source-missing checks, and bounded writes. A general reusable embedding-cache/score-chunking layer and broader clean-embedding reuse remain outstanding.
- [x] Make protocol/gallery/history/checkpoint publication atomic and protect immutable artifacts such as galleries from accidental overwrite.
- [~] Configurable loader workers, deterministic augmentation per epoch and sample, sampler exposure logs and validation profiling are implemented. Persistent-worker replay is covered on CPU. Real-GPU execution and integrated training memory, throughput and cost summaries remain.
- [x] Add wall-clock-aware training stops, publication before stopping, pending-validation recovery, persistent deadlines, stopping records, and synthetic fault/deadline tests.
- [x] Preserve scientific identity when datasets/artifacts move, with runtime-only relocation overrides and a synthetic relocation test.
- [ ] Add `reproduce_results.py status` with complete/partial/resumable/running phases and next actions; the current CLI does not expose that mode.
- [x] Require a frozen final-test manifest and explicit authorization for standalone test evaluation as well as study evaluation.
- [ ] Exercise all these guarantees under real interruption, scratch relocation, CUDA/AMP, and concurrent cluster jobs.

## 3. Explanation, inference, and benchmarking improvements

- [x] Add a single prediction/demo result with an embedding artifact and row reference, explicit accepted/unknown decision, nearest identity/person and score, accepted identity/person compatibility fields, calibration identity, and optional explanation paths.
- [x] Separate resident `model.encode()`, preprocessing, device-transfer, and end-to-end timings; support fp32/bf16/fp16, record memory observations, and count FLOPs with an explicit batch-1 scope. Do not infer MACs by dividing FLOPs by two or describe profiler sums as full wall time.
- [~] Test fixed-map deletion, source binding, cache tampering, defensive copies, and base-grid versus selector-map explanations. Remaining work includes broader real-model/source-hook fidelity checks, real explanation-masking experiments, and cautious interpretation of limited-scope attention/positive-gradient maps.
- [ ] Measure retained models on identical real hardware and generate accuracy/latency/memory/compute/training-cost comparisons; CPU profiler fixtures do not establish production resource requirements.

## 4. Tokenization and optional DeiT extension

- [x] Implement DeiT patch-16-to-patch-8 projection/position adaptation at 224/288. Strictly load the named pretrained source checkpoint before adapting; compare compatible tensor hashes, record source/adapted projection hashes, interpolation methods, and revision/provenance. The scratch-default patch-8 preset records initialization adaptation and must not be called pretrained transfer evidence.
- [x] Implement DeiT random and attention-guided K=10%, f=2 subdivision with retained base tokens, shared modules, positional/spatial metadata, equal token budgets, attention-masked padding, and zeroed invalid query rows.
- [x] Add stable-key seeded inference draws, separate marker-bound selector diagnostics, original-base-grid backbone attention/rollout maps, deterministic embedding aggregation, compact JSON traces, subdivision evaluation, parameter-count support, and extraction benchmark integration.
- [x] Add optional matched random/guided study groups, explicit base-model identity for analysis, separate `analysis.selector` and report `selector_mode` handling, and 224/288 budget/mechanics tests. Omitting the `subdivision` study section preserves the default matrix and IDs.
- [~] Record in config/source that there is no learned one-pass router and that guided inference is the explicit two-pass fallback. Complete the user-facing documentation and final narrow-contract review; do not imply that the router experiment or real inference/recognition study has occurred.
- [ ] Only after the required matrix and conclusions are complete, execute the six optional subdivision runs, validate real selection/attention/masking behavior, compare resource cost and recognition against matched plain DeiT, and decide whether a learned router is worth implementing.

## 5. MetaCentrum operations

- [~] PBS smoke, bounded profiling with `jobs/profile.pbs`, DeiT epoch-boundary resume in a fresh process, and cross-node study locks passed on MetaCentrum. The remaining operational checks cover recovery across PBS allocations, scratch relocation and concurrent real training. See [the verified P0 runs](experiments.md#verified-p0-results-and-next-submission).
- [ ] Add focused PBS-shell/job-injection tests and jobs documentation covering staging, wall-time limits, safe restart, log/artifact collection, and recovery of incomplete or corrupt runs.
- [x] Profile the six ImageNet settings and derive repeat-profile requests from measured GPU, RAM and elapsed time. The DataLoader settings and full-matrix budget remain to be confirmed.
- [ ] Close the P0 padding audit, freeze the study, and complete the first three formal 25% / ImageNet / seed-42 runs with shared validation protocols and saved calibration.
- [x] Require PBS requests below 24 hours including headroom. Document the padding probe with checkpoint-specific validation calibration and matching frozen protocol inputs.

## 6. Verification and documentation

- [x] Cover statistics, cache concurrency, relocation, subdivision, the frozen final-test gate and interruption while publishing the best checkpoint in the offline CPU suite.
- [~] Run CPU synthetic end-to-end and local cached-pretrained model checks; these have been exercised. Add and run optional real-GPU smoke tests for CUDA/AMP/scaler resume, attention captures, dynamic shapes, memory behavior, timing synchronization, and mixed precision.
- [x] Mark the original audit and plan handoff as historical. Document frozen inputs, standalone test authorization, and PBS runtime overrides in README and the jobs guide.
- [~] Keep the DeiT subdivision adapter scoped to its supported topology and verify the full inference and benchmark path on real hardware.

Command for the full CPU suite:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .tools/bin/uv run python -m unittest discover -s tests -v
```

## 7. Real experiments and deliverables

- [x] Profile all three backbones on MetaCentrum at 25% / 224 and 100% / 288, and record measured GPU/RAM/epoch/validation/checkpoint results. [A40 resource baseline](jobs/README.md#a40-resource-baseline)
- [ ] Complete the initial three 25% ImageNet/seed-42 validation-only baselines with shared protocols.
- [x] Enable the conditional matched CNN control in the default study; its plan comparison and configuration are tested.
- [ ] Complete all **9 matched-control runs**. Enabling them is not experimental completion.
- [ ] Complete all **69 required core/resolution/embedding-dimension runs** and validation-only baseline/width decisions without test tuning.
- [ ] Inspect real training samples and any retained automatic-ROI fallback/foreground coverage before choosing preprocessing.
- [ ] Generate frozen-protocol validation tables, all retained occlusion/explanation studies, and comparable latency/memory/compute measurements.
- [ ] Inspect selection/calibration pool sensitivity, achieved calibration rates, source/source-pair composition, seed variability, and real memory/runtime bottlenecks before interpreting results.
- [ ] Execute retained subdivision runs only after the required core comparison is complete; no subdivision recognition conclusions have been established.
- [ ] Freeze every retained model, protocol, calibration threshold, comparison, and report scope, then perform final test scoring once without retuning on test.
- [ ] Write measured architecture/tokenization/pretraining/data-size/occlusion/explanation/vector-size conclusions and the transformer-versus-CNN recommendation.

## Deliberately deferred optional research

These ideas from `current-state.md` are not prerequisites for a valid core submission and must not displace the required matrix: extra realistic corruptions, cross-database/domain transfer, compute-matched secondary comparisons, FPIR-specific supplementary calibration, additional seeds for close comparisons, an additional open-set operating point, and a learned token-selection router. Each needs a separately frozen validation-only study design if retained. Patch-8 and random/guided subdivision remain optional ablations, not a fourth backbone or substitutes for required experiments.
