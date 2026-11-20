# attention-is-all-you-face

Finger-vein embeddings: DeiT-Tiny, SHViT-S1 and ConvNeXt-Femto.
Settings live in `configs/base.yaml`, per-model YAMLs and independent overrides.
Unknown project keys and unsupported activations fail early; `model.kwargs` goes
to timm. Token selector extensions are not implemented. See [plan.md](plan.md)
and [model references](used-models.md). Private data/artifacts stay ignored.

Run from the repository root in Linux/WSL:

```bash
bash setup.sh
cp .env.example .env  # fill credentials locally
# Use .tools/bin/uv instead of uv if needed.
```

Prepare data using the existing script only when needed; model runs reuse its
manifest and person-disjoint train/val/test assignment:

```bash
uv run python scripts/prepare_dataset.py --help
uv run python scripts/inspect_data.py --config configs/experiments/deit_tiny.yaml
uv run python scripts/inspect_models.py --config configs/experiments/deit_tiny.yaml
```

Freeze separate closed/open protocols (assignments only; no test scoring):

```bash
uv run python scripts/prepare_protocols.py --config configs/experiments/deit_tiny.yaml
```

The command prints paths below `runs/protocols/<id>/`. FV-USM uses session 1 for
gallery, session 2 for probes. Open-set enrollment is by person. Protocol IDs,
acquisitions and within-database pairs are model/seed independent. Configure
budgets and optional disjoint validation pools under `protocol` in YAML.

Train using the printed **val-closed.json** path (`--validation` and
`--calibration-protocol` accept frozen JSON protocols only):

```bash
uv run python scripts/train.py --config configs/experiments/deit_tiny.yaml \
  --validation runs/protocols/ID/val-closed.json --output checkpoints/deit
# Resume: repeat this command with --resume checkpoints/deit/latest.pt
```

For disjoint validation pools pass `val-selection-closed.json` to `--validation`
and `val-calibration-closed.json` to `--calibration-protocol`. With the default
shared pool its reuse is recorded. Selection uses calibrated validation FNMR,
then closed-set rank-1. Resume requires the actual matching `--validation`, also
with a resolved config. Each run saves `resolved-config.yaml`, full checkpoints
and data/class/sampler/preprocessing provenance; data artifacts include the class
mapping. Test input cannot select checkpoints or calibrate.

Calibrate the selected checkpoint, then evaluate validation protocols separately:

```bash
uv run python scripts/evaluate.py --mode calibrate --split val \
  --checkpoint checkpoints/deit/best.pt --input runs/protocols/ID/val-closed.json \
  --output runs/deit/calibration.json
uv run python scripts/evaluate.py --mode evaluate --split val \
  --checkpoint checkpoints/deit/best.pt --input runs/protocols/ID/val-open.json \
  --calibration runs/deit/calibration.json --output runs/deit/val-open.json
# Repeat evaluation with val-closed.json for the separate closed-set result.
```

Calibration defaults to the checkpoint YAML `protocol.target_fmr`; an explicit
`--target-fmr` override is recorded in the artifact. Thresholds are fixed, per database, and bound to checkpoint/preprocessing. A
calibrated match rejects another database's gallery. For protocol enrollment use
`infer.py enroll --checkpoint PATH --protocol val-open.json --database fv_usm
--gallery runs/gallery.pt`; person/protocol metadata are saved with the gallery.
Test scoring is deferred; the CLI requires explicit `--final-test` to allow it.

Add `--occlusion-percent 25 --occlusion-rectangles 4` to the evaluation command
above (with a fresh output path) to cover about 25% of each probe's image content
with four rectangles. One rectangle gives a contiguous block. The result includes
clean metrics and five repeatable randomized placements under `occlusion`, along
with measured coverage. The gallery stays clean and evaluation reuses the saved
calibration thresholds. Masked values are set to zero after normalization.

Raw-image inference uses the saved grayscale/letterbox/normalization contract:

```bash
uv run python scripts/infer.py encode --checkpoint checkpoints/deit/best.pt \
  --image /private/finger.png --output outputs/embedding.pt
uv run python scripts/infer.py enroll --checkpoint checkpoints/deit/best.pt \
  --image /private/gallery.png --identity finger-id --database fv_usm --gallery runs/gallery.pt
uv run python scripts/infer.py match --checkpoint checkpoints/deit/best.pt \
  --image /private/probe.png --gallery runs/gallery.pt
```

Add `--explanation-dir outputs/attention` to `infer.py encode` or `infer.py match`
with raw images and a DeiT or SHViT checkpoint. Use a new directory. Each image
gets a numbered PNG overlay at its original dimensions and a `.pt` file
containing the numerical map, native grids, content mask and resize geometry.
DeiT saves last-layer CLS-to-patch attention and uses attention rollout for the
overlay. SHViT averages incoming spatial attention per block and combines the
resized block maps. These maps describe the model's attention on one image.

For an explanation tied to the match score, add `--explanation-method score`
to `infer.py match` with `--explanation-dir`. This also works with ConvNeXt. The
map shows positive gradient-times-input contributions to the cosine score
against the nearest clean gallery embedding. The match output identifies that
gallery entry even when the threshold rejects the probe.

To verify explanations with the same frozen protocol and calibration used for
ordinary evaluation, run:

```bash
uv run python scripts/evaluate.py --mode evaluate --split val \
  --checkpoint checkpoints/deit/best.pt --input runs/protocols/ID/val-open.json \
  --calibration runs/deit/calibration.json --verify-explanations attention \
  --output runs/deit/attention-check.json
```

Use `--verify-explanations score` to verify cosine score attribution, including
with a ConvNeXt checkpoint. Each clean probe supplies one fixed map. A common
14×14 grid ranks regions by the mean map value over valid pixels in each cell
for top and bottom masks, alongside five seeded random masks. Every
variant covers the same 20% of valid input pixels, rounded to a whole pixel.
The last selected grid cell can be partial. The two fills are normalized zero
and an 11×11 box blur computed from valid image content. The experiment keeps
the gallery and calibration fixed.

Under `explanations.fills`, compare `top`, `bottom` and the random runs against
the clean metrics at the top level. The report includes actual coverage,
rank-1, FNMR and the other standard metrics, with mean cosine score changes for
genuine pairs, impostor pairs and the fixed clean match. A drop under top
masking that exceeds both controls under both fills supports the map's usefulness
on that protocol. A compact or visually striking heatmap alone cannot establish
that result. The extra model passes make this check slower than ordinary
evaluation. Keep exported overlays and map files private.

`runtime.extraction_batch_size` controls validation, evaluation, enrollment and
image inference, independently of the training P×K batch. Saved checkpoints use
their recorded value; legacy checkpoints without it use the shared base YAML
default. Explicit overrides take precedence; invalid batch sizes are rejected.
For inference/evaluation only, override batching with
`--override configs/runtime/small_extraction.yaml` (no model/data changes).

Measure latency for one image using a trained checkpoint:

```bash
uv run python scripts/benchmark.py --checkpoint checkpoints/deit/best.pt \
  --image /private/probe.png --device cuda:0 --num-threads 2 \
  --warmup 30 --iterations 200 --output runs/deit/latency.json
```

Use `--device cpu` for CPU timing. The **embedding** measurement times
`model.encode()` on one image tensor already on the device, including embedding
normalization. Each CUDA measurement waits for queued work before starting the
timer and for the embedding computation before stopping it. The **preprocessing**
measurement separately times opening and decoding the same image and preparing
its CPU tensor using the checkpoint transforms. Repeated reads may use the
filesystem cache. Checkpoint loading, device transfers, gallery search and
explanation rendering are outside both measurements.

The JSON reports median and nearest-rank p95 in milliseconds, along with model,
checkpoint hash, input shape, dtype, device, CPU/accelerator, PyTorch/CUDA
versions and CPU threads. Warmup runs are discarded. Use the same device,
image, input size, precision and thread count when comparing checkpoints.

### Experiment studies

Copy `configs/studies/finger_vein.yaml` to set up a study. Use project-relative
or absolute model config paths. `overrides` uses the same sections as ordinary
model YAML, so a smoke study can set a small epoch budget, select a single data
source or change `runtime.device`. The default uses seeds 42, 67 and 69. It
plans 54 core runs and nine new 288 px runs, reusing the 224 px baselines.
The six 128/512-dimensional runs are added after validation chooses their
baseline. Set `matched_control.enabled: true` before planning to add the nine
scratch-only matched ConvNeXt runs. Omit `resolution` or `embedding` for a study
without that comparison.

```bash
study=runs/studies/finger-vein
uv run python scripts/reproduce_results.py --mode plan \
  --manifest configs/studies/finger_vein.yaml --output "$study"
uv run python scripts/reproduce_results.py --mode train --output "$study"
uv run python scripts/reproduce_results.py --mode evaluate --output "$study"
uv run python scripts/reproduce_results.py --mode select --output "$study"
uv run python scripts/reproduce_results.py --mode train --output "$study"
uv run python scripts/reproduce_results.py --mode evaluate --output "$study"
uv run python scripts/reproduce_results.py --mode report --output "$study"
```

`plan` validates and freezes the run configurations without training. Use a
different output directory for a changed plan. Each run has a stable ID and
its own checkpoint and JSON files under `runs/<id>/` inside the study. Use
`--run-id ID` (repeatable) to limit training, validation or benchmarking.
Training resumes from `latest.pt` and skips verified completed checkpoints.
All runs share the prepared manifest and frozen protocols. Evaluation picks
`best.pt`, saves the validation calibration and scores closed and open
protocols separately. When using disjoint validation pools, the selection pool
provides validation metrics and the calibration pool supplies thresholds.
`select` freezes the candidate with the lowest mean validation FNMR, breaking
ties by highest mean rank-1 and then by name. Each candidate needs a result for
every configured seed.

After completing validation and the planned embedding variants, explicitly
start final test scoring with:

```bash
uv run python scripts/reproduce_results.py --mode evaluate --split test \
  --final-test --output "$study"
```

The test phase freezes the retained checkpoint hashes and protocol IDs before
scoring. It uses the saved validation thresholds. To add latency measurements,
run `--mode benchmark --image /private/probe.png --device cpu --output "$study"`
with the same image and device for every run. This phase is optional.

`report` reads saved artifacts and writes tables and PNG figures in `report/`.
`runs.csv` lists missing, partial and completed phases. `metrics.csv` contains
individual results per seed and database. `summary.csv` reports completed versus
planned seed counts and the mean and sample standard deviation, with a blank
standard deviation for one observation. Graphs show data size, resolution and
embedding width separately for validation and test. Latency tables and figures
group only matching measurement setups. Reports can be regenerated without the
dataset, checkpoint files or model execution.

`encode` saves embeddings, content masks and geometry. Augmentation is training
only: +/-5 degrees, +/-5% translation, +/-5% brightness; contrast remains off.
Use repeatable `--override` YAML presets for data/subset/preprocessing/tracking.
Example: `--override configs/data/quarter.yaml`. Parameter counts and the 10%/20%
gate are saved before training. The stock CNN remains a pretrained reference;
`configs/controls/convnext_matched.yaml` is a separate scratch-only width control
(5,767,420 deployed parameters at d=256). Use quarter/half/full data overrides
for its eventual subset comparison. `data.subset_fractions` defines the nested
person grid plus the active `data.subset_fraction`; `runtime.seed` sets one run.
`configs/future/experiments.yaml` is planning-only and cannot be loaded as an
override. Production training reads the manifest; `--dry-run` is synthetic.

W&B is optional: add `--override configs/tracking/wandb.yaml` and launch with
`uv run --env-file .env ...`. Offline preset: `configs/tracking/offline.yaml`.
Tokens are `HF_TOKEN` and `WANDB_API_KEY`; neither belongs in YAML or Git.

```bash
HF_HUB_OFFLINE=1 uv run python -m unittest discover -s tests -v
```

Bounded overfit + resume + **validation-only** integration pilot (fresh output):

```bash
HF_HUB_OFFLINE=1 uv run python scripts/pilot.py \
  --config configs/experiments/deit_tiny.yaml --override configs/pilots/overfit.yaml \
  --output checkpoints/overfit-pilot
```

The YAML sets its tiny training sample, epoch budget and validation limits.
Reports/calibration/gallery go to `runs/pilots/overfit-pilot/`. This is a pipeline
check, not a recognition benchmark. No test metrics or experiment matrix run.
