# attention-is-all-you-face

Finger-vein embeddings: DeiT-Tiny, SHViT-S1 and ConvNeXt-Femto.
Settings live in `configs/base.yaml`, per-model YAMLs and independent overrides.
Unknown project keys and unsupported activations fail early; `model.kwargs` goes
to timm. See the [project documentation draft](docs/README.md),
[implementation plan](plan.md), and [model references](used-models.md).
Private data and artifacts stay ignored.

Run from the repository root in Linux/WSL:

```bash
bash setup.sh
cp .env.example .env  # fill credentials locally
# Use .tools/bin/uv instead of uv if needed.
```

Request access to the private datasets from the project supervisor. Prepare
the supplied archives locally when needed. Model runs reuse the prepared
manifest and person-disjoint train/val/test assignment.

```bash
uv run python scripts/prepare_dataset.py --help
uv run python scripts/inspect_data.py --config configs/experiments/deit_tiny.yaml
uv run python scripts/inspect_models.py --config configs/experiments/deit_tiny.yaml
```

Freeze separate closed/open protocols (assignments only; no test scoring):

```bash
uv run python scripts/prepare_protocols.py --config configs/experiments/deit_tiny.yaml
```

The command prints paths below `runs/protocols/<id>/`. FV-USM uses `1st_session`
for gallery and `2nd_session` for probes; THU uses `Train` for gallery and `Test`
for probes. Open-set enrollment is by person. Protocol IDs,
acquisitions and within-database pairs are model/seed independent. Configure
budgets, extra calibration operating points (`protocol.extra_target_fmrs`,
default `[0.001]`), and optional disjoint validation pools under `protocol` in YAML.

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
Standalone test scoring requires `--final-test --final-manifest PATH`. Use the
study's `final-test.json` and the exact checkpoint, test protocol and validation
calibration recorded there.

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
uv run python scripts/infer.py predict --checkpoint checkpoints/deit/best.pt \
  --image /private/probe.png --gallery runs/gallery.pt \
  --calibration runs/deit/calibration.json --output outputs/prediction
```

`predict` writes `embeddings.pt` and `predictions.json`. Each decision records
its embedding row, operating threshold, and calibration identity when used.

Add `--explanation-dir outputs/attention` to `encode`, `match`, or `predict`
with raw images and a DeiT or SHViT checkpoint. Use a new directory. Each image
gets a numbered PNG overlay at its original dimensions and a `.pt` file
containing the numerical map, native grids, content mask and resize geometry.
DeiT saves last-layer CLS-to-patch attention and uses attention rollout for the
overlay. SHViT averages incoming spatial attention per block and combines the
resized block maps. These maps describe the model's attention on one image.

For an explanation tied to the match score, add `--explanation-method score`
to `match` or `predict` with `--explanation-dir`. This also works with ConvNeXt. The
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

### Letterbox padding audit

Measure validation padding by database at 224 and 288 before scaling up
training. The report includes padding fractions, fully padded and mixed
DeiT patch-16 cells, and representative padded-canvas overlays. Use
`--samples-per-database 24` for a quick check across the aspect-ratio range.

```bash
uv run python scripts/audit_padding.py measure --output runs/padding-geometry
uv run python scripts/audit_padding.py probe \
  --checkpoint runs/pilot/best.pt \
  --closed-protocol runs/protocols/ID/val-selection-closed.json \
  --open-protocol runs/protocols/ID/val-selection-open.json \
  --calibration-protocol runs/protocols/ID/val-calibration-closed.json \
  --output runs/padding-pilot
```

Use closed and open protocols from the same frozen selection pool and
protocol policy. The command calibrates `best.pt` on the specified validation
calibration pool and saves `calibration.json` beside the report. You can also
pass an existing matching artifact with `--calibration`. Reuse the same
closed and open protocol IDs across models and resolutions. Run the probe for
each retained pilot, including one at 288. It compares normalized zero padding with grayscale black, midgray,
and white. Only probe padding changes. The report includes embedding and
cosine changes, closed-set rank-1 and open-set DIR/FPIR by database. The
padded-canvas overlays show transformer attention or absolute input-gradient
sensitivity for a CNN before cropping. Mask checks report measured occlusion
and deletion coverage relative to letterbox content pixels.

Review the paired results before freezing the resize, fill, and mask policy.
If you retain a change to the preprocessing, train and calibrate that variant
on validation before the full study. Keep these reports and overlays private.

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
versions and CPU threads. For BatchNorm backbones (such as `SHViT-S1`), the
benchmark also measures fused `Conv+BN` inference via `timm.utils.reparameterize_model`
under `fused_bn` after verifying output parity. Warmup runs are discarded. Use the
same device, image, input size, precision and thread count when comparing checkpoints.

### Experiment studies

To run training, evaluation or study phases on MetaCentrum, use the
[PBS jobs and cluster setup guide](jobs/README.md) (mandatory `$SCRATCHDIR`
compute and stage-out policy) and the
[81-run MetaCentrum execution plan](jobs/METACENTRUM_RUN_PLAN.md). For the
statistical justification of the `1%` vs. `0.1%` vs. `0.01%` FMR operating
points, see [docs/fmr.md](docs/fmr.md).

Copy `configs/studies/finger_vein.yaml` to set up a study. Use project-relative
or absolute model config paths. `overrides` uses the same sections as ordinary
model YAML, so a smoke study can set a small epoch budget, select a single data
source or change `runtime.device`. The default uses seeds 42, 67 and 69. It
plans 54 core runs, nine new 288 px runs (reusing the 224 px baselines), three
`deit_patch8` pure tokenization runs at 224 px (784 vs. 196 tokens), and nine
scratch-only matched ConvNeXt runs (75 ready runs total). The six
128/512-dimensional runs are added after validation chooses their baseline (81
runs total). Training defaults in `configs/base.yaml` use AdamW with
`no_weight_decay_1d: true`, mixed-database `P x K` batches (`batch_mixing:
mixed_databases`), cosine decay with `min_lr_ratio: 0.01`, `triplet_warmup_epochs: 15`,
`scratch_drop_path_rate: 0.1`, `scratch_lr: 0.0008`, `shvit_s1` pretrained
`backbone_lr: 0.00025`, and 300 epochs (`configs/training/plateau.yaml` and
`configs/training/arcface.yaml` provide optional ReduceLROnPlateau and ArcFace
overlays; `scripts/tune_lr.py` runs validation-only Optuna or grid LR tuning).
The default validation protocol splits selection and calibration by person.
Its occlusion comparison covers both the ImageNet baseline and a scratch
comparison with the matched ConvNeXt. Omit `resolution`, `tokenization`, or
`embedding` for a study without that comparison.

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

`plan` freezes the run configurations, data-manifest hash, dependency lock
and executable source identity. ImageNet models use pinned public revisions.
Use the same source checkout for all phases and a different output directory
for a changed plan. Legacy studies still support reporting, while new execution
requires a plan with these provenance fields. Each run has a stable ID and
its own checkpoint and JSON files under `runs/<id>/` inside the study. Use
`--run-id ID` (repeatable) to limit training, validation or benchmarking.
Training resumes from `latest.pt` and skips verified completed checkpoints.
Use `--data-root` and optionally `--data-manifest` to point to a relocated
copy of the frozen inputs. Use `--max-wall-hours` to provide a new soft training
deadline on each allocation.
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

The test phase freezes the retained checkpoint hashes, validation calibration
hashes and protocol IDs and hashes before scoring. To add latency measurements,
run `--mode benchmark --image /private/probe.png --device cpu --output "$study"`
with the same image and device for every run. This phase is optional.

`report` reads saved artifacts and writes tables and PNG figures in `report/`.
`runs.csv` lists missing, partial and completed phases. `metrics.csv` contains
individual results per seed and database, and `operating-points.csv` /
`operating-points-summary.csv` record additional calibrated operating points
(such as `FMR = 0.1%`). `summary.csv`
reports completed versus planned seed counts and the mean and sample standard
deviation, with a blank standard deviation for one observation. Curve plots
(ROC, DET, CMC, and open-set `fpir-dir-*.png`) focus on the primary comparison
cohort with low-FMR zoom and external legends. Summary line plots cover Rank-1,
FNMR, achieved FMR (with the 1% target reference line), EER, DIR, and FPIR
across data size, resolution, and embedding width separately for validation and
test. Latency tables and
figures group only matching measurement setups and include fused Conv+BN
timings when applicable. Reports can be regenerated without the dataset,
checkpoint files or model execution.

### Preprocessing parameters

`encode` saves embeddings, content masks and geometry. The default converts to
grayscale, canonicalizes portrait ROIs to horizontal (`orientation: horizontal`),
applies aspect-ratio resize with letterbox padding, and uses checkpoint
normalization. To enable automatic inscribed interior ROI cropping or an
intensity variant, put the settings in a YAML override and pass it to training
with `--override`:

```yaml
preprocessing:
  roi: auto
  intensity:
    mode: autocontrast
    cutoff: 1                    # trim 1% from each end of the intensity histogram
```

| Key under `preprocessing` | Default | Accepted values and effect |
| --- | --- | --- |
| `orientation` | `horizontal` | `horizontal` rotates portrait images (`height > width`) 90° CCW so all databases share horizontal finger orientation; `none` keeps original orientation. Overlays rotate heatmaps back to original dimensions. |
| `roi` | `null` | `null` keeps the whole image. `auto` crops an inscribed interior finger ROI using Lee edge localization on raw captures (`only_views: [raw]`, leaving pre-cropped ROI views untouched); set `deskew: true` (`configs/preprocessing/lee_mask_deskewed.yaml`) to align tilted fingers along their centerline first. `mode: table` (`configs/preprocessing/roi_table.yaml`) applies a SHA-256-verified offline segmentation ROI table built via `scripts/build_roi_table.py` (`--backend sam` or `morph`, with `fallback: deskewed_lee`). A fixed box `[left, top, right, bottom]` uses fractions from 0 to 1 and requires `left < right` and `top < bottom`. |
| `intensity.mode` | `none` | `none` leaves intensity unchanged. `fixed` applies the same factors to every image, brightness first and then contrast. `autocontrast` stretches each image's grayscale histogram toward the full 0–255 range. `local_norm` (`configs/preprocessing/local_norm.yaml`) applies local zero-mean/unit-std contrast normalization (`window`, `eps`, `clip`) to remove uneven NIR shading and cross-session brightness shifts. |
| `intensity.brightness` | `1` | Only for `fixed`. A factor greater than 0 and at most 4. Below 1 darkens, 1 has no effect, and above 1 brightens. |
| `intensity.contrast` | `1` | Only for `fixed`. A factor greater than 0 and at most 4. Below 1 reduces contrast, 1 has no effect, and above 1 increases contrast. |
| `intensity.cutoff` | `0` | Only for `autocontrast`. Percentage from 0 up to, but excluding, 50. A value of 1 ignores 1% of pixels at each end of the histogram when setting the stretch limits. |

Automatic grayscale range adjustment is available as `autocontrast`. There is
no separate `autointensity` mode or automatic brightness target. To change only
contrast, use `intensity: {mode: fixed, contrast: 1.15}`. Use `roi: null` and
`intensity: null` to clear inherited settings. YAML overrides merge mappings,
so clear the intensity section before switching modes if an earlier override
adds fields specific to its mode.

ROI coordinates refer to the image after EXIF orientation correction. The
pipeline rounds outward, records the pixel box in `crop_ltrb`, and projects
explanation overlays back into that box. Intensity processing runs on the crop
before resize and normalization. The pipeline fixes grayscale conversion, the
resize policy and padding. Interpolation and normalization statistics come from
the backbone configuration. The checkpoint records all these settings.

The checkpoint stores these deterministic transforms. Validation, inference and
enrollment reuse them automatically. Train and recalibrate each new variant.
For an ROI comparison on sources already supplied as ROI images, start with
the full prepared image as the baseline. Train an otherwise identical run with
only the ROI changed, use the same training seeds and compare validation FNMR
and rank-1 per database. Isolate intensity changes in separate runs.

Set `roi: auto` under `preprocessing` or use
`--override configs/preprocessing/lee_mask.yaml` to enable automatic inscribed
interior ROI cropping. The [Lee edge-filter method](https://www.idiap.ch/software/bob/docs/bob/docs/v8.0.0/bob/bob.bio.vein/doc/api.html)
locates upper and lower finger edges along the long axis using `bright_foreground`
polarity, trims left/right hardware rails (`horizontal_trim: 0.08`), takes an
inscribed interior rectangle (`edge_percentile: 85`, `vertical_inset: 0.04`),
and by default gates execution to raw captures (`only_views: ["raw"]`) so
already-cropped ROI datasets (`MMCBNU`, `FV-USM`, `THU`) pass through untouched.
Legacy background-zeroing masking remains available via `output: mask` or
`background_gain` (e.g. `roi: {mode: auto, background_gain: 0.2}`).

| Key under `preprocessing.roi` in `mode: auto` | Default (`output: crop`) | Accepted values and effect |
| --- | --- | --- |
| `output` | `crop` | `crop` extracts an inscribed interior ROI rectangle; `mask` preserves full frame and scales background by `background_gain`. |
| `only_views` | `["raw"]` | List of manifest views where LeeMask runs (`null` applies to all views). Skips pre-cropped ROI views by default. |
| `polarity` | `bright_foreground` | `bright_foreground` requires a bright finger on dark background (rejects inverted dark veins); `both` checks both polarities. |
| `horizontal_trim` | `0.08` | Fraction in [0, 0.4) trimmed from left/right edges to exclude sensor rails. |
| `edge_percentile` | `85.0` (`70.0` if `deskew: true`) | Percentile in [50, 100] of interior edge curves used for inscribed top/bottom crop bounds. |
| `vertical_inset` | `0.04` (`0.01` if `deskew: true`) | Extra inward margin fraction in [0, 0.4) inside the detected finger height. |
| `deskew` | `false` | Boolean (`output: crop` only). Estimates finger centerline tilt and rotates the frame before inscribed ROI cropping (`configs/preprocessing/lee_mask_deskewed.yaml`). |
| `max_deskew_degrees` | `25.0` (`deskew: true`) | Value in (0, 45]. Maximum allowed centerline deskew angle in degrees. |
| `target_aspect` | `null` | Optional target width/height ratio in [0.5, 10.0] applied inside the detected finger interior. |
| `filter_height` | `4` | Even integer ≥ 2. Height of the signed edge filter in source pixels. |
| `filter_width` | `40` | Positive integer. Smoothing width along the assumed finger axis, capped at the source length. |
| `min_edge_strength` | `0.015` | Fraction in (0, 1]. Minimum local intensity difference at each edge (`0.02` in legacy `mask` mode). |
| `min_valid_fraction` | `0.75` | Fraction in (0, 1]. Minimum proportion of interior columns with two reliable edges (`0.8` in legacy `mask` mode). |
| `background_gain` | `0` (`mask` mode) | Fraction in [0, 1]. Zero suppresses normalized background values and one disables the transform. |

For offline segmentation-based ROI standardization (`Fix 2`), build a
SHA-256-verified lookup table keyed by grayscale pixel hash and enable it via
`--override configs/preprocessing/roi_table.yaml`:

```bash
uv run python scripts/build_roi_table.py --backend sam \
  --output configs/preprocessing/finger_vein_roi_table.json
# Fast zero-dependency Otsu + morphology backend: --backend morph
```

`roi: {mode: table, path: ..., only_views: [raw], fallback: deskewed_lee}` looks
up each raw image offline (`src/roi_table.py`), checks the table SHA-256 at load
time, and falls back to deskewed Lee ROI cropping for unseen inference samples.

If the detector finds too few reliable edge pairs or the input is too small,
the image passes through without cropping/masking. Image geometry reports
`lee_mask.applied` (or `roi_table.applied` and `source`) and the retained
`foreground_fraction` before resize. This estimate is separate from the
letterbox content mask used by occlusion. In `crop` / `deskew` / `table` modes,
geometry records `crop_ltrb` and `deskew_degrees` so `save_overlay()` rotates
and projects explanation heatmaps back onto the original image coordinates
(legacy `output: mask` keeps full-frame dimensions directly). It assumes the
finger crosses the frame along its long axis and can miss irregular, off-centre
or heavily rotated fingers. Inspect coverage per source before enabling it on
mixed datasets or already cropped ROI images.

LeeMask has no trainable weights. The segmentation policy is stored in new
checkpoints under its existing `lee_mask` field, so older resolved settings and
preprocessing IDs remain compatible. Use the same policy for
training, enrollment, validation, calibration and inference. Compare masked
and unmasked runs on the same validation protocol with a separately calibrated
threshold for each. The transform leaves token count and patch size unchanged.

Random augmentation applies only in training and has separate settings.
The defaults below come from `configs/base.yaml`.

| Key under `preprocessing.augmentation` | Default | Accepted values and effect |
| --- | --- | --- |
| `enabled` | `true` | Boolean. Set to `false` to disable all random transformations. |
| `rotation_degrees` | `5.0` | From 0 to 180. Maximum absolute angle in degrees. |
| `translation_fraction` | `0.05` | From 0 to 1. Maximum shift along either axis as a fraction of the model input size. |
| `brightness` | `0.05` | From 0 to 1. Maximum deviation from a brightness factor of 1 in either direction. |
| `contrast` | `0.0` | From 0 to 1. Maximum deviation from a contrast factor of 1 in either direction. |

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
