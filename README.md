# attention-is-all-you-face

Biometric identity embeddings with transformers, compared with a convolutional
baseline. See [the assignment](assingment.md) for the project requirements.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage Python, dependencies,
and the virtual environment. On Linux/macOS (or WSL), run:

```bash
bash setup.sh
source .venv/bin/activate
```

The script installs uv locally in `.tools/bin/` if needed, obtains Python 3.12
if it is not installed, creates `.venv`, installs the exact versions from
`uv.lock`, and creates `datasets/`. It does not change your shell profiles.
Downloads require internet access and `curl` when bootstrapping uv. The default
setup uses the CPU-only PyTorch wheels, so it does not download the large CUDA
runtime packages. HTTP downloads use a 120-second timeout and five retries;
override `UV_HTTP_TIMEOUT` or `UV_HTTP_RETRIES` if your connection needs more.

`pyproject.toml` defines dependencies; `uv.lock` locks the resolved versions.
`requirements.txt` is a generated compatibility export. To change dependencies
or run code, use uv (replace `uv` with `.tools/bin/uv` if installed locally):

```bash
uv add PACKAGE
uv run python path/to/script.py
uv export --locked --format requirements-txt --no-hashes --output-file requirements.txt
```

## Repository layout

```text
src/              Python source code
scripts/          Dataset preparation and command-line utilities
tests/            Dataset preparation integration tests
dataset/          Original private dataset bundle (ignored by Git)
datasets/         Private local data (empty in the shared repository)
pyproject.toml    Project metadata and dependencies
uv.lock           Reproducible dependency versions
.python-version   Python 3.12
requirements.txt  Generated compatibility export
setup.sh          uv bootstrap and environment setup
assingment.md     Assignment and the additional email note
```

Git does not track empty directories, so `setup.sh` recreates `datasets/` on a
fresh clone. There are no placeholder files inside it.

PyTorch uses its default PyPI builds. GPU availability also depends on your
hardware and driver; check it after setup with:

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

For a specific CUDA/ROCm build, replace the PyTorch source in `pyproject.toml`
following [uv's PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/),
then regenerate the lockfile and requirements export.

## Obtaining data

Contact the project supervisor to obtain the datasets and access instructions.
Store any supplied data locally in `datasets/`. Do not publish, redistribute,
or include datasets in a submission archive. Both `datasets/` and the legacy
`dataset/` path are ignored by Git. Keep the shared repository's dataset
directory empty; `.gitignore` does not exclude data from manually created archives.

## Experiments

Keep implementation code in `src/` and generated results in `outputs/`,
`checkpoints/`, or `runs/` (ignored by Git). Split data by identity into disjoint
training, validation, and test sets; use the test set only for final evaluation.

## Príprava datasetu

Skript spracuje dodaný `dataset/FingerVein.zip` vrátane vnorených ZIPov.
Dokáže načítať aj priečinok so samostatnými vnútornými ZIPmi.
Pôvodné archívy nemení. Vyžaduje projektové Python prostredie s Pillow a
pre šifrované archívy aj príkaz `7z` alebo `7zz` dostupný v `PATH`
(na Ubuntu/WSL balík `p7zip-full`).

1. Skopírujte `.env.example` do `.env` a nastavte
   `DATASET_ARCHIVE_PASSWORD` na heslo dodané s dátami. Existujúci `.env`
   neprepisujte. Premenná prostredia má prednosť pred `.env`.
2. Spustite z koreňa repozitára:

   ```bash
   .venv/bin/python scripts/prepare_dataset.py
   ```

Pomer je definovaný priamo v `scripts/prepare_dataset.py` konštantou
`SPLIT_RATIOS`: **60 % train, 20 % val, 20 % test**. `SEED = 42` zaručuje
rovnaké rozdelenie pri rovnakých vstupoch a nastaveniach. Rozdelenie prebieha
**podľa osôb v každej databáze**, so zaokrúhlením najväčších zvyškov.
Počty obrázkov preto nemusia dosiahnuť presne 60:20:20. Všetky prsty,
snímky a sessions osoby zostávajú spolu. Číselné identifikátory sú oddelené
menným priestorom databázy; medzi rôznymi databázami sa nepredpokladá
spoločná osoba. Ak by sa dodatočne zistil prekryv dobrovoľníkov medzi
zdrojmi, treba doplniť ich spoločné mapovanie pred ďalšími experimentmi.

Predvolené spracovanie dodaného balíka:

| Zdroj | Použité dáta a identita |
| --- | --- |
| Finger Vein Database | Snímky oboch rúk; trieda = osoba + ruka + prst. |
| MMCBNU_6000 | Iba `ROIs`; trieda = osoba + ruka + prst. `Captured images` sú alternatívne pohľady, nie ďalšie nezávislé vzorky. |
| FV-USM_full | Iba `extractedvein`, obe sessions; trieda = osoba + číslo prsta. |
| FV1, FV2 | Žilové snímky THU, pôvodné Train/Test sa spoja a rozdelia nanovo. Rovnaké číselné ID vo FV1/FV2 sa konzervatívne považuje za tú istú osobu. Názvy neuvádzajú prst, trieda preto ostáva na úrovni dodaného ID. |
| BD-FV-USM | Vynechaná odvodená podmnožina FV-USM s odlišnými názvami prstov; používa sa úplná verzia vyššie. |
| FDT1, FDT2 | Vynechané: textúra povrchu prsta, nie žily. |
| NUPT-FPV | Demo obsahuje 20 ID prstov bez overeného mapovania na osoby. Žilové vzorky sa vynechajú, kým sa nedoplní kompletné `NUPT_SUBJECT_MAP`; odtlačky a ilustračné obrázky sa vynechajú vždy. |

Výber pohľadov možno zmeniť pomocou `MMCBNU_VIEW`, `USM_VIEW` a
`THU_VARIANTS` v skripte. Metadáta macOS, `.git`, `Thumbs.db`, dokumenty
a ďalšie súbory mimo vzoriek sa nekopírujú. Každý vybraný obrázok sa celý
dekóduje na kontrolu integrity. Originálne rozlíšenie, formát a bajty sa
zachovajú; resize, normalizácia a augmentácie patria až do tréningového
loadera. Rovnaké dekódované pixely v rovnakej triede sa uložia iba raz.
Rovnaké pixely s rôznymi identitami alebo poškodené obrázky zastavia
prípravu, aby sa chybné označenia nedostali do experimentov.

Výstup:

```text
datasets/prepared/
  train/<databáza>__<osoba>__<prst>/<pohľad>__<session>__<id>.<formát>
  val/<databáza>__<osoba>__<prst>/...
  test/<databáza>__<osoba>__<prst>/...
  manifest.csv
  excluded.csv
  summary.json
```

Každý split možno načítať cez `torchvision.datasets.ImageFolder`.
`manifest.csv` obsahuje pôvodný archív a cestu, osobu, prst, session,
pohľad, split, relatívnu výstupnú cestu, rozlíšenie a hashe súboru aj
pixelov. `excluded.csv` vysvetľuje každý vynechaný súbor a `summary.json`
uvádza nastavenia a výsledné počty. Všetky tieto súbory sú súkromné dáta
v ignorovanom priečinku `datasets/`.

**Identita prsta a osoba sú odlišné pojmy:** pri žilách rôznych prstov
vznikajú samostatné biometrické triedy, ale rozdelenie sa robí prísnejšie
podľa celej osoby. Triedy vo val/test sú nové, model sa na nich netrénuje.
Pre closed-set vyhodnotenie embeddingov vytvorte gallery/probe z rôznych
snímok tej istej identity *v rámci* val alebo test; pre open-set oddeľte
aj nezaregistrované identity. Prah nastavte iba na val. Sady obsahujú
rôzne rozlíšenia a pohľady; pri porovnávaní modelov filtrujte manifest
na rovnaké zdroje/pohľady a použite rovnaké spracovanie vstupov.
`ImageFolder` prideľuje číselné labely samostatne pre každý split; globálny
identifikátor je stĺpec `identity` v manifeste.

Ďalšie možnosti:

```bash
.venv/bin/python scripts/prepare_dataset.py --help
.venv/bin/python scripts/prepare_dataset.py --output datasets/prepared_v2 --seed 123
.venv/bin/python scripts/prepare_dataset.py --input dataset/FingerVein.zip --temp-dir /tmp
.venv/bin/python -m unittest discover -s tests -v
```

Existujúci výstup sa nikdy neprepisuje; pri novom pomere alebo seede zvoľte
nový `--output`. Príprava potrebuje niekoľko GB dočasného miesta. Výsledný
adresár sa sprístupní až po úspešnom spracovaní a kontrole, že sa osoby,
identity ani identické obrázky neprekrývajú medzi sadami.

## Initial model configuration and forward pipeline

The pipeline is `load_config` -> `build_model` -> model forward. It stops at
embeddings. Training/checkpoint/matching entry points are described below; full
evaluation on supplied protocols is available below. The broader research stages
remain in [plan.md](plan.md).

`configs/base.yaml` holds shared defaults. Each YAML in `configs/experiments/`
extends that base and defines its own model identifier, expected feature width,
and timm arguments. For example:

```yaml
extends: ../base.yaml
model:
  name: deit_tiny
  timm_name: deit_tiny_patch16_224.fb_in1k
  feature_dim: 192
  kwargs:
    dynamic_img_size: true
```

`src/config.py` merges these sections into an ordinary dictionary. There is no
Python model registry. Inheritance supports one shared base; its path is relative
to the model YAML. Data/output paths resolve from the repository root. Settings
for training are used by the training entry point; dataset, protocol, and occlusion
settings remain configuration contracts for later integration.

From the repository root in Linux/WSL:

```bash
# Fetch/cache ImageNet weights and run a synthetic input.
uv run python scripts/inspect_models.py --config configs/experiments/deit_tiny.yaml

# Offline scratch check, with the optional training classifier.
uv run python scripts/inspect_models.py --config configs/experiments/shvit_s1.yaml \
  --initialization scratch --input-size 288 --num-classes 10

# Run one local image.
uv run python scripts/inspect_models.py --config configs/experiments/convnext_femto.yaml \
  --image /path/to/local/image.png --device cpu

HF_HUB_OFFLINE=1 uv run python -m unittest discover -s tests -v
```

Replace `uv` with `.tools/bin/uv` if needed. `--embedding-dim` overrides the shared
256-dimensional default. Device, seed, batch size, thread count, and output folder
are configured under `runtime`. GPU execution requires a compatible PyTorch build.

`build_model(config["model"])` loads just the requested backbone. It uses native
pooled features, then LayerNorm and a linear projection. `model.encode(images)`
returns L2-normalized embeddings; `model(images)` returns `{u, z, logits}`.
The optional classifier uses `u`; `num_classes: null` omits it. Input tensors are
normalized floats shaped `[B, 3, H, W]`.

ImageNet loading records the immutable Hugging Face commit and validates the
original checkpoint strictly before removing its classifier. Scratch loading is
offline. DeiT's YAML enables timm's dynamic positional interpolation for 224/288.
Local images are converted to grayscale and repeated over three channels, resized
without changing aspect ratio, normalized with checkpoint settings, and padded
with normalized zeros. Preparation returns a valid-content mask and geometry.

Each inspection saves `resolved-config.yaml` and `report.json` under ignored
`runs/model-inspection/`, including shapes, embedding norms, checkpoint revision,
preprocessing, and deployed/training-only parameter counts. No extra reference
model is loaded. Projection and classifier heads are randomly initialized; a
successful forward pass does not establish recognition accuracy.

## Choosing data, occlusion, and model settings

Model YAML files now list architecture options under `model.kwargs`, passed
directly to timm. Edit `patch_size`, `depth`, `num_heads`, `embed_dim`, `mlp_ratio`,
and dropout for DeiT. SHViT instead exposes its native per-stage `depth`,
`embed_dim`, `partial_dim`, `qk_dim`, and attention `types`. ConvNeXt exposes
stage depths/widths, stem patch size, kernel size, and dropout. Update
`model.feature_dim` when changing the final feature width. Architecture changes
usually require `initialization: scratch`; incompatible pretrained weights fail
strict loading. These customizations are exploratory, outside the stock core.

DeiT patch count is derived, not an independent setting:
`(input_size / patch_size)^2`, excluding CLS. At 224, patch size 16 gives 196
patches; patch size 8 gives 784. At 288 with size 16 it gives 324. The inspection
report includes the actual grid and count. SHViT's hierarchical tokenizer does
not have a single configurable patch size or a multi-head count; its spatial
sizes depend on resolution and stage downsampling. ConvNeXt's patch size is its
CNN stem stride, not a DeiT token count.

Use repeatable `--override` YAML files to combine choices without copying a
whole model config. Nested settings merge; lists are replaced. Precedence is
shared base, model YAML, overrides in command order, then explicit CLI flags.

```bash
uv run python scripts/inspect_models.py --config configs/experiments/deit_tiny.yaml \
  --override configs/data/quarter.yaml \
  --override configs/data/fv_usm.yaml \
  --override configs/occlusion/block.yaml \
  --override configs/ablations/deit_patch8.yaml
```

The example **runs a scratch patch-8 model smoke check** and records the requested
data/evaluation settings. Inspection does not read the manifest, select subsets,
or apply occlusion. `occlusion_applied: false` in its report makes that explicit.
Manifest training now consumes the dataset presets. Occlusion presets still
configure later evaluation masking. `scripts/prepare_dataset.py` remains unchanged.

| Preset | Selection |
| --- | --- |
| `configs/data/full.yaml` | All eligible sources and all training people |
| `configs/data/half.yaml` | 50% of training people |
| `configs/data/quarter.yaml` | 25% of training people |
| `configs/data/fv_usm.yaml` | FV-USM only; combine with a subset preset |
| `configs/occlusion/clean.yaml` | Occlusion disabled |
| `configs/occlusion/block.yaml` | Block masks configured for evaluation |
| `configs/occlusion/scattered.yaml` | Scattered masks configured for evaluation |
| `configs/ablations/deit_patch8.yaml` | DeiT patch-8 with scratch initialization |

`data` also defines manifest split labels, person/identity columns, source/view
filters, subset seeds, and database-stratified nested person subsets. Existing
prepared train/validation/test assignments are preserved (`existing_manifest`);
subset fractions affect training people only. The original preparation pipeline
uses 60/20/20 per database. Changing these configs does not repartition images.

`occlusion` exposes enabled state, types, fractions, placement count, seed,
scattered grid, target split, fill value, and masked-area definition. Defaults
follow the plan: clean gallery, masked test probes, normalized zero fill,
valid-content area, and five placements at 10/25/40/60%. Core training stays clean.

## Training, checkpoints, and matching

The core path is now **config -> model -> train -> checkpoint -> embeddings ->
gallery matching**. Dataset preparation is outside this code. Training consumes
any re-iterable PyTorch loader yielding `(images, labels)`: normalized float
images `[B,3,H,W]` and contiguous training identity labels `[B]` of dtype int64.
Supply `model.num_classes` from the training identities. Batches should contain
at least two identities and two acquisitions per identity for useful triplet
mining. Invalid triplet anchors are skipped; cross-entropy still trains them.

```python
from src.config import load_config
from src.training import train

config = load_config("configs/experiments/deit_tiny.yaml",
                     {"model": {"num_classes": training_identity_count}})
model, history = train(config, train_loader, "checkpoints/my-run")
# Resume with the same model/training settings and compatible loader:
model, history = train(config, train_loader, "checkpoints/my-run",
                       resume="checkpoints/my-run/latest.pt")
```

The loop uses cross-entropy plus batch-hard Euclidean triplet loss on normalized
embeddings, AdamW, transfer backbone/head learning rates, warmup/cosine decay,
gradient clipping, optional head-only warmup, and CUDA mixed precision. CPU runs
use float32. Each physical batch is one optimizer update and one mining pool.
The function runs one seed (`runtime.seed`); `training.seeds` remains the planned
multi-run grid. The external loader is responsible for sampling and transforms;
Manifest training uses these P/K settings through PKBatchSampler (see below).

Every epoch writes `latest.pt`, `history.json`, and `resolved-config.yaml`.
Checkpoints contain model, optimizer, scheduler, scaler, epoch/history, RNG state,
and loader generator/sampler state when available. Saving replaces a temporary
file atomically. Resume is at epoch boundaries, with the same batches, data,
transforms and loader settings. Exact resume is tested with a shuffled loader
using its own generator and `num_workers=0` on CPU; worker/prefetch state and
mid-epoch resume are outside this implementation. Loading a checkpoint rebuilds
the architecture offline, then loads all trained weights strictly.

Optionally pass `validate(model)` to `train`. It must use validation embeddings
and return `{"fnmr": ..., "rank1": ...}`, with macro FNMR at the validation-only
calibrated FMR and macro closed-set rank-1. The loop saves `best.pt` for lowest
FNMR, breaking ties with higher rank-1. Without that callback, it saves latest
only, without claiming a best model. Use make_validator from src/evaluation.py
for the supplied-protocol validation path described below. Protocol construction
remains external.

For a synthetic one-step check, or an already-prepared tensor-batch bundle:

```bash
uv run python scripts/train.py --config configs/experiments/deit_tiny.yaml \
  --output checkpoints/smoke --dry-run

# batches.pt is torch.save([(images, labels), ...], path), prepared externally.
# Set model.num_classes in the config or a YAML override first.
uv run python scripts/train.py --config configs/experiments/deit_tiny.yaml \
  --output checkpoints/my-run --batches /private/path/batches.pt
```

Use a fresh output directory for each run; rerunning an existing run requires
`--resume`. The dry run uses synthetic tensors, scratch weights, and a temporary
two-class head for one epoch. It measures execution, not real recognition.
The small tensor-bundle CLI loads batches in memory; use the Python loader API
for real training. No dataset scanning or preprocessing happens in either path.

```python
from src.checkpoints import load_model
from src.inference import encode, enroll, match

model, checkpoint = load_model("checkpoints/my-run/latest.pt", device="cpu")
z = encode(model, preprocessed_images)
# Identity strings are stable finger IDs; enrollment never uses training logits.
enroll("checkpoints/my-run/latest.pt", gallery_batches, "runs/gallery.pt")
results = match("checkpoints/my-run/latest.pt", probe_images, "runs/gallery.pt",
                threshold=validation_threshold)
```

`gallery_batches` yields `(images, [stable_identity_string, ...])`. The gallery
stores normalized embeddings and the checkpoint hash. Matching rejects a gallery
from another checkpoint, uses cosine similarity, and breaks score ties by sorted
identity. `threshold=None` is closed-set nearest-neighbor matching; a supplied
validation-calibrated threshold enables rejection (`identity: null`). Equality is
accepted. The evaluation module below supplies checkpoint-bound calibration
artifacts with separate database thresholds. Use the same externally prepared normalization, size, and
channel handling for training, enrollment, and probes.

The same operations are available for externally saved tensors:

```bash
# --input contains a saved list of (images, identity_strings) batches.
uv run python scripts/infer.py enroll --checkpoint checkpoints/my-run/latest.pt \
  --input /private/path/gallery-batches.pt --gallery runs/gallery.pt

# --input contains a saved [B,3,H,W] probe tensor; omitting threshold is closed-set.
uv run python scripts/infer.py match --checkpoint checkpoints/my-run/latest.pt \
  --input /private/path/probes.pt --gallery runs/gallery.pt
```

Grayscale conversion, resizing, normalization and padding now use the shared
preprocessing described below. Occlusion and optional contrast enhancement remain
separate explicit transforms/ablations. Prepared tensor inputs are still supported. This completes the requested model lifecycle;
extended metrics/reporting, experiment orchestration, explanation/latency studies,
and subdivision from the broader plan remain future work.

## Weights & Biases and Hugging Face credentials

Copy `.env.example` to `.env`, then fill in `HF_TOKEN` and `WANDB_API_KEY` as
needed. Optionally set `WANDB_PROJECT` and `WANDB_ENTITY` for your W&B project/team.
Tokens stay in the environment, never in YAML configs or checkpoints. The Hub
uses `HF_TOKEN` for authenticated model downloads; public checkpoints also work
without it. See the [Hub environment-variable documentation](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables).

W&B logging is off by default. Enable it with the tracking override and let uv
load `.env` **before Python imports the libraries**:

```bash
uv run --env-file .env python scripts/train.py \
  --config configs/experiments/deit_tiny.yaml \
  --override configs/tracking/wandb.yaml \
  --output checkpoints/wandb-smoke --dry-run
```

Use `--override configs/tracking/offline.yaml` to test without uploading or
providing an API key. `WANDB_MODE=disabled` also disables the SDK; when YAML mode
is null, `WANDB_MODE` controls online/offline/disabled behavior. An explicit mode
in a YAML override takes precedence. Exported environment variables also work
with the Python API; `.env` is loaded by the `uv --env-file` command, not by the
training functions themselves.

Each epoch logs losses, both learning rates, update/exposure counts, time, and
validation metrics when provided. The run also stores model/training settings,
seed/device and parameter counts. Dataset paths, biometric images, identity
lists and checkpoints are not uploaded by this integration. Code/Git capture and
console capture are disabled. Project/entity environment variables override YAML
for new runs; `tracking.name` and `tracking.tags` can label runs.

`wandb-run.json` in the checkpoint directory records the run ID and URL. Resuming
into the same directory uses that ID and project/entity for the same online run.
Offline mode writes local run files; W&B does not append to an existing offline
run when resuming. The context manager finishes a run on success or failure.

W&B credentials and modes follow the SDK's
[environment variables](https://github.com/wandb/wandb/blob/main/wandb/env.py).

## Validation, calibration, and evaluation

`src/evaluation.py` evaluates externally prepared gallery/probe protocols. It
reports each database and macro averages for verification FMR/FNMR, closed-set
rank-1/rank-5, known-probe correct-and-accepted rate (DIR), unknown-probe FPIR,
and unknown rejection. Pairwise FMR and search FPIR have different denominators.
Counts and empirical FMR resolution accompany the rates. Missing denominators
produce JSON null; rank-5 is null when the gallery has fewer than five identities.
Macro averages include databases with a defined value for each metric.

A protocol bundle saved with `torch.save(bundle, path)` has this structure:

```python
bundle = {
    "split": "val",  # "test" only for final evaluation
    "protocol_id": "frozen-validation-protocol-v1",
    "preprocessing_id": "grayscale-letterbox224-imagenet-v1",
    "databases": {
        "fv_usm": {
            "gallery": {
                "images": gallery_images,       # normalized [G,3,H,W] tensors
                "identities": gallery_finger_ids,  # stable string IDs; one row per finger
                "sample_keys": gallery_sample_keys,
            },
            "probes": {
                "images": probe_images,
                "identities": probe_finger_ids,  # includes unknown fingers for open-set metrics
                "sample_keys": probe_sample_keys,
            },
            "pairs": verification_pairs,  # int64 [N,2]: (probe index, gallery index)
        },
    },
}
```

Sample keys must be unique and gallery/probe acquisitions disjoint. Known probes
have identities present in the gallery; unknown probes do not. Verification
pairs are fixed externally before scoring and may include unknown fingers as
impostors. Calibration needs genuine and impostor pairs in every database.
Do not omit same-person/different-finger impostors or add cross-database pairs.
Database filtering, person-disjoint splits, session rules, decoded-image duplicate
checks, and choosing these assignments remain external preparation responsibilities.
No protocol generator or dataset scan is added by this step.

For cached embeddings, replace each `images` field with normalized
`embeddings: [N,D]` and add `checkpoint_sha256` at the bundle root. The CLI checks
that hash against the checkpoint. Image bundles are embedded using the selected
checkpoint. `preprocessing_id` is your stable identifier for the full external
transform/settings; change it when preprocessing changes. Protocol IDs must also
change when sample assignments or pairs change. IDs describe provenance supplied
by the caller; they do not inspect or enforce the external transforms themselves.

Train with a prepared validation **image** bundle:

```bash
uv run python scripts/train.py --config configs/experiments/deit_tiny.yaml \
  --batches /private/train-batches.pt --validation /private/validation-protocol.pt \
  --output checkpoints/my-run
```

Set `model.num_classes` in YAML before real training. The Python equivalent is
`train(config, train_loader, output, validate=make_validator(validation_bundle))`.
The callback re-embeds the fixed validation images every epoch, calibrates to the
configured target FMR (default 0.01), and returns macro FNMR/rank-1 for `best.pt`
selection. It rejects test bundles and precomputed embeddings from a previous
model. The same validation pool supplies selection and calibration; that reuse,
target FMR, protocol ID, and preprocessing ID are recorded in the checkpoint.
Resume rejects changes to this validation metadata.

After training, calibrate the selected checkpoint once, then evaluate it:

```bash
uv run python scripts/evaluate.py --mode calibrate --split val \
  --checkpoint checkpoints/my-run/best.pt --input /private/validation-protocol.pt \
  --target-fmr 0.01 --output runs/my-run/calibration.json

uv run python scripts/evaluate.py --mode evaluate --split test \
  --checkpoint checkpoints/my-run/best.pt --input /private/test-protocol.pt \
  --calibration runs/my-run/calibration.json --output runs/my-run/test-metrics.json
```

Calibration accepts validation only. Acceptance is `score >= threshold`; threshold
ties are conservative so achieved validation FMR never exceeds the target. If no
false accepts are allowed, the threshold is above the largest impostor score,
even when that score is 1. Scores use float64 comparisons consistently across
calibration, evaluation, and calibrated inference. A threshold with zero allowed
false accepts is valid even with few pairs; the reported pair count/resolution
shows how much evidence is available at the target operating point.

Calibration JSON records its checkpoint hash, validation protocol, preprocessing,
score convention, and per-database thresholds/counts. Evaluation rejects a wrong
checkpoint, changed preprocessing ID, or missing database threshold, and applies
the saved thresholds unchanged. Artifact/report writes refuse existing paths.
Validation and test protocol IDs may differ; evaluation never recalibrates.

For inference with the same artifact, enroll with `--preprocessing-id` matching
the protocol, then supply calibration instead of a hand-written threshold:

```bash
uv run python scripts/infer.py enroll --checkpoint checkpoints/my-run/best.pt \
  --input /private/gallery-batches.pt --gallery runs/my-run/gallery.pt \
  --preprocessing-id grayscale-letterbox224-imagenet-v1

uv run python scripts/infer.py match --checkpoint checkpoints/my-run/best.pt \
  --input /private/probes.pt --gallery runs/my-run/gallery.pt \
  --calibration runs/my-run/calibration.json --database fv_usm \
  --preprocessing-id grayscale-letterbox224-imagenet-v1
```

The current scorer builds a probe-by-gallery cosine matrix. Chunked large-gallery
scoring, ROC/DET/EER, confidence intervals, person-level bootstrap, occlusion
execution, protocol generation and publication reports remain later work.
Synthetic tests cover training -> best checkpoint -> calibration -> enrollment ->
matching -> test metrics; their values are fixtures, not real biometric accuracy.

## Training directly from the prepared manifest

When `scripts/train.py` receives neither `--batches` nor `--dry-run`, it now loads
`data.manifest` and constructs the training loader. The original preparation
script and its stored split assignment are unchanged.

```bash
# Audit metadata/files, filters, nested person subsets, labels, and sampling.
uv run python scripts/inspect_data.py --config configs/experiments/deit_tiny.yaml

# Train on the nested quarter of eligible training people; classes are inferred.
uv run python scripts/train.py --config configs/experiments/deit_tiny.yaml \
  --override configs/data/quarter.yaml --output checkpoints/deit-quarter

# Add --validation /private/validation-protocol.pt when that protocol is prepared.
# Training without it saves latest.pt; it does not claim validation-selected best.pt.
```

`src/data.py` validates required manifest metadata, person/finger/pixel-hash
separation across all splits, identity/person/database consistency, paths inside
the prepared root, and file existence. These checks run before source/view
filtering. When `summary.json` exists, its split seed and image totals must agree
with config/manifest. Counts after filtering come from the manifest itself.
Image bytes are checked against the stored SHA256 every time they are loaded.
The pixel hashes supplied by the preparation pipeline are checked for split
leakage; the loader does not silently repair, deduplicate, or resplit the manifest.

Core filters retain `finger_vein_database/raw`, `mmcbnu/ROIs`,
`fv_usm/extractedvein`, and `thu/FV2`. `data.sources` can choose a subset of those
sources. NUPT remains excluded until authoritative person mapping is available.
Changing core view policy or relabeling train as validation is rejected.

The 25/50/100% training subsets use a fixed per-database hash ordering of people
and `data.subset_seed`, with rounded-up person counts. They retain every eligible
finger and acquisition of selected people, independent of model, row order, or
training seed. Validation/test membership is unaffected. `data.subset_fraction`
selects the active subset; class labels are contiguous and built from that
subset's stable finger identities. A configured `model.num_classes` must agree;
null is inferred automatically.

`PKBatchSampler` rotates databases in sorted round-robin order. Every physical
batch contains distinct finger identities from one database. For each finger it
draws different source acquisitions and decoded pixel hashes without replacement.
P is bounded by available eligible fingers; K is bounded by acquisitions available
for the chosen fingers. Both remain at least two. Single-acquisition fingers and
duplicate acquisitions are excluded from sampling and counted in its audit;
the dataset and class mapping still retain those rows/identities. A database
without two eligible fingers fails explicitly rather than disappearing silently.

Within an epoch, eligible fingers are shuffled and covered once; the final
partial group is filled with other distinct fingers from the same database.
Acquisitions may be reused in different batches. This is an identity pass, not a
claim that every image is seen each epoch. `training.batches_per_epoch: null`
uses that full schedule; set a positive cap explicitly for a short pilot.
`data.sampler_seed` and the epoch determine batching, independently of the subset
seed. The initial loader uses `num_workers=0` for reproducible resume.

Private artifacts under `data.artifact_dir` (default ignored `runs/data/`) include
`audit.json`, `subsets.json`, and `class-mapping.json`. Resolved configs/checkpoints
record manifest/filter/subset/class-map/sampler/preprocessing fingerprints and
relevant seeds. Checkpoints also contain the class mapping and the state of the
actual batch sampler. Resume rejects changed provenance, mapping, sampling policy,
or training seed. Source data files are never modified.

The dataset reuses `prepare_image` for grayscale repetition, aspect-preserving
resize, normalization and padding. `dataset.sample(index)` exposes the image,
valid-content mask, geometry and stable metadata. Integer labels are provided
only for training; validation/test code must keep stable identity strings.
Training-only random augmentation is now part of the shared preprocessing below.
Frozen evaluation protocol generation and manifest-to-calibrated-evaluation
integration remain the next steps.

## Shared preprocessing for training and image inference

`src/preprocessing.py` is the single implementation for the manifest loader,
model inspection, image enrollment/matching, and raw-image evaluation protocols.
`resolve_preprocessing` resolves normalization and interpolation from the named
timm checkpoint for both scratch and ImageNet initialization. The resolved
contract is saved in the config and checkpoint, including its fingerprint.
Checkpoint loading restores those saved settings for inference.

The deterministic sequence is EXIF orientation -> grayscale -> aspect-preserving
resize -> repeat into three channels -> checkpoint normalization -> symmetric
letterbox padding. Padding is zero in normalized space. The returned boolean
content mask excludes padding and any empty area introduced by training geometry;
it describes valid image content, not anatomical vein segmentation. Normalized
channel values can differ because the checkpoint uses separate channel means/stds.

`prepare_image(image, settings)` returns `(tensor, content_mask, geometry)`.
`prepare_images(paths_or_pil_images, settings)` batches those results.
Geometry records the orientation-corrected original size, actual resized size,
scale per axis, letterbox padding, and any subsequent affine transform. These
are ordered operations: resize/pad first, affine second, including clipping at
the fixed-size output boundary. Photometric factors are recorded separately.

Only `ManifestDataset(..., training=True)` enables stochastic transforms, and it
rejects validation/test rows. Defaults in `configs/base.yaml` are:

```yaml
preprocessing:
  augmentation:
    enabled: true
    rotation_degrees: 5.0
    translation_fraction: 0.05
    brightness: 0.05
    contrast: 0.0
```

Brightness is sampled in [0.95,1.05]. Rotation is within +/-5 degrees and
translation within +/-5% of the output size (rounded to integer pixels). The
image and mask receive the same affine geometry; masks use nearest-neighbor
interpolation and empty output pixels are reset to normalized zero. Evaluation,
validation and inference never sample these parameters, even when augmentation
is enabled in the checkpoint. Training randomness uses the saved torch RNG;
exact epoch-boundary resume is tested with the manifest loader.

Contrast jitter defaults to zero. CLAHE, autocontrast, flips, random crops, MixUp,
CutMix and random erasing are not applied. Contrast enhancement remains a future
explicit ablation. Photometric and geometric stages are separate ordinary code
blocks and can be extended without replacing the shared normalization/letterbox
path. Unsupported options fail rather than silently doing nothing.

Use `--override configs/preprocessing/no_augmentation.yaml` to disable training
randomness. Changing augmentation settings invalidates resume via the saved
augmentation/config fingerprint. The deterministic `preprocessing_id` excludes
training-only randomness, so the extraction identity describes the transform
actually used for enrollment and probes. Changing size, normalization,
interpolation, grayscale, geometry policy or implementation version changes it.

The raw-image CLI uses the saved checkpoint settings automatically:

```bash
# Save embeddings, complete content masks, geometry, and provenance.
uv run python scripts/infer.py encode --checkpoint checkpoints/my-run/latest.pt \
  --image /private/finger.png --output outputs/finger-embedding.pt

# Multiple --image / --identity pairs can enroll a gallery.
uv run python scripts/infer.py enroll --checkpoint checkpoints/my-run/latest.pt \
  --image /private/gallery-a.png --identity finger-a \
  --image /private/gallery-b.png --identity finger-b --gallery runs/gallery.pt

uv run python scripts/infer.py match --checkpoint checkpoints/my-run/latest.pt \
  --image /private/probe.png --gallery runs/gallery.pt
```

`encode_images(model, paths_or_pil_images)` returns embeddings, `content_masks`,
`geometry`, and the computed preprocessing ID. Raw-image matching also returns
per-probe geometry and valid-content pixel counts. Gallery and raw probes must
have the same computed ID; a manual alias cannot override the actual transform.
Calibrated matching still uses `--calibration ... --database ...` and its stored
threshold unchanged. No attention map or vein segmentation is implied by these
masks.

Existing `--input` prepared tensor routes remain available and bypass image
preparation; callers must supply tensors matching the checkpoint transform.
For evaluation protocols, `images` may now be either prepared tensors or a list
of image path **strings**. With paths, use the checkpoint's computed preprocessing
ID in the bundle; the evaluator prepares them identically to inference and
rejects an ID mismatch. Protocol/sample selection remains external.
