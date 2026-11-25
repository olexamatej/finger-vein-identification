"""Prepared manifest loading, person subsets, and single-database P x K batches."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import random

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from src.caching import cache_root
from src.preprocessing import prepare_image, preprocessing_id, resolve_preprocessing

REQUIRED_COLUMNS = ("archive", "member", "database", "subject", "finger", "view", "session",
                    "identity", "group", "split", "path", "sha256", "pixel_sha256", "width", "height", "mode")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def counts(rows):
    result = {}
    for database, split in sorted({(r["database"], r["split"]) for r in rows}):
        selected = [r for r in rows if r["database"] == database and r["split"] == split]
        result.setdefault(database, {})[split] = {"images": len(selected),
            "people": len({r["group"] for r in selected}), "identities": len({r["identity"] for r in selected})}
    return result


def read_manifest(settings):
    root, path = Path(settings["root"]).resolve(), Path(settings["manifest"])
    if not path.is_file():
        raise FileNotFoundError(f"Prepared manifest missing: {path}. Prepare data explicitly; no automatic resplitting.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(REQUIRED_COLUMNS) - set(reader.fieldnames or []):
            raise ValueError("Manifest is missing required preparation columns")
        rows = list(reader)
    if not rows:
        raise ValueError("Prepared manifest is empty")
    if settings["split_policy"] != "existing_manifest" or settings["splits"] != {"train": "train", "validation": "val", "test": "test"}:
        raise ValueError("Keep the prepared train/val/test assignment unchanged")
    owners = {key: {} for key in ("group", "identity", "pixel_sha256")}
    identities, people, pixels, paths = {}, {}, {}, set()
    for line, row in enumerate(rows, 2):
        if any(not row.get(key) for key in REQUIRED_COLUMNS):
            raise ValueError(f"Missing manifest metadata at CSV line {line}")
        split = row["split"]
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown stored split at CSV line {line}")
        for key, seen in owners.items():
            if seen.setdefault(row[key], split) != split:
                raise ValueError(f"Cross-split {key} overlap at CSV line {line}")
        if identities.setdefault(row["identity"], (row["database"], row["group"])) != (row["database"], row["group"]):
            raise ValueError(f"Conflicting identity/person/database metadata at CSV line {line}")
        if people.setdefault(row["group"], row["database"]) != row["database"]:
            raise ValueError(f"Person namespace crosses databases at CSV line {line}")
        if pixels.setdefault(row["pixel_sha256"], row["identity"]) != row["identity"]:
            raise ValueError(f"Identical pixels have conflicting finger identities at CSV line {line}")
        relative = PurePosixPath(row["path"])
        file_path = (root / row["path"]).resolve()
        if relative.is_absolute() or ".." in relative.parts or "\\" in row["path"] or not file_path.is_relative_to(root):
            raise ValueError(f"Manifest path escapes prepared root at CSV line {line}")
        if file_path in paths:
            raise ValueError(f"Duplicate acquisition path at CSV line {line}")
        paths.add(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing prepared image at CSV line {line}; restore files under {root}")
        if int(row["width"]) < 1 or int(row["height"]) < 1:
            raise ValueError(f"Invalid image dimensions at CSV line {line}")
    summary_path = path.parent / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary.get("seed") != settings["split_seed"]:
            raise ValueError("Prepared summary split seed disagrees with data.split_seed; do not resplit implicitly")
        actual = Counter(r["split"] for r in rows)
        if any(summary["splits"][split]["images"] != actual[split] for split in ("train", "val", "test")):
            raise ValueError("Prepared summary and manifest image counts disagree")
    # Fixed core view policy; arbitrary source subsets may be selected in YAML.
    views = {"finger_vein_database": "raw", "mmcbnu": "ROIs", "fv_usm": "extractedvein", "thu": "FV2"}
    sources = settings["sources"]
    if not sources or set(sources) - views.keys() or not settings["exclude_nupt"]:
        raise ValueError("Select eligible vein sources only; NUPT needs authoritative person metadata first")
    if (settings["mmcbnu_view"], settings["fv_usm_view"], settings["thu_view"]) != ("ROIs", "extractedvein", "FV2"):
        raise ValueError("Core views must be MMCBNU ROIs, FV-USM extractedvein, THU FV2")
    if settings["person_column"] != "group" or settings["identity_column"] != "identity":
        raise ValueError("Use manifest group for people and identity for fingers")
    filtered, exclusions = [], Counter()
    for row in rows:
        reason = ("source_filter" if row["database"] not in sources else
                  "alternative_view" if row["view"] != views[row["database"]] else None)
        if reason:
            exclusions[reason] += 1
        else:
            filtered.append(row)
    if not filtered:
        raise ValueError("No eligible images after source/view filtering")
    filtered.sort(key=lambda r: (r["database"], r["identity"], r["path"]))
    audit = {"manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "filter_id": fingerprint({"sources": sorted(sources), "views": views}),
             "summary_checked": summary_path.exists(), "raw_counts": counts(rows),
             "filtered_counts": counts(filtered), "exclusions": dict(exclusions)}
    return filtered, audit


def person_subsets(rows, settings):
    if settings["subset_unit"] != "person" or settings["stratify_by"] != "database" or not settings["nested_subsets"]:
        raise ValueError("Use nested person subsets stratified by database")
    seed = settings["subset_seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("subset_seed must be an integer in [0,2**32)")
    groups = defaultdict(set)
    for row in rows:
        if row["split"] == "train":
            groups[row["database"]].add(row["group"])
    fractions = sorted({float(f) for f in [settings["subset_fraction"], *settings["subset_fractions"]]})
    if not all(0 < f <= 1 for f in fractions):
        raise ValueError("Subset fractions must be in (0,1]")
    # Hash ordering is independent of file order, model choice, and training seed.
    ordered = {db: sorted(values, key=lambda group: (fingerprint([seed, db, group]), group))
               for db, values in sorted(groups.items())}
    return {str(f): {db: people[:max(1, math.ceil(f * len(people)))] for db, people in ordered.items()}
            for f in fractions}


class ManifestDataset(Dataset):
    def __init__(self, rows, root, preprocessing, class_mapping=None, *, training=False, with_masks=False):
        if training and any(row["split"] != "train" for row in rows):
            raise ValueError("Random augmentation is allowed only for train rows")
        self.training = training
        self.with_masks = with_masks
        self.rows, self.root = rows, Path(root)
        self.preprocessing, self.class_mapping = preprocessing, class_mapping
        self.cache_statistics = {"hits": 0, "misses": 0, "writes": 0, "skipped": 0}

    def __len__(self):
        return len(self.rows)

    def sample(self, index, *, generator=None):
        row = self.rows[index]
        content = (self.root / row["path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise ValueError("Prepared image bytes no longer match the manifest SHA256")
        sample_key = fingerprint([row["archive"], row["member"]])
        cache = None if self.training else cache_root()
        value = None
        identity = {"version": 1, "source_sha256": row["sha256"], "pixel_sha256": row["pixel_sha256"],
                    "sample_key": sample_key, "preprocessing_id": preprocessing_id(self.preprocessing)}
        if cache is not None:
            from src.caching import read, validate_prepared
            value = read(cache[0], "preprocessed-v1", identity)
            if value is not None:
                validate_prepared(value, self.preprocessing)
                self.cache_statistics["hits"] += 1
                tensor, mask, geometry = value["image"], value["content_mask"], value["geometry"]
            else:
                self.cache_statistics["misses"] += 1
        if cache is None or value is None:
            with Image.open(io.BytesIO(content)) as image:
                tensor, mask, geometry = prepare_image(image, self.preprocessing, training=self.training,
                                                       generator=generator, view=row.get("view"))
        if cache is not None and value is None:
            from src.caching import write
            stored = write(*cache, "preprocessed-v1", identity,
                           {"image": tensor, "content_mask": mask, "geometry": geometry})
            self.cache_statistics["writes" if stored else "skipped"] += 1
        return {"image": tensor, "content_mask": mask, "geometry": geometry,
                **{key: row[key] for key in ("identity", "group", "database", "session", "pixel_sha256")},
                "sample_key": sample_key, "source_sha256": row["sha256"]}

    def __getitem__(self, index):
        if self.class_mapping is None:
            raise ValueError("Only training uses integer class labels; use sample() for validation/test metadata")
        generator = None
        if isinstance(index, tuple):
            index, seed = index
            generator = torch.Generator().manual_seed(seed)
        row = self.rows[index]
        sample = self.sample(index, generator=generator)
        result = (sample["image"], self.class_mapping[row["identity"]])
        return (*result, sample["content_mask"], sample["sample_key"]) if self.with_masks else result


class PKBatchSampler(Sampler):
    """P x K batch sampler with single-database round-robin or cross-database mixing."""
    def __init__(self, rows, p=16, k=4, seed=42, max_batches=None, *, augmentation_seed=None,
                 batch_mixing="single_database"):
        if type(p) is not int or type(k) is not int or min(p, k) < 2:
            raise ValueError("P and K must be integers >= 2")
        if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
            raise ValueError("batches_per_epoch must be null or a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("sampler_seed must be an integer in [0,2**32)")
        if batch_mixing not in ("single_database", "mixed_databases"):
            raise ValueError("batch_mixing must be single_database or mixed_databases")
        self.p, self.k, self.seed, self.max_batches, self.epoch = p, k, seed, max_batches, 0
        self.batch_mixing = batch_mixing
        self.rows = rows
        self.augmentation_seed = augmentation_seed
        self.last_usage = None
        by_identity = defaultdict(list)
        for index, row in enumerate(rows):
            if row["split"] != "train":
                raise ValueError("The training sampler may only read train rows")
            by_identity[(row["database"], row["identity"])].append(index)
        self.databases, excluded, duplicates = {}, Counter(), Counter()
        for (db, identity), indices in sorted(by_identity.items()):
            unique, acquisitions, pixels = [], set(), set()
            for index in sorted(indices, key=lambda i: rows[i]["path"]):
                row = rows[index]
                acquisition = (row["archive"], row["member"])
                if acquisition in acquisitions or row["pixel_sha256"] in pixels:
                    duplicates[db] += 1
                    continue
                unique.append(index)
                acquisitions.add(acquisition)
                pixels.add(row["pixel_sha256"])
            if len(unique) < 2:
                excluded[db] += 1
            else:
                self.databases.setdefault(db, {})[identity] = unique
        if not self.databases or any(len(values) < 2 for values in self.databases.values()) or set(db for db, _ in by_identity) - self.databases.keys():
            raise ValueError("Each training database needs >=2 fingers with >=2 distinct acquisitions; choose a larger subset/source")
        policy = "sorted_database_round_robin" if batch_mixing == "single_database" else "mixed_database_stratified"
        self.metadata = {"policy": policy, "p": p, "k": k, "seed": seed,
                         "max_batches": max_batches, "rows_id": fingerprint(rows),
                         "class_usage_policy": "Classifier retains all train identities; P x K excludes fingers with fewer than two unique acquisitions",
                         "train_identities": len(by_identity),
                         "eligible_identities": sum(len(values) for values in self.databases.values()),
                         "databases": {db: {"eligible_identities": len(values),
                             "p": min(p, len(values)), "k_policy": "min(requested_k, selected_finger_acquisitions)",
                             "excluded_singletons": excluded[db], "excluded_duplicate_acquisitions": duplicates[db]}
                             for db, values in self.databases.items()}}
        if augmentation_seed is not None:
            self.metadata["augmentation_seed"] = augmentation_seed

    def set_epoch(self, epoch):
        self.epoch = epoch

    def state_dict(self):
        return {"epoch": self.epoch, "settings": self.metadata}

    def load_state_dict(self, state):
        if state["settings"] != self.metadata:
            raise ValueError("Sampler resume settings or acquisition fingerprint changed")
        self.epoch = state["epoch"]

    def __len__(self):
        if self.batch_mixing == "mixed_databases":
            total_identities = sum(len(values) for values in self.databases.values())
            p = min(self.p, total_identities)
            total = math.ceil(total_identities / p)
        else:
            total = sum(math.ceil(len(values) / min(self.p, len(values))) for values in self.databases.values())
        return min(total, self.max_batches) if self.max_batches else total

    def _batches(self, epoch):
        rng = random.Random(f"{self.seed}:{epoch}")
        if self.batch_mixing == "mixed_databases":
            # Interleave shuffled identities from every database so each batch sees a balanced
            # multi-database mix (stabilizing BatchNorm while keeping hard same-DB negatives).
            queues = {}
            all_items = []
            for db, fingers in self.databases.items():
                identities = list(fingers)
                rng.shuffle(identities)
                queues[db] = [(db, identity) for identity in identities]
                all_items.extend(queues[db])
            interleaved = []
            db_names = list(queues)
            while any(queues.values()):
                for db in db_names:
                    if queues[db]:
                        interleaved.append(queues[db].pop())
            p = min(self.p, len(interleaved))
            emitted = 0
            for start in range(0, len(interleaved), p):
                selected = interleaved[start:start + p]
                if len(selected) < p:
                    selected_set = set(selected)
                    pool = [item for item in all_items if item not in selected_set]
                    selected = selected + rng.sample(pool, p - len(selected))
                batch = []
                for db, identity in selected:
                    acqs = self.databases[db][identity]
                    k = min(self.k, len(acqs))
                    batch.extend(rng.sample(acqs, k))
                rng.shuffle(batch)
                yield "mixed", batch
                emitted += 1
                if self.max_batches is not None and emitted >= self.max_batches:
                    return
            return
        schedules = {}
        for db, fingers in self.databases.items():
            identities = list(fingers)
            rng.shuffle(identities)
            p = min(self.p, len(identities))
            chunks = []
            for start in range(0, len(identities), p):
                selected = identities[start:start+p]
                if len(selected) < p:
                    selected += rng.sample([i for i in identities if i not in selected], p - len(selected))
                k = min(self.k, *(len(fingers[i]) for i in selected))
                batch = [index for identity in selected for index in rng.sample(fingers[identity], k)]
                rng.shuffle(batch)
                chunks.append(batch)
            schedules[db] = iter(chunks)
        emitted = 0
        while schedules:
            for db in list(schedules):
                batch = next(schedules[db], None)
                if batch is None:
                    del schedules[db]
                    continue
                yield db, batch
                emitted += 1
                if self.max_batches is not None and emitted >= self.max_batches:
                    return

    def _usage(self, batches):
        databases = {}
        identity_exposures = Counter()
        total_batches = 0
        for _tag, batch in batches:
            total_batches += 1
            dbs_in_batch = set()
            for index in batch:
                db = self.rows[index]["database"]
                dbs_in_batch.add(db)
                row = databases.setdefault(db, {"batches": 0, "sampled_acquisitions": 0, "identities": set()})
                row["sampled_acquisitions"] += 1
                identity = self.rows[index]["identity"]
                row["identities"].add(identity)
                identity_exposures[identity] += 1
            for db in dbs_in_batch:
                databases[db]["batches"] += 1
        result = {"batches": total_batches,
                  "sampled_acquisitions": sum(row["sampled_acquisitions"] for row in databases.values()),
                  "identity_image_exposures": dict(sorted(identity_exposures.items())), "databases": {}}
        for db, row in sorted(databases.items()):
            result["databases"][db] = {
                "batches": row["batches"], "sampled_acquisitions": row["sampled_acquisitions"],
                "identities_sampled": len(row["identities"]),
                "eligible_identities": self.metadata["databases"][db]["eligible_identities"]}
        return result

    def planned_usage(self, epoch):
        """Exact full-epoch sampler exposure independently of model/data-loading timing."""
        return self._usage(self._batches(epoch))

    def __iter__(self):
        # Publish observed usage only after a complete epoch. If extraction fails partway,
        # image_exposures in training history, not fetched sample counts, remains authoritative.
        observed = []
        for step, (db, batch) in enumerate(self._batches(self.epoch)):
            observed.append((db, batch))
            if self.augmentation_seed is None:
                yield batch
            else:
                yield [(index, int(fingerprint([self.augmentation_seed, self.epoch, step, index])[:16], 16))
                       for index in batch]
        self.last_usage = self._usage(observed)


def select_training_rows(config):
    from src.config import validate_config
    config = validate_config(config)
    rows, audit = read_manifest(config["data"])
    subsets = person_subsets(rows, config["data"])
    selected = subsets[str(float(config["data"]["subset_fraction"]))]
    people = {person for values in selected.values() for person in values}
    train_rows = [row for row in rows if row["split"] == "train" and row["group"] in people]
    return config, train_rows, audit, subsets


def build_training_loader(config, train_rows, audit, subsets, *, pilot=False):
    """One construction path for labels, sampler, loader and saved provenance."""
    if any(row["split"] != "train" for row in train_rows):
        raise ValueError("Training loader requires training-only rows")
    selected = subsets[str(float(config["data"]["subset_fraction"]))]
    mapping = {identity: label for label, identity in enumerate(sorted({r["identity"] for r in train_rows}))}
    if not mapping:
        raise ValueError("Selected training subset is empty")
    if config["model"]["num_classes"] not in (None, len(mapping)):
        raise ValueError("model.num_classes does not match selected training identities")
    preprocessing = resolve_preprocessing(config["model"], config.get("preprocessing"))
    dataset = ManifestDataset(train_rows, config["data"]["root"], preprocessing, mapping, training=True,
                              with_masks=config["selector"]["mode"] != "none")
    settings = config["training"]
    sampler = PKBatchSampler(train_rows, settings["identities_per_batch"], settings["acquisitions_per_identity"],
                             config["data"]["sampler_seed"], settings.get("batches_per_epoch"),
                             augmentation_seed=config["runtime"]["seed"] if preprocessing["augmentation"]["enabled"] else None,
                             batch_mixing=settings.get("batch_mixing", "single_database"))
    import time
    planning_started = time.perf_counter()
    epoch_zero = sampler.planned_usage(0)
    sampler_planning_seconds = time.perf_counter() - planning_started
    provenance = {**{key: audit[key] for key in ("manifest_sha256", "filter_id")},
                  "subset_id": fingerprint([audit["manifest_sha256"], audit["filter_id"], config["data"]["subset_seed"], selected]),
                  "subset_fraction": float(config["data"]["subset_fraction"]),
                  "class_mapping_id": fingerprint(mapping), "sampler_id": fingerprint(sampler.metadata),
                  "preprocessing_id": preprocessing_id(preprocessing), "augmentation_id": fingerprint(preprocessing["augmentation"]), "subset_seed": config["data"]["subset_seed"],
                  "sampler_seed": config["data"]["sampler_seed"], "split_seed": config["data"]["split_seed"]}
    if pilot:
        provenance["pilot_rows_id"] = fingerprint(train_rows)
    artifact_dir = Path(config["data"]["artifact_dir"]) / fingerprint(provenance)[:20]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    audit.update(selected_counts=counts(train_rows), training_classes=len(mapping),
                 provenance=provenance, sampler=sampler.metadata,
                 sampler_epoch_zero=epoch_zero)
    for name, value in (("audit.json", audit), ("subsets.json", subsets), ("class-mapping.json", mapping)):
        path = artifact_dir / name
        if not path.exists():
            from src.artifacts import write_text_once
            try:
                write_text_once(path, json.dumps(value, sort_keys=True, indent=2) + "\n")
            except FileExistsError:
                pass
        if json.loads(path.read_text()) != value:
            raise ValueError("Existing data artifacts disagree; select a fresh artifact directory")
    config = {**config, "model": {**config["model"], "num_classes": len(mapping)}, "data_provenance": provenance}
    runtime = config["runtime"]
    workers = runtime["num_workers"]
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=workers,
                        persistent_workers=runtime["persistent_workers"] and workers > 0,
                        prefetch_factor=runtime["prefetch_factor"] if workers > 0 else None,
                        pin_memory=runtime["pin_memory"],
                        generator=torch.Generator().manual_seed(config["data"]["sampler_seed"]))
    loader.runtime_observations = {"timings_seconds": {"sampler_epoch_planning": sampler_planning_seconds},
        "dataloader": {"num_workers": workers, "persistent_workers": loader.persistent_workers,
                       "prefetch_factor": loader.prefetch_factor, "pin_memory": loader.pin_memory,
                       "batch_size": settings["identities_per_batch"] * settings["acquisitions_per_identity"]}}
    return config, loader, audit


def make_training_loader(config):
    import time
    started = time.perf_counter()
    config, loader, audit = build_training_loader(*select_training_rows(config))
    # Measured hardware timings are observations, not immutable scientific identity.
    loader.runtime_observations["timings_seconds"]["training_loader_setup"] = time.perf_counter() - started
    loader.runtime_observations["timings_seconds"]["scope"] = "Construction elapsed; sampler planning separately; excludes deployment validation"
    return config, loader, audit
