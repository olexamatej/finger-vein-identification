"""Relocate dataset files without rewriting frozen checkpoints or scientific artifacts."""
from copy import deepcopy
from pathlib import Path


def relocate_data(config, root=None, manifest=None):
    """Return a runtime view of a saved configuration with environmental paths replaced.

    Only data.root/data.manifest change. Pixel hashes, protocol row identities, model
    configuration and all thresholds remain bound to the original artifact hashes.
    The caller must not store this view back into a frozen checkpoint or study plan.
    """
    if manifest is not None and root is None:
        raise ValueError("A relocated manifest requires an explicit relocated data root")
    result = deepcopy(config)
    if root is None:
        return result
    root = Path(root).expanduser().resolve()
    result["data"]["root"] = str(root)
    result["data"]["manifest"] = str(Path(manifest).expanduser().resolve() if manifest is not None
                                      else root / "manifest.csv")
    return result
