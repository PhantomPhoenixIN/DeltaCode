"""Materialize offline annotator checkpoints with file-level provenance."""
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache

from deltacode.pbs import ROOT, atomic_json, file_digest

CONFIG = ROOT / "configs/experiments/annotation_models.json"
MANIFEST = ROOT / "results/annotation_audit/local_models.json"


def acquire(config):
    repository, revision = config["repository"], config["revision"]
    model = {"repository": repository, "revision": revision, "files": {}}
    cache = {name: try_to_load_from_cache(repository, name, revision=revision) for name in config["files"]}
    publisher = {}
    if not all(isinstance(path, str) for path in cache.values()):
        info = HfApi().model_info(repository, revision=revision, files_metadata=True)
        if info.sha != revision:
            raise ValueError(f"Publisher revision mismatch for {repository}")
        publisher = {item.rfilename: item.lfs.sha256 for item in info.siblings if item.lfs}
    for name, cached in cache.items():
        path = Path(cached if isinstance(cached, str) else hf_hub_download(repository, name, revision=revision))
        checksum = file_digest(path)
        if name.endswith(".safetensors"):
            expected = publisher.get(name, path.resolve().name)
            if expected != checksum:
                raise ValueError(f"Weight hash mismatch for {repository}/{name}")
        model["files"][name] = {"path": str(path), "sha256": checksum}
        print(f"verified {repository}@{revision}/{name}", flush=True)
    return model


if __name__ == "__main__":
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text())
    atomic_json(MANIFEST, [acquire(entry) for entry in config])
    print(f"RUN_STATUS=SUCCESS path={MANIFEST}", flush=True)
