"""Acquire official pinned encoder files and convert weights using patched CPU PyTorch."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi, snapshot_download
from safetensors.torch import save_file
import torch

MODELS = Path("content/models")


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(name, config):
    revision = config["revision"]
    destination = MODELS / f"{name}-{revision}"
    if (destination / "provenance.json").exists():
        return
    validated = Path("cache/verified_encoder_sources") / f"{name}-{revision}"
    info = HfApi().model_info(config["repository"], revision=revision, files_metadata=True)
    weights = next(item for item in info.siblings if item.rfilename == "pytorch_model.bin")
    if not validated.exists():
        download_cache = Path(os.environ["TMPDIR"]) / "deltacode_encoders_cache"
        source = Path(snapshot_download(config["repository"], revision=revision,
                                        allow_patterns=["*.json", "merges.txt", "pytorch_model.bin"],
                                        cache_dir=download_cache))
        validated.parent.mkdir(parents=True, exist_ok=True)
        copy = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=validated.parent))
        for item in source.iterdir():
            shutil.copyfile(item, copy / item.name)
        if weights.lfs is None or file_sha(copy / weights.rfilename) != weights.lfs.sha256:
            raise ValueError(f"Publisher weight hash mismatch for {name}")
        copy.rename(validated)
    snapshot = validated
    checksum = file_sha(snapshot / weights.rfilename)
    if weights.lfs is None or checksum != weights.lfs.sha256:
        raise ValueError(f"Publisher weight hash mismatch for {name}")
    state = torch.load(snapshot / weights.rfilename, map_location="cpu", weights_only=True)
    if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Unexpected checkpoint state schema")
    temp = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=MODELS))
    for item in snapshot.iterdir():
        if item.suffix == ".json" or item.name == "merges.txt":
            shutil.copyfile(item, temp / item.name)
    save_file({key: value.detach().contiguous().clone() for key, value in state.items()},
              temp / "model.safetensors", metadata={"format": "pt"})
    provenance = {**config, "publisher_weight_sha256": checksum,
                  "converter_torch": torch.__version__,
                  "converted_sha256": file_sha(temp / "model.safetensors")}
    (temp / "provenance.json").write_text(json.dumps(provenance, indent=2))
    temp.rename(destination)
    print(f"{name} converted and validated", flush=True)


if __name__ == "__main__":
    model_config = json.loads(Path("configs/experiments/encoder_revisions.json").read_text())
    for name, config in model_config.items():
        prepare(name, config)
