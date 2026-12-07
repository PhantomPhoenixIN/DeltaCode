"""Verify public model metadata without downloading weights."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from urllib.request import urlopen

from deltacode.pbs import ROOT, atomic_json

MODELS = (
    "microsoft/codebert-base", "microsoft/graphcodebert-base", "microsoft/unixcoder-base",
    "Salesforce/codet5-small", "Salesforce/codet5-base", "Salesforce/codet5p-110m-embedding",
    "jinaai/jina-code-embeddings-0.5b", "jinaai/jina-code-embeddings-1.5b",
    "Salesforce/SFR-Embedding-Code-2B_R", "Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-4B",
    "Qwen/Qwen3-Embedding-8B", "Qwen/Qwen2.5-Coder-1.5B", "Qwen/Qwen2.5-Coder-7B",
    "Qwen/Qwen2.5-Coder-14B", "Qwen/Qwen2.5-Coder-32B",
)


def check(model):
    url = f"https://huggingface.co/api/models/{model}"
    try:
        with urlopen(url, timeout=20) as response:
            data = json.load(response)
    except OSError as error:
        return {"model": model, "metadata": "failed", "reason": str(error), "source": url}
    return {"model": model, "metadata": "retrieved", "source": url, "revision": data["sha"],
            "license": (data.get("cardData") or {}).get("license"), "gated": data.get("gated"),
            "library": data.get("library_name"), "files": [x["rfilename"] for x in data.get("siblings", [])]}


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=5) as pool:
        models = list(pool.map(check, MODELS))
    atomic_json(ROOT / "reports/model_registry.json", {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(), "models": models})
