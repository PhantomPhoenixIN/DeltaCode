"""Acquire three fixed SWE-bench Verified RAG submissions and their outcome files."""
import base64
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
import tempfile
from urllib.request import urlopen

REVISION = "40f164d5b8f1d249bf95a6df8b74b577fd8e519d"
DATA_REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
RUNS = {"openai": "20240402_rag_gpt4", "anthropic": "20240402_rag_claude3opus",
        "meta": "20231010_rag_swellama13b"}
TARGET = Path("content/datasets/swe_verified")


def get(url):
    with urlopen(url, timeout=45) as response:
        return response.read()


def acquire():
    TARGET.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as temp:
        staging = Path(temp)
        data = get("https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/"
                   f"resolve/{DATA_REVISION}/data/test-00000-of-00001.parquet")
        (staging / "verified.parquet").write_bytes(data)
        for family, run in RUNS.items():
            print(family, run, flush=True)
            for source, suffix in (("metadata.yaml", "yaml"), ("results/results.json", "json")):
                url = ("https://api.github.com/repos/SWE-bench/experiments/contents/evaluation/"
                       f"verified/{run}/{source}?ref={REVISION}")
                body = json.loads(get(url))
                (staging / f"{family}.{suffix}").write_bytes(base64.b64decode(body["content"]))
            url = f"https://swe-bench-submissions.s3.amazonaws.com/verified/{run}/all_preds.jsonl"
            body = get(url)
            if not all(isinstance(json.loads(line), dict) for line in body.splitlines() if line):
                raise ValueError(f"Invalid predictions for {family}")
            (staging / f"{family}.jsonl").write_bytes(body)
        digests = {}
        for source in sorted(staging.iterdir()):
            tmp = TARGET / (source.name + ".partial")
            copyfile(source, tmp)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Copy mismatch {source.name}")
            tmp.replace(TARGET / source.name)
            digests[source.name] = digest
        (TARGET / "manifest.json").write_text(json.dumps({
            "experiments_revision": REVISION, "verified_revision": DATA_REVISION,
            "runs": RUNS, "sha256": digests}, indent=2))


if __name__ == "__main__":
    acquire()
