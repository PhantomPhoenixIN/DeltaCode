"""Run the blinded rubric using frozen local checkpoints and deterministic decoding."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from annotation_audit import OUTPUT, PROTOCOL, SAMPLE, evaluate, load_sample, payload, score, validate
from deltacode.pbs import ROOT, atomic_json, file_digest

MAX_NEW_TOKENS = 1024


def infer(model, tokenizer, prompt, case, families):
    import torch

    source = json.dumps(payload(case), ensure_ascii=False)
    attempts = []
    for suffix in ("", "\nReturn only the JSON object, with no Markdown fences or prose."):
        messages = [{"role": "user", "content": f"{prompt}{suffix}\n\n{source}"}]
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
        if ids.shape[-1] + MAX_NEW_TOKENS > model.config.max_position_embeddings:
            return {"abstain": True, "reason": "Prompt exceeds declared context budget", "events": []}, attempts
        with torch.inference_mode():
            tokens = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                    max_new_tokens=MAX_NEW_TOKENS,
                                    pad_token_id=tokenizer.eos_token_id)
        response = tokenizer.decode(tokens[0, ids.shape[-1]:], skip_special_tokens=True).strip()
        attempts.append(response)
        try:
            if response.startswith("```") and response.endswith("```"):
                response = response.split("\n", 1)[1].rsplit("```", 1)[0]
            label = json.loads(response)
            validate(label, case, families)
            return label, attempts
        except (ValueError, IndexError):
            continue
    return {"abstain": True, "reason": "Model response failed schema or source-grounding checks", "events": []}, attempts


def annotate_model(metadata, cases, directory, prompt, families):
    identity = metadata["repository"] + "@" + metadata["revision"]
    prefix = hashlib.sha256(identity.encode()).hexdigest()[:12]
    paths = [directory / f"{prefix}-{index:03d}.json" for index in range(len(cases))]
    if not all(path.is_file() for path in paths):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"loading {identity} remaining={sum(not path.is_file() for path in paths)}", flush=True)
        model_path = Path(metadata["files"]["config.json"]["path"]).parent
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=False, local_files_only=True,
                                                    use_safetensors=True, torch_dtype=torch.float16).eval().to("cuda")
        for case, path in zip(cases, paths, strict=True):
            if path.is_file():
                continue
            label, raw = infer(model, tokenizer, prompt, case, families)
            atomic_json(path, {"model": identity, "case": case["review_id"], "label": label, "raw_attempts": raw})
            print(f"model={identity} case={case['review_id']} abstain={label['abstain']}", flush=True)
        del model
        torch.cuda.empty_cache()
    entries = [json.loads(path.read_text()) for path in paths]
    for entry, case in zip(entries, cases, strict=True):
        if entry["model"] != identity or entry["case"] != case["review_id"]:
            raise ValueError("Cached label provenance mismatch")
    return entries


def run():
    import torch
    import transformers

    protocol = json.loads(PROTOCOL.read_text())
    if file_digest(SAMPLE) != protocol["sample_sha256"]:
        raise ValueError("Frozen sample hash mismatch")
    cases = load_sample(SAMPLE)
    if len(cases) != 200 or len({row["review_id"] for row in cases}) != 200:
        raise ValueError("Expected 200 distinct cases")
    manifest = OUTPUT / "local_models.json"
    models = json.loads(manifest.read_text())
    if len(models) != 2 or len({model["repository"] for model in models}) != 2:
        raise ValueError("Expected two distinct model repositories")
    provenance = {
        "method": "two_local_language_models", "human_annotators": 0, "models": models,
        "protocol_sha256": file_digest(PROTOCOL), "sample_sha256": file_digest(SAMPLE),
        "runner_sha256": file_digest(Path(__file__)), "validation_sha256": file_digest(Path(__file__).with_name("annotation_audit.py")),
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0), "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy fp16",
    }
    key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    directory = OUTPUT / key
    directory.mkdir(exist_ok=True)
    families = protocol["families"]
    prompt = protocol["prompt"] + "\n" + json.dumps(families)
    for model in models:
        annotate_model(model, cases, directory, prompt, families)
    atomic_json(directory / "provenance.json", provenance)
    subprocess.run([str(ROOT / ".venv/bin/python"), __file__, str(directory)], check=True)


def evaluate_cached(directory):
    provenance = json.loads((directory / "provenance.json").read_text())
    protocol = json.loads(PROTOCOL.read_text())
    cases = load_sample(SAMPLE)
    families = protocol["families"]
    if file_digest(PROTOCOL) != provenance["protocol_sha256"] or file_digest(SAMPLE) != provenance["sample_sha256"]:
        raise ValueError("Cached annotations no longer match the protocol or sample")
    labels = []
    for model in provenance["models"]:
        identity = model["repository"] + "@" + model["revision"]
        prefix = hashlib.sha256(identity.encode()).hexdigest()[:12]
        entries = [json.loads((directory / f"{prefix}-{index:03d}.json").read_text())
                   for index in range(len(cases))]
        if any(entry["model"] != identity or entry["case"] != case["review_id"]
               for entry, case in zip(entries, cases, strict=True)):
            raise ValueError("Cached annotation provenance mismatch")
        labels.append(entries)
    rows = evaluate(cases, zip(*labels, strict=True), families)
    report = {
        **provenance, "pbs_job": os.getenv("PBS_JOBID"),
        "extractor_sha256": file_digest(ROOT / "src/deltacode/representation.py"),
        "overall": score(rows), "case_results": rows,
        "by_language": {language: score([row for row in rows if row["language"] == language])
                        for language in sorted({row["language"] for row in rows})},
    }
    atomic_json(directory / "evaluation.json", report)
    atomic_json(OUTPUT / "local_evaluation.json", {"path": str(directory / "evaluation.json"), "overall": report["overall"]})
    print(f"RUN_STATUS=SUCCESS path={directory / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        evaluate_cached(Path(sys.argv[1]))
    else:
        run()
