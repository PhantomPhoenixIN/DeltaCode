import json
from pathlib import Path

result = json.loads(Path("results/gpu_diagnostic.json").read_text())
assert result["cuda_build"] and result["vram_bytes"] > 0 and result["device"]
path = Path("results/gpu_diagnostic_cpu_validation.json")
temporary = path.with_suffix(".partial")
temporary.write_text(json.dumps({"validated": True, **result}, indent=2))
temporary.replace(path)
