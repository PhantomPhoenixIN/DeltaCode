#!/usr/bin/env python3
"""Verify a restored DeltaCode result payload and its inventory.

This checker is intentionally independent of the manuscript.  It validates
file hashes from the release inventory, confirms that every recorded result has
an Excel mapping (or an explicit binary-array catalog entry), and refuses paths
that escape the supplied result root.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True,
                    help="restored payload root")
    ap.add_argument("--inventory", type=Path, default=None)
    ap.add_argument("--excel-manifest", type=Path, default=None)
    args = ap.parse_args()
    root = args.root.resolve()
    inv_path = args.inventory or root / "reproducibility" / "results_inventory.json"
    excel_path = args.excel_manifest or root / "reproducibility" / "excel_manifest.json"
    inventory = json.loads(inv_path.read_text())
    records = inventory.get("files", inventory) if isinstance(inventory, dict) else inventory
    excel = {r["path"]: r for r in json.loads(excel_path.read_text())} if excel_path.exists() else {}
    checked = missing = bad = 0
    for rec in records:
        rel = Path(rec["path"])
        target = (root / rel).resolve()
        if root not in target.parents and target != root:
            raise SystemExit(f"path escapes root: {rel}")
        if not target.exists():
            missing += 1
            continue
        checked += 1
        expected = rec.get("sha256")
        if expected and sha256(target) != expected:
            bad += 1
        if rec.get("excel") and rel.as_posix() not in excel:
            raise SystemExit(f"missing Excel mapping: {rel}")
    print(json.dumps({"records": len(records), "checked": checked,
                      "missing": missing, "hash_mismatches": bad,
                      "excel_mappings": len(excel)}, indent=2))
    return 1 if missing or bad else 0

if __name__ == "__main__":
    raise SystemExit(main())
