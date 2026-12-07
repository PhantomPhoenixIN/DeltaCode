"""Freeze a language-balanced agent audit; never inspect extraction outputs."""
import datetime, hashlib, json, platform
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]
OUT=HERE/'annotation/agent_audit'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    OUT.mkdir(exist_ok=True)
    src=HERE/'annotation/private/blinded_cases.jsonl'
    cases=[json.loads(s) for s in src.read_text().splitlines() if s.strip()]
    rng=np.random.default_rng(692064)
    chosen=[]
    for lang in sorted({r['language'] for r in cases}):
        rows=sorted([r for r in cases if r['language']==lang],key=lambda r:r['case_id'])
        chosen.extend(rows[int(i)] for i in sorted(rng.choice(len(rows),10,replace=False)))
    chosen=sorted(chosen,key=lambda r:r['case_id'])
    packet=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in chosen)
    target=OUT/'blinded_cases.jsonl'
    if target.exists() and target.read_text()!=packet:raise ValueError('Frozen sample changed')
    target.write_text(packet)
    protocol={
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'design':'Exploratory agent-assisted natural-edit audit, not human annotation or independent ground truth',
        'selection':'10 cases without replacement per language from existing diversity-enriched 500-case packet, before reading agent responses or extractor outputs for these cases',
        'seed':692064,'cases':len(chosen),'case_ids':[r['case_id'] for r in chosen],
        'source_sha256':digest(src),'packet_sha256':digest(target),
        'guide_sha256':digest(HERE/'annotation/GUIDE.md'),
        'workflow_sha256':digest(HERE/'annotation/REVIEW_WORKFLOW.md'),
        'annotators':'Two separate Codex agent instances with fresh contexts, same inherited model family; not different model families or human reviewers',
        'blinding':'Instructions restrict access to source packet, guide and workflow. Shared filesystem means blinding is procedural, not access-control enforced. No extractor outputs, selection metadata, verdicts, historical annotations or other agent pass are supplied.',
        'reference_scope':'Exhaustive syntactic event annotations under existing 20-category guide. Full pair inspection, including potential missed events. Source byte spans plus correspondence explanations. Ambiguous/unsupported categories abstained explicitly.',
        'primary_analysis':'Pre-adjudication category-presence contingency/agreement and Cohen kappa; directional event agreement at fixed per-endpoint IoU >=0.5. Undefined metrics retained.',
        'secondary_analysis':'Third agent adjudicates disagreements after both passes frozen, without extractor outputs. Compare extractor separately to each pass and adjudicated agent reference. These are apparent agreement-based precision/recall, not established extraction accuracy.',
        'uncertainty':'10000 connected-group bootstrap resamples conditional on selected sample, fixed agent responses and rubric; no corpus extrapolation or model-population uncertainty.',
        'mechanical_checks':'Validate unique case coverage, taxonomy, exhaustive completion and abstentions; bounds, UTF-8 boundaries, duplicate events and source span evidence. Python stdlib AST cross-checks provide independent syntactic corroboration only.',
        'adjudication':'Preserve initial responses and hashes. Record correspondence/category decisions and abstain when unresolved. No decisions based on agreement with extractor.',
        'claims':'No human agreement, gold-standard accuracy, general semantic validity or independent model-family replication claims. Existing 500-case human study remains outstanding.',
        'software':{'python':platform.python_version(),'numpy':np.__version__}
    }
    proto=OUT/'protocol.json'
    if not proto.exists():proto.write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps({'packet':str(target),'cases':len(chosen),'bytes':len(packet.encode()),'protocol_sha256':digest(proto)}))
if __name__=='__main__':run()
