"""Replay and verify the frozen audit, recording actual local analysis resources."""
import hashlib,json,os,platform,resource,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy,scipy
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parent
OUT=HERE/'results/next_revision/agent_audit'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    started=datetime.now(timezone.utc).isoformat();wall=time.perf_counter();cpu=time.process_time()
    before=resource.getrusage(resource.RUSAGE_CHILDREN)
    cmds=[]
    for name in ['agent_check.py','check_annotation_score.py','agent_analyze.py','agent_alignment_check.py','agent_java_anchor.py','agent_report.py']:
        cmd=[sys.executable,str(HERE/'next_revision'/name)]
        res=subprocess.run(cmd,cwd=ROOT,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True)
        cmds.append({'command':['.venv-extension-v1/bin/python','final_revision/next_revision/'+name],
                     'exit_code':res.returncode,'stdout_sha256':hashlib.sha256(res.stdout.encode()).hexdigest()})
        if res.returncode:raise RuntimeError(res.stdout+res.stderr)
    # Independently verify pooled count arithmetic against per-category scores.
    r=json.loads((OUT/'extractor_against_agent_references.json').read_text())['references']
    for ref,rows in r.items():
        p=rows['pooled'];per=rows['per_category']
        for field in ['tp','fp','fn']:
            assert sum(x[field] for x in per.values())==p[field]
        tp,fp,fn=[p[k] for k in ['tp','fp','fn']]
        assert p['precision']['estimate']==tp/(tp+fp)
        assert p['recall']['estimate']==tp/(tp+fn)
        assert p['f1']['estimate']==2*tp/(2*tp+fp+fn)
    frozen=json.loads((HERE/'annotation/agent_audit/frozen_passes.json').read_text())
    for name,digest in frozen['passes'].items():assert sha(HERE/f'annotation/agent_audit/pass_{name}.jsonl')==digest
    adj=json.loads((HERE/'annotation/agent_audit/adjudication_provenance.json').read_text())
    after=resource.getrusage(resource.RUSAGE_CHILDREN)
    files=list((HERE/'annotation/agent_audit').glob('*.json*'))+list((OUT).glob('*.json'))+list((OUT).glob('*.csv'))
    # Exclude this receipt itself; direct hashes avoid the inherited cache helper.
    files=[p for p in files if p.name!='execution_and_integrity.json']
    receipt={'started_utc':started,'ended_utc':datetime.now(timezone.utc).isoformat(),
             'analysis_replay_wall_seconds':time.perf_counter()-wall,
             'local_cpu_seconds':time.process_time()-cpu+(after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime),
             'child_maxrss_kib':after.ru_maxrss,'gpu_allocations':0,
             'agent_inference_compute':'External tool inference resource/token meters unavailable; not included in local CPU timing',
             'model_identity':'Three instances with inherited same model family; backend checkpoint unavailable, not inferred',
             'environment':{'python':platform.python_version(),'numpy':numpy.__version__,'scipy':scipy.__version__},
             'commands':cmds,'pooled_arithmetic_and_frozen_pass_hashes':'passed',
             'artifacts':{str(p.relative_to(HERE)):sha(p) for p in files},
             'implementation':{str(p.relative_to(HERE)):sha(p) for p in sorted((HERE/'next_revision').glob('agent_*.py'))},
             'scope':'Saved AI annotation replay, mechanical corroboration and scorer checks only; no human ground truth or exhaustive corpus accuracy verification'}
    (OUT/'execution_and_integrity.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:receipt[k] for k in ['analysis_replay_wall_seconds','local_cpu_seconds','pooled_arithmetic_and_frozen_pass_hashes']}))
if __name__=='__main__':run()
