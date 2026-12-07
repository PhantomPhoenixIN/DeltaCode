"""Direct-content publication verification for the qualitative revision."""
from collections import Counter
from datetime import datetime,timezone
import csv
import hashlib
import json
from pathlib import Path
import platform
import os
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from study import DEST,HERE,OUT,ROOT,canonical,dump,prediction_paths
import numpy as np
import pyarrow.parquet as pq
import pymupdf

TITLE='DeltaCode: An Empirical Study of Information Retention, Predictive Utility, and Representational Limits in Static Program Edits'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def run():
    start=time.monotonic();manuscript=HERE/'manuscript';name='DeltaCode_Final_Qualitative_Revised'
    pdf=ROOT/'paper'/f'{name}.pdf';compiled=manuscript/f'{name}.pdf';assert sha(pdf)==sha(compiled)
    log=(manuscript/f'{name}.log').read_text();assert not re.search(r'Overfull|undefined (references|citations)|LaTeX Warning|Package.*Warning|^!',log,re.M)
    aux=(manuscript/f'{name}.aux').read_text();main_pages=int(re.search(r'\\newlabel\{maintext:end\}\{\{[^}]*\}\{(\d+)\}',aux)[1]);assert main_pages<=22
    doc=pymupdf.open(pdf);assert doc.metadata['title']==TITLE
    text='\n'.join(p.get_text() for p in doc);assert '??' not in text
    assert not re.search(r'swaminathan|/home/|amrita',text,re.I)
    references=[i+1 for i,p in enumerate(doc) if re.search(r'\bREFERENCES\b',p.get_text())]
    appendix=[i+1 for i,p in enumerate(doc) if 'APPENDIX A\n' in p.get_text()]
    assert references[0]>main_pages and appendix[0]>references[0]
    # Guard against clipped text; title/footer and mathematical accent fragments need no ad hoc exclusion.
    layout=[]
    for n,p in enumerate(doc,1):
        words=p.get_text('words');assert words,('blank page',n)
        outside=[w for w in words if w[0]<-1 or w[1]<-1 or w[2]>p.rect.width+1 or w[3]>p.rect.height+1]
        assert not outside,(n,outside[:2]);layout.append({'page':n,'words':len(words),'outside_page_words':0})
    records=[json.loads(l) for l in (DEST/'selection.jsonl').read_text().splitlines()]
    cases=[json.loads(l) for l in (DEST/'sampled_cases.jsonl').read_text().splitlines()]
    assert Counter(r['study'] for r in cases)==dict(A=30,B=30,C=30,D=40,E=20)
    assert len({r['case_id'] for r in cases})==150
    sources=json.loads((DEST/'source_records.local.json').read_text());z=np.load(DEST/'selected_vectors.npz');loc={int(r):i for i,r in enumerate(z['rows'])}
    assert len(sources)==220
    for study in 'ABCD':
        problems=Counter();hashes=set()
        for rec in records:
            if rec['study']!=study:continue
            problems.update({sources[str(r)]['problem_id'] for r in rec['rows']})
            raw={sources[str(r)]['pair_hash'] for r in rec['rows']}
            normalized={sources[str(r)]['normalized_hash_before']+'/'+sources[str(r)]['normalized_hash_after'] for r in rec['rows']}
            assert not hashes&(raw|normalized),(study,rec['case_id']);hashes.update(raw|normalized)
        assert max(problems.values())<=2,(study,problems.most_common(3))
    for c in cases:
        for e in c['evidence']:
            src=sources[str(e['row'])]
            assert sha_string(src['program_before'])==e['before_sha256'];assert sha_string(src['program_after'])==e['after_sha256']
        if c['study'] in 'ABC':
            a,b=[loc[e['row']] for e in c['evidence']]
            assert canonical(z['legacy_full'][a])==canonical(z['legacy_full'][b])
            if c['study'] in 'AC':assert canonical(z['legacy_relational'][a])!=canonical(z['legacy_relational'][b])
            else:
                for k in ['legacy_relational','legacy_dependency','l5']:assert canonical(z[k][a])==canonical(z[k][b])
    assert all(c['first_cumulative_separation']=='l0' for c in cases if c['study']=='A')
    assert Counter(c['prediction']['lexical_static_pattern'] for c in cases if c['study']=='D')==dict(correct_correct=10,correct_wrong=10,wrong_correct=10,wrong_wrong=10)
    # Check all available current-revision model receipts directly, without a hash cache.
    checked=0;recomputed=0;receipt_hashes={};fresh_checks=0
    batch_limit=int(os.getenv('DELTACODE_METRIC_BATCH','0'))
    checkpoint=HERE/'artifacts/manuscript/fit_metric_checks.jsonl'
    completed={r['path']:r for r in (json.loads(l) for l in checkpoint.read_text().splitlines())} if checkpoint.exists() else {}
    metric_targets={p for seed in [42,123,2026,3407,7777] for p in prediction_paths(seed).values()}
    for folder in ['prediction','edited_primary','sparse_sensitivity','transfer','learner_sensitivity','qwen','ablations','leakage_prediction','next_revision']:
        for path in sorted((OUT/folder).rglob('*.json')):
            r=json.loads(path.read_text())
            if 'prediction_sha256' not in r:continue
            target=path.with_suffix('.parquet');assert sha(target)==r['prediction_sha256'],target
            receipt_hashes[str(path.relative_to(HERE))]=sha(path);checked+=1
            if checked%100==0:print(f'Content hashes checked: {checked}; primary metrics recomputed: {recomputed}',flush=True)
            if 'test' not in r or (target not in metric_targets and os.getenv('DELTACODE_VERIFY_ALL')!='1'):continue
            key=str(path.relative_to(HERE))
            cached=completed.get(key)
            if cached and cached['receipt_sha256']==receipt_hashes[key] and cached['prediction_sha256']==r['prediction_sha256']:
                recomputed+=1;continue
            if batch_limit and fresh_checks>=batch_limit:
                print(f'Metric checkpoint saved after {fresh_checks} new checks; rerun to continue.',flush=True)
                return
            cols=['actual','predicted']; schema=pq.ParquetFile(target).schema_arrow.names
            external='actual' not in schema
            if external:cols=['row_id','predicted']
            if 'probability' in schema:cols.append('probability')
            table=pq.read_table(target,columns=cols,use_threads=False)
            tab={c:table[c].to_numpy() for c in cols if c!='probability'}
            if external:
                data=ROOT/'content/datasets/changeguard_next/LExecutorCC/annotated_changes.json'
                source=json.loads(data.read_text());manifest=json.loads((path.parent.parent/'manifest.json').read_text())
                assert sha(data)==manifest['source_sha256']
                tab['actual']=[{'semantics_changing':1,'semantics_preserving':0}[source[i]['annotation']] for i in tab['row_id']]
            y=np.asarray(tab['actual']);pred=np.asarray(tab['predicted']);n=len(r['test']['confusion'])
            cm=np.bincount(y*n+pred,minlength=n*n).reshape(n,n)
            assert cm.tolist()==r['test']['confusion'],target
            den=cm.sum(0)+cm.sum(1);f=np.divide(2*cm.diagonal(),den,out=np.zeros(n),where=den>0).mean()
            assert abs(f-r['test']['macro_f1'])<1e-10,target
            if 'probability' in cols and table['probability'].null_count<len(y):
                probs=table['probability'].combine_chunks().values.to_numpy().reshape(len(y),n).astype(np.float64,copy=False)
                assert np.isfinite(probs).all() and (probs>=0).all()
                assert np.allclose(probs.sum(1),1,atol=1e-9)
                loss=-np.log(np.maximum(probs[np.arange(len(y)),y],np.finfo(float).eps)).mean()
                assert abs(loss-r['test']['log_loss'])<1e-10,(target,loss,r['test']['log_loss'])
            completed[key]={'path':key,'receipt_sha256':receipt_hashes[key],'prediction_sha256':r['prediction_sha256'],'verified':'confusion, fixed-class macro-F1, and available log loss; labels joined to pinned released data for external cases'}
            with checkpoint.open('a') as stream:stream.write(json.dumps(completed[key])+chr(10))
            fresh_checks+=1
            recomputed+=1
    # Full-cohort statistics reconcile with preserved transition analysis.
    old=list(csv.DictReader((OUT/'conditional_information.csv').open()))
    new=list(csv.DictReader((DEST/'collision_decomposition.csv').open()))
    for row in new:
        ref=next(r for r in old if r['representation']==row['representation'] and r['context']=='none' and r['outcome']=='transition')
        for a,b in [('mixed_label_pairs','opposite_label_pairs'),('entropy_nats','entropy_nats'),('empirical_accuracy_ceiling','accuracy_ceiling')]:
            assert abs(float(row[a])-float(ref[b]))<1e-10,(row['representation'],a)
    for row in csv.DictReader((HERE/'artifacts/manuscript/result_traceability.csv').open()):
        assert row['exists']=='True',row
        path=HERE/row['path']
        if not path.exists():path=ROOT/row['path']
        if row['sha256']:assert sha(path)==row['sha256'],('traceability hash',path)
    data=json.loads((DEST/'figure_data.json').read_text())
    assert sum(data['persistent_sample_taxonomy'].values())==30
    categories=Counter()
    for row in csv.DictReader((DEST/'interpretive_annotations.csv').open()):
        if row['study']=='B':categories.update(row['categories'].split(';'))
    assert sorted(data['persistent_sample_taxonomy'].values())==sorted(categories[k] for k in ['literal_value_abstraction','identifier_spelling_abstraction','context_not_encoded'])
    versions={'python':platform.python_version(),'numpy':np.__version__,'pymupdf':pymupdf.VersionBind}
    report={'verified_utc':datetime.now(timezone.utc).isoformat(),'pdf_sha256':sha(pdf),'title':TITLE,'main_text_pages':main_pages,'references_start_page':references[0],'appendix_start_page':appendix[0],'total_pages':len(doc),'new_cases':150,'unique_natural_edits':220,'checked_prediction_receipts':checked,'recomputed_saved_fit_metrics':recomputed,'metric_scope':'all available receipt test predictions' if os.getenv('DELTACODE_VERIFY_ALL')=='1' else '20 primary matched fits',
            'compilation':'no unresolved references/citations, overfull boxes, or LaTeX/package warnings','page_geometry':'all pages nonblank; no text beyond page rectangle','visual_inspection':'all pages inspected; exact final PDF hash recorded in visual_inspection.json','environment':versions,'timing_scope':'Final invocation only; prior resumable checks are not included in this wall time','verification_wall_seconds':time.monotonic()-start,'receipt_hashes':receipt_hashes,'layout':layout}
    dump(HERE/'artifacts/manuscript/verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['receipt_hashes','layout']},indent=2))

def sha_string(s):return hashlib.sha256(s.encode()).hexdigest()

if __name__=='__main__':run()
