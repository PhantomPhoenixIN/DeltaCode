"""Analyze frozen AI annotations; these are surrogate references, never human truth."""
import ast, csv, hashlib, json, re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from annotation_score import load, score, agreement, match_events
HERE=Path(__file__).resolve().parents[1]
BASE=HERE/'annotation/agent_audit'
OUT=HERE/'results/next_revision/agent_audit'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def taxonomy():return sorted(set(re.findall(r'\| ([a-z_]+) \|',(HERE/'annotation/GUIDE.md').read_text())))
def readcases():return {r['case_id']:r for r in map(json.loads,(BASE/'blinded_cases.jsonl').read_text().splitlines())}
def validate(rows,cases):
    if set(rows)!=set(cases):raise ValueError('Exact case coverage required')
    cats=set(taxonomy()); endpoints=0; ast_rows=[]; warnings=[]
    for k,row in rows.items():
        if row.get('complete') is not True:raise ValueError('Completion must be literal true')
        if set(row.get('ambiguous',[])) & set(row.get('unavailable',[])):raise ValueError('Duplicate abstention kinds')
        if (set(row.get('ambiguous',[]))|set(row.get('unavailable',[])))-cats:raise ValueError('Unknown abstention')
        seen=set()
        for e in row['events']:
            if e['category'] not in cats:raise ValueError('Unknown category')
            sig=(e['category'],tuple(e['before_span'] or []),tuple(e['after_span'] or []))
            if sig in seen:raise ValueError('Duplicate identical event')
            seen.add(sig)
            if e['category'] in row.get('ambiguous',[])+row.get('unavailable',[]):
                warnings.append({'case':k,'category':e['category'],'issue':'event retained but whole category abstained; excluded from scoring'})
            for side in ['before','after']:
                span=e[side+'_span']
                if span is None:continue
                data=cases[k][side].encode('utf-8')
                a,b=span
                if not all(type(x) is int for x in span) or not (0<=a<b<=len(data)):raise ValueError(f'Invalid span {k}')
                data[:a].decode('utf-8');data[a:b].decode('utf-8');data[b:].decode('utf-8');endpoints+=1
        if cases[k]['language'].lower()=='python':
            for side in ['before','after']:
                source=cases[k][side];data=source.encode('utf-8')
                try:tree=ast.parse(source)
                except SyntaxError as exc:
                    ast_rows.append({'case':k,'side':side,'parse':False,'reason':str(exc)});continue
                lines=source.splitlines(keepends=True);starts=np.cumsum([0]+[len(s.encode()) for s in lines]).tolist()
                nodes=[]
                for n in ast.walk(tree):
                    if hasattr(n,'end_lineno') and n.end_lineno is not None:
                        nodes.append((starts[n.lineno-1]+n.col_offset,starts[n.end_lineno-1]+n.end_col_offset,type(n).__name__))
                for e in row['events']:
                    span=e[side+'_span']
                    if span is None:continue
                    a,b=span
                    exact=[typ for x,y,typ in nodes if (x,y)==(a,b)]
                    enclosed=[typ for x,y,typ in nodes if a<=x and y<=b]
                    ast_rows.append({'case':k,'side':side,'category':e['category'],'parse':True,
                                     'span':span,'exact_ast_types':exact,'encloses_ast_nodes':bool(enclosed)})
    return {'cases':len(rows),'events':sum(len(r['events']) for r in rows.values()),
            'span_endpoints_checked':endpoints,'schema_and_utf8_bounds':'passed','warnings':warnings,
            'python_ast_checks':ast_rows,'ast_scope':'Independent Python stdlib syntax/span corroboration, not role-event correctness or behavior proof'}

def pooled_score(reference,predicted,groups,replicates=10000):
    counts=[];keys=[]
    for k in sorted(reference):
        ref=reference[k];pred=predicted[k];tp=fp=fn=0
        exclude=set(ref.get('ambiguous',[])+ref.get('unavailable',[]))
        for cat in taxonomy():
            if cat in exclude:continue
            a=[e for e in pred['events'] if e['category']==cat];b=[e for e in ref['events'] if e['category']==cat]
            t=match_events(a,b);tp+=t;fp+=len(a)-t;fn+=len(b)-t
        counts.append([tp,fp,fn]);keys.append(k)
    _,inv=np.unique([groups[k] for k in keys],return_inverse=True)
    clusters=np.zeros((int(inv.max())+1,3),int);np.add.at(clusters,inv,counts)
    rng=np.random.default_rng(692065)
    weights=rng.multinomial(len(clusters),np.ones(len(clusters))/len(clusters),size=replicates)
    draws=weights@clusters
    summed=clusters.sum(0)
    def metrics(x):
        tp,fp,fn=np.moveaxis(x.astype(float),-1,0)
        return np.stack([np.divide(tp,tp+fp,out=np.full_like(tp,np.nan),where=tp+fp>0),np.divide(tp,tp+fn,out=np.full_like(tp,np.nan),where=tp+fn>0),np.divide(2*tp,2*tp+fp+fn,out=np.full_like(tp,np.nan),where=2*tp+fp+fn>0)],axis=-1)
    points=metrics(summed);boot=metrics(draws)
    return {'tp':int(summed[0]),'fp':int(summed[1]),'fn':int(summed[2]),'groups':len(clusters),
            'bootstrap_replicates_requested':replicates,'finite_bootstrap_replicates':{key:int(np.isfinite(boot[:,i]).sum()) if len(clusters)>=2 else 0 for i,key in enumerate(['precision','recall','f1'])},
            'interval_scope':'10000 connected-group resamples conditional fixed agent responses and enriched sample; not model or corpus uncertainty',
            **{key:{'estimate':float(val) if np.isfinite(val) else None,'ci95':np.nanquantile(boot[:,i],[.025,.975]).tolist() if len(clusters)>=2 and np.isfinite(boot[:,i]).any() else [None,None]} for i,(key,val) in enumerate(zip(['precision','recall','f1'],points))}}

def symmetric_eligible(a,b):
    out=[]
    for source in [a,b]:
        clone={}
        for k,r in source.items():
            exclude=set(a[k].get('ambiguous',[])+a[k].get('unavailable',[])+b[k].get('ambiguous',[])+b[k].get('unavailable',[]))
            clone[k]={**r,'ambiguous':sorted(exclude),'unavailable':[],'events':[e for e in r['events'] if e['category'] not in exclude]}
        out.append(clone)
    return out

def run():
    OUT.mkdir(exist_ok=True,parents=True);cases=readcases();protocol=json.loads((BASE/'protocol.json').read_text())
    assert digest(BASE/'blinded_cases.jsonl')==protocol['packet_sha256']
    assert digest(HERE/'annotation/GUIDE.md')==protocol['guide_sha256']
    groups0=json.loads((HERE/'annotation/private/annotation_groups.json').read_text());groups={k:groups0[k] for k in cases}
    passes={name:load(BASE/f'pass_{name}.jsonl') for name in ['A','B']}
    validations={k:validate(v,cases) for k,v in passes.items()}
    frozen={'created_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':digest(BASE/'protocol.json'),
            'passes':{k:digest(BASE/f'pass_{k}.jsonl') for k in passes},'source_packet_sha256':digest(BASE/'blinded_cases.jsonl')}
    frozen_path=BASE/'frozen_passes.json'
    if frozen_path.exists():
        old=json.loads(frozen_path.read_text())
        if old['passes']!=frozen['passes']:raise ValueError('Frozen annotations changed')
    else:write(frozen_path,frozen)
    write(OUT/'mechanical_checks.json',validations)
    aa,bb=symmetric_eligible(passes['A'],passes['B'])
    agent_agreement={'presence':agreement(passes['A'],passes['B'],taxonomy()),
                     'event_A_against_B':score(bb,aa,casegroups=groups),
                     'event_B_against_A':score(aa,bb,casegroups=groups),
                     'pooled_event_A_against_B':pooled_score(bb,aa,groups),
                     'scope':'AI-agent agreement, not independent human agreement; both agents use same model family. Symmetric category abstention for event agreement.'}
    exact=[]
    for cat in taxonomy():
        both=matched=0
        for k in aa:
            a=[(tuple(e['before_span'] or []),tuple(e['after_span'] or [])) for e in aa[k]['events'] if e['category']==cat]
            b=[(tuple(e['before_span'] or []),tuple(e['after_span'] or [])) for e in bb[k]['events'] if e['category']==cat]
            matched+=sum((Counter(a)&Counter(b)).values());both+=len(a)+len(b)
        exact.append({'category':cat,'exact_span_matches':matched,'paired_events':both,'event_dice':2*matched/both if both else None})
    agent_agreement['exact_span_sensitivity']=exact
    write(OUT/'pre_adjudication_agreement.json',agent_agreement)
    pred0=load(HERE/'annotation/private/extractor_events.jsonl');pred={k:pred0[k] for k in cases}
    details={}
    for name,reference in passes.items():
        details[name]={'categories':{},'language_counts':dict(Counter(cases[k]['language'] for k in reference))}
        for cat in taxonomy():
            details[name]['categories'][cat]={
                'ambiguous_cases':[k for k in reference if cat in reference[k].get('ambiguous',[])],
                'unavailable_cases':[k for k in reference if cat in reference[k].get('unavailable',[])],
                'event_count':sum(e['category']==cat for r in reference.values() for e in r['events']),
                'positive_cases':[k for k,r in reference.items() if any(e['category']==cat for e in r['events'])]}
    write(OUT/'support_and_abstentions.json',details)
    scores={}
    for name,ref in passes.items():
        scores[name]={'pooled':pooled_score(ref,pred,groups),'per_category':score(ref,pred,casegroups=groups)}
    adjudicated=BASE/'adjudicated.jsonl'
    if adjudicated.exists():
        ref=load(adjudicated);validations['adjudicated']=validate(ref,cases)
        scores['adjudicated']={'pooled':pooled_score(ref,pred,groups),'per_category':score(ref,pred,casegroups=groups)}
        write(OUT/'mechanical_checks.json',validations)
    write(OUT/'extractor_against_agent_references.json',{'scope':'Apparent event precision/recall/F1 against AI surrogate references; NOT measured natural-edit extraction accuracy', 'references':scores})
    summary={'cases':len(cases),'language_counts':dict(Counter(r['language'] for r in cases.values())),
             'connected_groups':len(set(groups.values())),'human_annotations':0,'annotation_passes':2,'agent_instances':3 if adjudicated.exists() else 2,'adjudicator_instances':int(adjudicated.exists()),
             'same_model_family':True,'sample':'language-balanced subsample of diversity-enriched packet, not probability sample of CodeNet',
             'raw_events':{k:validations[k]['events'] for k in validations},
             'agent_event_agreement':agent_agreement['pooled_event_A_against_B'],
             'surrogate_comparisons':{k:v['pooled'] for k,v in scores.items()},
             'input_hashes':{'protocol':digest(BASE/'protocol.json'),'source_packet':digest(BASE/'blinded_cases.jsonl'),
                             'groups':digest(HERE/'annotation/private/annotation_groups.json'),
                             'extractor_events':digest(HERE/'annotation/private/extractor_events.jsonl'),
                             **{k:digest(BASE/f'pass_{k}.jsonl') for k in passes},
                             **({'adjudicated':digest(adjudicated),'adjudication_log':digest(BASE/'adjudication_log.jsonl')} if adjudicated.exists() else {})},
             'limitations':['Same-model agreement may share systematic mistakes','Procedural blinding with shared filesystem','No independent human role-event reference','Sparse category support and rubric correspondence ambiguity','Intervals condition on fixed AI outputs, not repeated generations','No unweighted corpus-wide accuracy interpretation']}
    strata={}
    references={**passes}
    if adjudicated.exists():references['adjudicated']=load(adjudicated)
    for name,reference in references.items():
        lang_metrics={}
        for lang in sorted(set(c['language'] for c in cases.values())):
            keys=[k for k in cases if cases[k]['language']==lang]
            lang_metrics[lang]=pooled_score({k:reference[k] for k in keys},{k:pred[k] for k in keys},groups)
        contributions=[]
        for k in sorted(cases):
            eligible=set(taxonomy())-set(reference[k].get('ambiguous',[])+reference[k].get('unavailable',[]))
            tp=fp=fn=0
            for cat in eligible:
                a=[e for e in pred[k]['events'] if e['category']==cat];b=[e for e in reference[k]['events'] if e['category']==cat]
                t=match_events(a,b);tp+=t;fp+=len(a)-t;fn+=len(b)-t
            contributions.append({'case_id':k,'language':cases[k]['language'],'tp':tp,'fp':fp,'fn':fn,
                                  'event_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None})
        vals=[r['event_f1'] for r in contributions if r['event_f1'] is not None]
        strata[name]={'languages':lang_metrics,'case_contributions':contributions,
                      'mean_defined_case_f1':float(np.mean(vals)) if vals else None,'defined_cases':len(vals),
                      'interpretation':'Descriptive sensitivity to event-count weighting; no-event/no-prediction cases undefined, not silently set to one'}
    write(OUT/'language_and_case_sensitivity.json',strata)
    write(OUT/'summary.json',summary)
    rows=[]
    for cat in taxonomy():
        r={'category':cat,**agent_agreement['presence'][cat]};r['binary_contingency']=json.dumps(r['binary_contingency'])
        for name,s in scores.items():
            c=s['per_category'][cat]
            for field in ['support','eligible_cases','excluded_ambiguous_or_unavailable','tp','fp','fn']:r[name+'_'+field]=c[field]
            for field in ['precision','recall','f1']:
                r[name+'_'+field]=c[field]['estimate']
        rows.append(r)
    with (OUT/'category_summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':run()
