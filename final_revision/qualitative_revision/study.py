"""Retrospective qualitative sampling and mechanical verification; never fits a model."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from common import DATASET, ROOT, OUT, write_table
from deltacode.extension_v1.design import matrices
from deltacode.extension_v1.collisions import group_rows, summarize
from deltacode.extension_v1.features import RELATIONAL, DEPENDENCY, extract
from deltacode.extension_v1.cohort import CLASSES
from deltacode.representation import represent, local_vector, FEATURES
from deltacode.pbs import file_digest

DEST = HERE / 'artifacts/qualitative'
PROTOCOL = DEST / 'protocol.json'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))


def lines(path, records):
    path.write_text(''.join(json.dumps(r, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))+'\n' for r in records))


def canonical(x):
    x = np.asarray(x, dtype='<f4').copy(); assert np.isfinite(x).all()
    x[x == 0] = 0
    return x.tobytes()


def read_prediction(path, reference=None):
    receipt = json.loads(path.with_suffix('.json').read_text())
    assert receipt['prediction_sha256'] == file_digest(path), path
    table = pq.read_table(path).to_pydict()
    if reference:
        for key in ['row', 'sample_id', 'group', 'actual', 'previous']:
            assert table[key] == reference[key], (path, key)
    return table


def prediction_paths(seed=42):
    return {'original': OUT/f'prediction/{seed}/code-original.parquet',
            'static': OUT/f'prediction/{seed}/code-relational.parquet',
            'lexical': OUT/f'edited_primary/{seed}/code-lexical.parquet',
            'hybrid': OUT/f'next_revision/{seed}/code-tokens_original_roles.parquet'}


def predictions(seed=42):
    paths=prediction_paths(seed); ref=read_prediction(paths['original'])
    return {k: ref if k=='original' else read_prediction(p,ref) for k,p in paths.items()}


def pattern(a,b,y):
    return ('correct' if a==y else 'wrong')+'_'+('correct' if b==y else 'wrong')


def pick(candidates, target, meta, strata, seed):
    rng=np.random.default_rng(seed); buckets=defaultdict(list)
    for item in candidates: buckets[strata(item)].append(item)
    for key in buckets:
        rng.shuffle(buckets[key])
    selected=[]; problems=Counter(); hashes=set(); groups=set()
    while len(selected)<target:
        progress=False
        for key in sorted(buckets, key=str):
            while buckets[key]:
                item=buckets[key].pop(); rows=item['rows']
                ps={meta['problem_id'][r] for r in rows}
                hs={meta['pair_hash'][r] for r in rows}
                nhs={meta['normalized_hash_before'][r]+'/'+meta['normalized_hash_after'][r] for r in rows}
                identity=item.get('sampling_group')
                if any(problems[p]>=2 for p in ps) or hashes & (hs|nhs) or (identity is not None and identity in groups):continue
                selected.append(item); problems.update(ps); hashes.update(hs|nhs)
                if identity is not None:groups.add(identity)
                progress=True; break
            if len(selected)==target:break
        if not progress:break
    return selected


def collision_candidates(groups, fine, meta, y, resolved):
    members=defaultdict(list)
    for row,g in enumerate(groups):members[int(g),meta['language_before'][row]].append(row)
    candidates=[]
    for (g,lang),rows in members.items():
        # One deterministic representative per observed (outcome, fine subgroup).
        reps={}
        for r in rows:reps.setdefault((int(y[r]),int(fine[r])),r)
        reps=list(reps.values()); pair=None
        for i,a in enumerate(reps):
            for b in reps[i+1:]:
                if y[a]!=y[b] and (fine[a]!=fine[b])==resolved:
                    pair=[a,b];break
            if pair:break
        if pair:candidates.append({'rows':pair,'sampling_group':g,'group_size':len(rows),'language':lang})
    return candidates


def prepare():
    idx, designs=matrices(); y=np.array([CLASSES.index(v) for v in idx['label_value']])
    meta=pq.read_table(DATASET,columns=['problem_id','pair_hash','normalized_hash_before','normalized_hash_after','language_before']).to_pydict()
    meta.update(idx)
    groups={k:group_rows(designs[k]) for k in ['legacy_full','legacy_relational','legacy_dependency','l0','l1','l2','l3','l4','l5']}
    A=collision_candidates(groups['legacy_full'],groups['legacy_relational'],meta,y,True)
    B=collision_candidates(groups['l5'],groups['l5'],meta,y,False)
    pred=predictions();pos={r:i for i,r in enumerate(pred['original']['row'])}
    # Full cohort, label-dependent retrospective resolution mask and a contrasting peer.
    members=defaultdict(list)
    for r,g in enumerate(groups['legacy_full']):members[int(g),meta['language_before'][r]].append(r)
    witness={}
    for (g,lang),rows in members.items():
        reps={}
        for r in rows:reps.setdefault((int(y[r]),int(groups['legacy_relational'][r])),r)
        for r in rows:
            for (label,child),peer in reps.items():
                if label!=y[r] and child!=groups['legacy_relational'][r]:witness[r]=peer;break
    C=[]; C_all=Counter(); D=defaultdict(list)
    for r,i in pos.items():
        actual=pred['original']['actual'][i]
        assert actual==y[r]
        pat=pattern(pred['original']['predicted'][i],pred['static']['predicted'][i],actual)
        if r in witness:
            C_all[pat]+=1
            if pat.endswith('wrong'):C.append({'rows':[r,witness[r]],'focal_row':r,'language':meta['language_before'][r],'pattern':pat})
        patd=pattern(pred['lexical']['predicted'][i],pred['static']['predicted'][i],actual)
        D[patd].append({'rows':[r],'focal_row':r,'language':meta['language_before'][r],'pattern':patd})
    selected={}
    strat=lambda item:(item['language'],str(y[item['rows'][0]]))
    selected['A']=pick(A,30,meta,strat,20261207)
    selected['B']=pick(B,30,meta,strat,20261208)
    selected['C']=pick(C,30,meta,lambda it:(it['language'],it['pattern']),20261209)
    selected['D']=[]
    for k in sorted(D):selected['D']+=pick(D[k],10,meta,lambda it:it['language'],20261210+len(selected['D']))
    # D caps apply to the investigation, not separately to correctness categories.
    dproblems=Counter(meta['problem_id'][it['rows'][0]] for it in selected['D'])
    if max(dproblems.values(),default=0)>2:
        # Shared quotas in deterministic category round-robin.
        pool=sum((v for v in D.values()),[])
        selected['D']=pick(pool,40,meta,lambda it:(it['pattern'],it['language']),20261210)
    rank=list(csv.DictReader((OUT/'next_revision/retrieval_rank_trace.csv').open()))
    queries=defaultdict(dict)
    for r in rank:queries[r['source'],r['target'],r['template']][r['arm']]=r
    ecriteria=[lambda v:float(v['relational']['expected_rank'])==1 and float(v['legacy']['expected_rank'])>1,
               lambda v:float(v['relational']['expected_rank'])>1,
               lambda v:float(v['edit_tfidf']['expected_rank'])<float(v['relational']['expected_rank']),
               lambda v:float(v['relational']['expected_rank'])<float(v['legacy']['expected_rank'])]
    rng=np.random.default_rng(20261211); selected['E']=[]; used=set(); families=Counter(); esizes=[]
    for num,criterion in enumerate(ecriteria):
        eligible=[(k,v) for k,v in queries.items() if criterion(v)];esizes.append(len(eligible));rng.shuffle(eligible)
        count=0
        for key,vals in eligible:
            fam=vals['legacy']['family']
            if key in used or families[fam]>=2:continue
            selected['E'].append({'query':key,'criterion':num,'family':fam,'ranks':vals});used.add(key);families[fam]+=1;count+=1
            if count==5:break
    records=[]
    for study,items in selected.items():
        for n,item in enumerate(items,1):records.append({'case_id':f'Q-{study}{n:02}','study':study,**item})
    lines(DEST/'selection.jsonl',records)
    sizes=[{'study':k,'eligible_units':v,'target':dict(A=30,B=30,C=30,D=40,E=20)[k],'sampled':len(selected[k]),'unit':u} for k,v,u in [
        ('A',len(A),'within-language original mixed groups with a role-resolved contrast'),('B',len(B),'within-language L5 mixed groups'),
        ('C',len(C),'seed42 resolved-ambiguity focal edits with enriched prediction incorrect'),('D',sum(map(len,D.values())),'seed42 held-out edits'),('E',len(queries),'ordered full-index query identities')]]
    write_table(DEST/'eligibility_summary.csv',sizes)
    dump(DEST/'population_details.json',{'C_all_correctness_patterns':C_all,'D_population_patterns':{k:len(v) for k,v in D.items()},'E_overlapping_criterion_population_sizes':esizes,'resolved_ambiguity_rows':len(witness),'protocol_sha256':file_digest(PROTOCOL)})
    # Decompose all finite-cohort partitions; largest-group influence is explicit.
    summary=[]
    for name,g in groups.items():
        s=summarize(g,y,9);s['entropy_nats']=s.pop('empirical_entropy_bits')*np.log(2)
        summary.append({'representation':name,**s})
    write_table(DEST/'collision_decomposition.csv',summary)
    contributions=[]
    for g,rows in members.items():
        parent=np.bincount(y[rows],minlength=9);before=(len(rows)**2-int(parent@parent))//2
        children=defaultdict(list)
        for r in rows:children[int(groups['legacy_relational'][r])].append(r)
        remaining=0
        for child in children.values():
            c=np.bincount(y[child],minlength=9);remaining+=(len(child)**2-int(c@c))//2
        if before:contributions.append({'group':g[0],'language':g[1],'rows':len(rows),'opposite_pairs_before':before,'resolved_pairs':before-remaining})
    write_table(DEST/'group_resolution_contributions.csv',contributions)
    full=[]
    for seed in [42,123,2026,3407,7777]:
        p=predictions(seed);actual=np.array(p['original']['actual']);a=np.array(p['lexical']['predicted'])==actual;b=np.array(p['static']['predicted'])==actual;h=np.array(p['hybrid']['predicted'])==actual
        for name,mask in [('both_correct',a&b),('both_wrong',~a&~b),('lexical_only',a&~b),('static_only',~a&b),('hybrid_only',h&~a&~b)]:
            full.append({'seed':seed,'category':name,'count':int(mask.sum()),'n':len(actual),'proportion':float(mask.mean())})
    write_table(DEST/'predictive_complementarity.csv',full)
    # Sources only for selected records; complete sources retained in a local evidence file.
    needed={r for rec in records for r in rec.get('rows',[])};sources={};offset=0
    cols=[c for c in pq.ParquetFile(DATASET).schema_arrow.names if c not in ['vector','lengths']]
    for batch in pq.ParquetFile(DATASET).iter_batches(batch_size=2048,columns=cols):
        keys=[i for i in range(len(batch)) if offset+i in needed]
        if keys:
            for i,row in zip(keys,batch.take(keys).to_pylist()):sources[str(offset+i)]=row
        offset+=len(batch)
    dump(DEST/'source_records.local.json',sources)
    np.savez_compressed(DEST/'selected_vectors.npz',rows=sorted(needed),**{k:v[sorted(needed)] for k,v in designs.items()})
    pilot=[rec for study in 'ABCDE' for rec in records if rec['study']==study][:0]
    pilot=[rec for study in 'ABCDE' for rec in [r for r in records if r['study']==study][:2]]
    dump(DEST/'pilot_selection.json',pilot)
    print(json.dumps(sizes,indent=2),flush=True)


def annotate():
    assert (DEST/'codebook.json').exists(), 'Freeze the codebook after the pilot first'
    records=[json.loads(l) for l in (DEST/'selection.jsonl').read_text().splitlines()]
    sources=json.loads((DEST/'source_records.local.json').read_text());z=np.load(DEST/'selected_vectors.npz');positions={int(r):i for i,r in enumerate(z['rows'])}
    p=predictions();pos={r:i for i,r in enumerate(p['original']['row'])}
    verified=[];comparisons=[];annotations=[];feature_patterns=Counter();cache={}
    fixtures=json.loads((OUT/'behavior_fixtures.json').read_text())['rows'];lookup={(r['language'],r['template']):r for r in fixtures}
    retrieval=[]
    from retrieval import method_similarities, metrics
    from deltacode.codenet_lexical import diff
    rank_cache={}
    for rec in records:
        case=rec['case_id'];rows=rec.get('rows',[])
        evidence=[]
        for row in rows:
            if row not in cache:
                src=sources[str(row)];language=src['language_before'];e=extract(src['program_before'],src['program_after'],language,include_events=True)
                old=represent(src['program_before'],src['program_after'],language);assert old['available'] and e['available']
                v=np.array([old['signed'][k] for k in FEATURES]+[old['relative'][k] for k in FEATURES]+list(local_vector(old['events']).values()))
                i=positions[row]
                assert canonical(v)==canonical(z['legacy_full'][i]),row
                assert canonical(e['relational'])==canonical(z['legacy_relational'][i,180:]),row
                assert canonical(e['dependency'])==canonical(z['legacy_dependency'][i,-5:]),row
                l1=np.r_[e['l0'],e['structure'],np.abs(e['raw_ast']),np.abs(v[:45])]
                l2=np.r_[l1,v[:90]];l3=np.r_[l2,v[90:],e['context']]
                l4=np.r_[l3,e['relational']];l5=np.r_[l4,e['dependency']]
                assert canonical(l5)==canonical(z['l5'][i]),('l5',row)
                cache[row]={'row':row,'sample_id':src['sample_id'],'problem_id':src['problem_id'],'language':language,
                    'label':src['label_value'],'before_sha256':hashlib.sha256(src['program_before'].encode()).hexdigest(),
                    'after_sha256':hashlib.sha256(src['program_after'].encode()).hexdigest(),
                    'role_flags':{k:int(v) for k,v in zip(RELATIONAL,e['relational']) if v},'events':e['events'],
                    'source_license':src['license'],'source_url':src['source_url']}
            evidence.append(cache[row])
        result={'case_id':case,'study':rec['study'],'evidence':evidence,'annotation_origin':'deterministic computation; interpretation by one assistant; no human validation'}
        if len(rows)==2:
            a,b=(positions[r] for r in rows)
            equal={k:canonical(z[k][a])==canonical(z[k][b]) for k in ['legacy_full','legacy_relational','legacy_dependency','l0','l1','l2','l3','l4','l5']}
            assert equal['legacy_full'] and sources[str(rows[0])]['label_value']!=sources[str(rows[1])]['label_value']
            if rec['study'] in ['A','C']:assert not equal['legacy_relational']
            if rec['study']=='B':assert equal['legacy_relational'] and equal['l5']
            diffs={name:[float(z['legacy_relational'][a,180+i]),float(z['legacy_relational'][b,180+i])] for i,name in enumerate(RELATIONAL) if z['legacy_relational'][a,180+i]!=z['legacy_relational'][b,180+i]}
            result.update(equal=equal,role_differences=diffs,first_cumulative_separation=next((k for k in ['l0','l1','l2','l3','l4','l5'] if not equal[k]),None),first_direct_separation='roles' if not equal['legacy_relational'] else None)
            feature_patterns.update(diffs.keys())
        focal=rec.get('focal_row')
        if focal is not None:
            i=pos[focal];actual=p['original']['actual'][i];detail={'case_id':case,'row':focal,'actual':actual,'actual_name':CLASSES[actual]}
            for name,table in p.items():
                probability=table['probability'][i];detail[name+'_predicted']=table['predicted'][i];detail[name+'_true_probability']=probability[actual];detail[name+'_probabilities']=probability
            detail['original_static_pattern']=pattern(detail['original_predicted'],detail['static_predicted'],actual)
            detail['lexical_static_pattern']=pattern(detail['lexical_predicted'],detail['static_predicted'],actual)
            detail['true_probability_gain_static_minus_original']=detail['static_true_probability']-detail['original_true_probability']
            detail['hybrid_correct']=detail['hybrid_predicted']==actual
            comparisons.append(detail);result['prediction']=detail
        if rec['study']=='E':
            src,dst,template=rec['query'];a=lookup[src,template];b=lookup[dst,template]
            if (src,dst) not in rank_cache:
                aa=sorted((f for f in fixtures if f['language']==src),key=lambda x:x['template'])
                bb=sorted((f for f in fixtures if f['language']==dst),key=lambda x:x['template'])
                sims,_=method_similarities(aa,bb,[diff(f['before'],f['after'],True) for f in aa],[diff(f['before'],f['after'],True) for f in bb])
                rank_cache[src,dst]=(aa,bb,sims)
            aa,bb,sims=rank_cache[src,dst];qi=next(i for i,f in enumerate(aa) if f['template']==template)
            for arm in ['legacy','relational','edit_tfidf']:
                replay=metrics(sims[arm][qi],qi)
                for key in ['mrr','expected_rank','recall_1']:
                    assert abs(replay[key]-float(rec['ranks'][arm][key]))<1e-9,(case,arm,key)
            result.update(query=a,counterpart=b,ranks=rec['ranks'],criterion=rec['criterion'],
                top_candidates={arm:bb[int(sims[arm][qi].argmax())] for arm in ['legacy','relational','edit_tfidf']},
                shared_role_observations={name:float(a['features']['relational'][180+j]) for j,name in enumerate(RELATIONAL) if a['features']['relational'][180+j]==b['features']['relational'][180+j] and a['features']['relational'][180+j]!=0},
                language_specific_role_differences={name:[float(a['features']['relational'][180+j]),float(b['features']['relational'][180+j])] for j,name in enumerate(RELATIONAL) if a['features']['relational'][180+j]!=b['features']['relational'][180+j]})
            retrieval.append({'case_id':case,'source':src,'target':dst,'template':template,'family':a['family'],**{k+'_rank':v['expected_rank'] for k,v in rec['ranks'].items()}})
        if rec['study']=='B':
            categories=['observed_outcome_unexplained','abstracted_source_identity']
            interpretation='Complete programs differ, but their observed verdict transitions are not independently explained by runtime evidence. No semantic inequivalence or specific missing dependency is established.'
        elif rec['study']=='E':
            categories=['template_correspondence'];interpretation='Ranks quantify exact contextualized-template relevance, separately from the finite-domain behavior label.'
        else:
            flags=set(result.get('role_differences',{})) or {f for e in evidence for f in e['role_flags']}
            categories=sorted(flags) or ['no_role_flag']
            interpretation='These are implemented path-aligned observation counts; flags may reflect alignment errors. Their presence or difference does not establish a behavioral cause or a causal explanation of prediction.'
        annotations.append({'case_id':case,'study':rec['study'],'categories':';'.join(categories),'interpretation':interpretation,'mechanical_status':'verified full-source vectors and/or saved rank trace','human_review':'not performed','codebook_sha256':file_digest(DEST/'codebook.json')})
        verified.append(result)
    lines(DEST/'sampled_cases.jsonl',verified);lines(DEST/'verified_collisions.jsonl',[r for r in verified if 'equal' in r])
    write_table(DEST/'annotations.csv',annotations);write_table(DEST/'prediction_comparisons.csv',comparisons);write_table(DEST/'retrieval_cases.csv',retrieval)
    overlap=[]
    for a,b in itertools.combinations('ABCDE',2):
        ra={x for r in records if r['study']==a for x in r.get('rows',[])};rb={x for r in records if r['study']==b for x in r.get('rows',[])}
        overlap.append({'study_a':a,'study_b':b,'shared_edit_rows':len(ra&rb)})
    write_table(DEST/'overlap.csv',overlap)
    dump(DEST/'qualitative_summary.json',{'samples':dict(Counter(r['study'] for r in records)),'unique_natural_edits':len(cache),'sample_feature_difference_counts':feature_patterns,'annotation_provenance':'computational feature categories plus one assistant interpretation; no independent annotation or agreement estimate','protocol_sha256':file_digest(PROTOCOL),'codebook_sha256':file_digest(DEST/'codebook.json')})
    print('Verified',len(verified),'cases and',len(cache),'unique natural edits',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','annotate']);args=parser.parse_args()
    (prepare if args.stage=='prepare' else annotate)()
