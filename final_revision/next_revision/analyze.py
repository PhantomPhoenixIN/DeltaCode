"""Recompute attribution, benchmark diagnostics, and compact evidence ledger."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from common import HERE, OUT, PLAN, write_table, scores
from inference import read_arm, paired_bootstrap
from deltacode.pbs import file_digest, atomic_json

DEST=OUT/'next_revision'

def paired(folder_a,folder_b,setting,arm,baseline,seed):
    a,y,ap,pa=read_arm(folder_a,setting,arm)
    b,yb,bp,pb=read_arm(folder_b,setting,baseline)
    if any(a[k]!=b[k] for k in ('row','sample_id','group','actual','previous')):
        raise ValueError('Unpaired prediction inputs')
    result=paired_bootstrap(a['group'],y,ap,bp,pa,pb,9 if setting=='code' else 3,10000,125611+seed)
    ma=scores(y,ap,pa,9 if setting=='code' else 3)
    mb=scores(y,bp,pb,9 if setting=='code' else 3)
    _,inverse=np.unique(a['group'],return_inverse=True)
    n=int(inverse.max())+1
    counts=np.bincount(inverse)
    correct=np.bincount(inverse,weights=(ap==y).astype(int)-(bp==y).astype(int))
    rng=np.random.default_rng(125611+seed)
    draws=rng.multinomial(n,np.full(n,1/n),size=10000)
    accuracy_delta=(draws@correct)/(draws@counts)
    return {'accuracy_lower':float(np.quantile(accuracy_delta,.025)),
            'accuracy_upper':float(np.quantile(accuracy_delta,.975)),
            'seed':seed,'setting':setting,'arm':arm,'baseline':baseline,'rows':len(y),
            'delta_accuracy':ma['accuracy']-mb['accuracy'],**result}

def contrasts():
    differences=[];classrows=[];ledger=[];probability_checks=[]
    for seed in PLAN['seeds']:
        old=OUT/'prediction'/str(seed);new=DEST/str(seed);edit=OUT/'edited_primary'/str(seed)
        pairs=[(old,old,'known','context_original','context_matched'),
               (old,old,'known','context_relational','context_matched'),
               (old,old,'known','context_relational','context_original'),
               (new,new,'known','tokens_original','tokens'),
               (new,new,'known','tokens_original_roles','tokens_original'),
               (new,new,'known','tokens_original_roles','tokens'),
               (new,edit,'code','tokens_original_roles','lexical_original'),
               (new,edit,'code','tokens_original_roles','lexical'),
               (new,new,'code','encoder_tokens_l5','encoder_tokens')]
        for fa,fb,setting,arm,base in pairs:
            if not all((p/f'{setting}-{n}.json').exists() for p,n in [(fa,arm),(fb,base)]):continue
            differences.append(paired(fa,fb,setting,arm,base,seed))
        candidates=[(old,'known',n) for n in ['context_matched','context_original','context_relational']]
        candidates += [(new,'known',n) for n in ['tokens','tokens_original','tokens_original_roles']]
        candidates += [(new,'code','tokens_original_roles'),(edit,'code','lexical'),(edit,'code','lexical_original')]
        candidates += [(new,'code',n) for n in ['encoder_tokens','encoder_tokens_l5']]
        if seed==42:candidates += [(old,'code',n) for n in ['encoder','encoder_l5']]
        for folder,setting,arm in candidates:
            marker=folder/f'{setting}-{arm}.json'
            if not marker.exists():continue
            records,y,p,prob=read_arm(folder,setting,arm)
            metric=scores(y,p,prob,9 if setting=='code' else 3)
            record=json.loads(marker.read_text())
            true_probability=prob[np.arange(len(y)),y]
            probability_checks.append({'seed':seed,'setting':setting,'arm':arm,'rows':len(y),
                'classes':prob.shape[1],'normalization_max_error':float(abs(prob.sum(axis=1)-1).max()),
                'minimum_true_probability':float(true_probability.min()),
                'true_probability_at_or_below_epsilon':int((true_probability<=np.finfo(float).eps).sum()),
                'zero_true_probability':int((true_probability==0).sum()),
                'nonfinite':int((~np.isfinite(prob)).sum())})
            ledger.append({'claim':f'{setting}/{arm}/seed{seed}','task':setting,'population':'historical CodeNet grouped test',
                           'sample_size':len(y),'unit':'edit pair; bootstrap connected group',
                           'comparator':'see paired_contrasts.csv','protocol':'train-only TFIDF/scaling; val-C; multinomial lbfgs',
                           'macro_f1':metric['macro_f1'],'accuracy':metric['accuracy'],'log_loss_nats':metric['log_loss'],
                           'uncertainty':'paired 10000-group percentile by split; conditional on fit',
                           'source':str(marker.relative_to(HERE)), 'sha256':file_digest(marker.with_suffix('.parquet')),
                           'verification':'independently recomputed from saved predictions',
                           'converged':record.get('selected',{}).get('converged'),'fit_seconds':record.get('seconds')})
            for cls,vals in enumerate(metric['per_class']):
                classrows.append({'seed':seed,'setting':setting,'arm':arm,'class':cls,**vals,
                                  'confusion_row':json.dumps(metric['confusion'][cls])})
    write_table(DEST/'paired_contrasts.csv',differences)
    write_table(DEST/'class_metrics.csv',classrows)
    write_table(DEST/'claim_ledger.csv',ledger)
    write_table(DEST/'probability_checks.csv',probability_checks)

def benchmark():
    artifact=OUT/'behavior_fixtures.json'
    content=json.loads(artifact.read_text());rows=content['rows']
    templates=defaultdict(list)
    for row in rows:templates[row['template']].append(row)
    assert len(rows)==1248 and len(templates)==312
    assert len(content["input_domain"])==len(set(map(tuple,content["input_domain"])))==367
    for key,items in templates.items():
        assert len({r['language'] for r in items})==4
        assert len({r['changed'] for r in items})==1
        for r in items:
            assert bool(r['witness'])==r['changed']
            if r['witness']: assert r['witness']['before']!=r['witness']['after']
    source=list(csv.DictReader((OUT/'behavior_predictions.csv').open()))
    groups=defaultdict(list);summary=[]
    # Existing evaluate() uses classes [0,1], column 1; retain that orientation.
    first={key:items[0] for key,items in templates.items()}
    keys=sorted(first)
    families=np.array([first[k]['family'] for k in keys])
    folds={}
    for fold,(_,test) in enumerate(GroupKFold(5).split(keys,groups=families)):
        for i in test:folds[keys[i]]=fold
    for r in source:
        if r['split']!='family_disjoint':continue
        assert int(r['label'])==int(first[r['template']]['changed'])
        groups[r['arm'],r['family']].append(r)
    for (arm,family),vals in groups.items():
        y=np.array([int(r['label']) for r in vals]);p=np.array([float(r['probability']) for r in vals])
        assert len(vals)==12 and len(set(r['template'] for r in vals))==12
        summary.append({'arm':arm,'family':family,'templates':len(vals),'positive':int(y.sum()),
                        'fold':folds[vals[0]['template']], 'auc':roc_auc_score(y,p) if len(set(y))==2 else '',
                        'mean_score':float(p.mean()),'min_score':float(p.min()),'max_score':float(p.max())})
    write_table(DEST/'behavior_by_family.csv',summary)
    contexts=[];foldrows=[]
    for arm in sorted({r['arm'] for r in source}):
        vals=[r for r in source if r['split']=='family_disjoint' and r['arm']==arm]
        for tag,lookup in [('context',{k:first[k]['context'] for k in keys}),('fold',folds)]:
            for group in sorted(set(lookup.values()),key=str):
                sub=[r for r in vals if lookup[r['template']]==group]
                y=np.array([int(r['label']) for r in sub]);p=np.array([float(r['probability']) for r in sub])
                (contexts if tag=='context' else foldrows).append({'arm':arm,tag:group,'templates':len(y),
                    'positive':int(y.sum()),'auc':roc_auc_score(y,p) if len(set(y))==2 else ''})
    write_table(DEST/'behavior_by_context.csv',contexts);write_table(DEST/'behavior_by_fold.csv',foldrows)
    cached_auc={r['arm']:float(r['auc']) for r in csv.DictReader((OUT/'behavior_auc_intervals.csv').open())}
    for arm in ['legacy','relational','l0','l5']:
        selected=[r for r in source if r['split']=='family_disjoint' and r['arm']==arm]
        recomputed=roc_auc_score([int(r['label']) for r in selected],[float(r['probability']) for r in selected])
        assert abs(recomputed-cached_auc[arm])<1e-12
    mixed=sorted({r['family'] for r in summary if r['auc']!=''})
    allfamilies=sorted(set(families))
    atomic_json(DEST/'benchmark_audit.json',{'templates':312,'renderings':1248,'families':26,
        'contexts':12,'fixture_sha256':file_digest(artifact),'domain_inputs':len(content['input_domain']),
        'positive_label':'one witnessed differing output; probability column1 in classes[0,1]',
        'mixed_label_families':mixed,'excluded_single_class_families':sorted(set(allfamilies)-set(mixed)),
        'within_family_macro_auc':{a:float(np.mean([r['auc'] for r in summary if r['arm']==a and r['auc']!='']))
                                  for a in ['legacy','relational','l0','l5']},
        'cross_fold_caveat':'pooled AUC compares independently fitted fold score scales; within-family compares same fitted fold only'})
    # Full-index rows are identical for the two requested hard-negative fractions: retain one.
    retrieval=[r for r in csv.DictReader((OUT/'retrieval_queries.csv').open())
               if r['size']=='312' and r['requested_hard_fraction']=='0.5']
    by=defaultdict(list)
    for r in retrieval: by[r['method']].append(r)
    results=[];perfamily=[];direction=[]
    rng=np.random.default_rng(240631)
    weights=rng.multinomial(26,np.full(26,1/26),size=10000)
    for arm,vals in by.items():
        vals.sort(key=lambda r:(r['family'],r['template'],r['source'],r['target']))
        assert len(vals)==312*12
        row={'arm':arm,'queries':len(vals),'templates':312,'families':26}
        for metric in ['mrr','recall_1','recall_5','tied']:
            means=np.array([np.mean([float(v[metric]) for v in vals if v['family']==f]) for f in allfamilies])
            boot=weights@means/26
            row[metric]=float(means.mean());row[metric+'_lower']=float(np.quantile(boot,.025));row[metric+'_upper']=float(np.quantile(boot,.975))
            if metric=='mrr':
                for f,value in zip(allfamilies,means):perfamily.append({'arm':arm,'family':f,'mrr':value})
        results.append(row)
        for src,dst in sorted(set((r['source'],r['target']) for r in vals)):
            direction.append({'arm':arm,'source':src,'target':dst,'mrr':float(np.mean([float(r['mrr']) for r in vals if r['source']==src and r['target']==dst]))})
    write_table(DEST/'retrieval_full_index.csv',results)
    write_table(DEST/'retrieval_by_family.csv',perfamily)
    write_table(DEST/'retrieval_by_direction.csv',direction)
    atomic_json(DEST/'input_hashes.json',{str(p.relative_to(HERE)):file_digest(p) for p in [artifact,OUT/'behavior_predictions.csv',OUT/'retrieval_queries.csv',OUT/'dependency_coverage.csv']})

if __name__=='__main__':
    DEST.mkdir(exist_ok=True,parents=True)
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','contrasts','benchmark'],default='all')
    stage=parser.parse_args().stage
    if stage in ['all','contrasts']:contrasts()
    if stage in ['all','benchmark']:benchmark()
