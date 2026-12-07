"""Inspect witnesses, retrieval failures, sparse probabilities and external cached scores."""
import csv
import json
from collections import defaultdict
import numpy as np
from sklearn.metrics import average_precision_score
from common import HERE,OUT,write_table
from deltacode.pbs import atomic_json,file_digest
from behavior import BASE,CONTEXT
from retrieval import method_similarities,metrics
from deltacode.codenet_lexical import diff
from inference import read_arm

DEST=OUT/'next_revision'

def run():
    artifact=json.loads((OUT/'behavior_fixtures.json').read_text())
    domain=artifact['input_domain'];rows=artifact['rows']
    assert artifact['oracle_code_sha256']==file_digest(HERE/'behavior.py')
    base={r[0]:r for r in BASE};contexts={r[0]:r for r in CONTEXT}
    for row in rows:
        _,_,_,before,after=base[row['family']]
        _,_,oracle=contexts[row['context']]
        values=[(oracle(before(x,y),x,y),oracle(after(x,y),x,y)) for x,y in domain]
        different=[i for i,(a,b) in enumerate(values) if a!=b]
        assert len(different)==row['differing_inputs']
        assert bool(different)==row['changed']
        if different:
            i=different[0];w=row['witness']
            assert list(domain[i])==w['input'] and values[i]==(w['before'],w['after'])
    # Deterministic selection: fixed Python->C++ direction, then first template lexicographically.
    a=sorted((r for r in rows if r['language']=='python'),key=lambda r:r['template'])
    b=sorted((r for r in rows if r['language']=='cpp'),key=lambda r:r['template'])
    sims,_=method_similarities(a,b,[diff(r['before'],r['after'],True) for r in a],
                              [diff(r['before'],r['after'],True) for r in b])
    examples={}
    for i,row in enumerate(a):
        token=metrics(sims['edit_tfidf'][i],i);role=metrics(sims['relational'][i],i)
        winner=int(sims['relational'][i].argmax())
        kind=('resolved_lexical_ambiguity' if role['recall_1']==1 and token['recall_1']<1 else
              'wrong_enriched_retrieval' if sims['relational'][i,winner]>sims['relational'][i,i]+1e-12 else None)
        if kind and kind not in examples:
            lexical_winner=int(sims['edit_tfidf'][i].argmax())
            examples[kind]={'query':row,'counterpart':b[i],'top_role_candidate':b[winner],
                'top_token_candidate':b[lexical_winner],'token_metrics':token,'role_metrics':role,
                'selection_rule':'first lexicographic template in Python-to-C++ full index satisfying stated criterion'}
    atomic_json(DEST/'retrieval_examples.json',examples)
    # Paired family-level effects use all renderings/directions together within each family.
    family=list(csv.DictReader((DEST/'retrieval_by_family.csv').open()))
    by=defaultdict(dict)
    for r in family:by[r['arm']][r['family']]=float(r['mrr'])
    names=sorted(by['legacy']);rng=np.random.default_rng(240631)
    draws=rng.multinomial(26,np.full(26,1/26),size=10000)
    contrasts=[]
    for arm,baseline in [('relational','legacy'),('relational','edit_tfidf')]:
        values=np.array([by[arm][f]-by[baseline][f] for f in names]);boot=draws@values/26
        contrasts.append({'arm':arm,'baseline':baseline,'delta_mrr':values.mean(),
                          'lower':np.quantile(boot,.025),'upper':np.quantile(boot,.975),
                          'families_positive':int((values>0).sum()),'families_negative':int((values<0).sum()),
                          'family_min_gain':values.min(),'family_max_gain':values.max()})
    write_table(DEST/'retrieval_paired.csv',contrasts)
    # Exact saved issue-level predictions, each repository scored separately.
    swe=list(csv.DictReader((OUT/'swe_predictions.csv').open()));repo=defaultdict(list)
    for r in swe:
        if r['protocol']=='repository':repo[r['arm'],r['fold']].append(r)
    external=[]
    for (arm,fold),vals in repo.items():
        y=[int(r['label']) for r in vals];p=[float(r['probability']) for r in vals]
        external.append({'arm':arm,'repository':fold,'candidates':len(vals),'issues':len(set(r['issue'] for r in vals)),
                         'prevalence':np.mean(y),'average_precision':average_precision_score(y,p)})
    write_table(DEST/'swe_recomputed.csv',external)
    sparse=[]
    for seed in [42,123,2026,3407,7777]:
        for arm in ['lexical','lexical_original','lexical_l5']:
            rec,y,p,prob=read_arm(OUT/'sparse_sensitivity'/str(seed),'code',arm)
            assert np.array_equal(prob.argmax(axis=1),p)
            actual=prob[np.arange(len(y)),y]
            sparse.append({'seed':seed,'arm':arm,'rows':len(y),'row_sum_max_error':float(abs(prob.sum(axis=1)-1).max()),
                           'nonfinite':int((~np.isfinite(prob)).sum()),'zero_true_probabilities':int((actual==0).sum()),
                           'true_probability_below_epsilon':int((actual<np.finfo(float).eps).sum()),
                           'mean_max_probability':float(prob.max(axis=1).mean()),
                           'reported_clipped_log_loss':float(-np.log(np.maximum(actual,np.finfo(float).eps)).mean())})
    write_table(DEST/'sparse_probability_audit.csv',sparse)
    atomic_json(DEST/'witness_check.json',{'renderings':len(rows),'templates':312,'inputs_per_side':len(domain),
        'status':'all stored differing-input counts and first witnesses match independently specified oracle functions',
        'scope':'recomputed oracle values against saved execution records; no claim of fresh four-language runtime rerun',
        'fixture_sha256':file_digest(OUT/'behavior_fixtures.json')})

if __name__=='__main__':run()
