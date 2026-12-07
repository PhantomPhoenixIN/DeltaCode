"""Independently recompute the natural-annotation transfer results from frozen scores."""
import csv,json
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score,average_precision_score
from common import HERE,OUT,ROOT,scores,write_table
from deltacode.pbs import file_digest,atomic_json

def run(expanded=False):
    folder=OUT/('next_revision/external_changeguard_expanded' if expanded else 'next_revision/external_changeguard')
    data=ROOT/'content/datasets/changeguard_next/LExecutorCC/annotated_changes.json'
    source=json.loads(data.read_text());mapping={'semantics_changing':1,'semantics_preserving':0}
    manifest=json.loads((folder/'manifest.json').read_text())
    assert manifest['source_sha256']==file_digest(data)
    assert manifest['protocol_sha256']==file_digest(HERE/'next_revision'/('external_expanded_protocol.json' if expanded else 'external_protocol.json'))
    recomputed=[];checks=[];ids=defaultdict(set)
    for marker in folder.glob('*/*.json'):
        receipt=json.loads(marker.read_text());path=marker.with_suffix('.parquet')
        assert receipt['prediction_sha256']==file_digest(path)
        records=pq.read_table(path).to_pydict();p=np.array(records['probability']);prediction=np.array(records['predicted'])
        actual=np.array([mapping[source[i]['annotation']] for i in records['row_id']])
        assert np.array_equal(prediction,p.argmax(axis=1))
        assert all(source[i]['repo']==receipt['repo'] for i in records['row_id'])
        ids[receipt['arm']].update(records['row_id'])
        score=scores(actual,prediction,p,2)
        for key in ['macro_f1','accuracy','log_loss','brier']:
            assert abs(score[key]-receipt['test'][key])<1e-12
        auc=roc_auc_score(actual,p[:,1]);ap=average_precision_score(actual,p[:,1])
        assert abs(auc-receipt['auc'])<1e-12 and abs(ap-receipt['ap'])<1e-12
        recomputed.append({'repo':receipt['repo'],'arm':receipt['arm'],**{k:score[k] for k in ['macro_f1','accuracy','log_loss']},'auc':auc,'ap':ap})
        checks.append({'repo':receipt['repo'],'arm':receipt['arm'],'rows':len(actual),
            'maximum_normalization_error':float(abs(p.sum(axis=1)-1).max()),
            'true_probability_below_epsilon':int((p[np.arange(len(p)),actual]<np.finfo(float).eps).sum()),
            'prediction_sha256':file_digest(path)})
    assert len(recomputed)==70 and len({tuple(sorted(v)) for v in ids.values()})==1
    assert len(next(iter(ids.values())))==224
    original=list(csv.DictReader((folder/'summary.csv').open()))
    for row in original:
        vals=[r for r in recomputed if r['arm']==row['arm']]
        for metric in ['macro_f1','accuracy','log_loss','auc','ap']:
            assert abs(np.mean([r[metric] for r in vals])-float(row[metric]))<1e-12
    repos=sorted({r['repo'] for r in recomputed});rng=np.random.default_rng(125611)
    weights=rng.multinomial(10,np.full(10,.1),size=10000)
    details=[]
    for arm,baseline in [('original_roles','original'),('tokens_original_roles','tokens_original'),('tokens_original_roles','edited_tokens')]:
        row={'arm':arm,'baseline':baseline,'repositories':10,'replicates':10000}
        for metric in ['macro_f1','accuracy','log_loss','auc','ap']:
            values=np.array([next(r[metric] for r in recomputed if r['repo']==repo and r['arm']==arm)-
                             next(r[metric] for r in recomputed if r['repo']==repo and r['arm']==baseline) for repo in repos])
            if metric=='log_loss':values=-values
            draws=weights@values/10
            row[metric+'_gain']=float(values.mean());row[metric+'_lower']=float(np.quantile(draws,.025));row[metric+'_upper']=float(np.quantile(draws,.975))
        details.append(row)
    write_table(folder/'recomputed_contrasts.csv',details);write_table(folder/'probability_checks.csv',checks)
    aliases={r['repo']:r['url'].split('/commit/')[0] for r in source}
    first_attempt=OUT/'next_revision/external_attempt1/airflow/length.parquet'
    retry_match=None
    if first_attempt.exists() and not expanded:
        old=pq.read_table(first_attempt).to_pydict();new=pq.read_table(folder/'airflow/length.parquet').to_pydict()
        retry_match=old==new;assert retry_match
    atomic_json(folder/'verification.json',{'status':'verified','selected_fits':70,'converged_selected_fits':sum(json.loads(p.read_text())['converged'] for p in folder.glob('*/*.json')),
        'identical_eligible_ids_all_arms':224,'repositories':aliases,'raw_rows':299,'manual_unclear_excluded':75,
        'class_order':['semantics_preserving','semantics_changing'],'metadata_features_used':False,
        'first_failed_serialization_prediction_matches_retry':retry_match,
        'human_label_provenance':'released ChangeGuard author annotations; no new annotations or agreement scores inferred',
        'scope':'nested repository holdout on independent corpus; not zero-shot CodeNet transfer or feature-event ground truth'})

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--expanded-grid',action='store_true');run(parser.parse_args().expanded_grid)
