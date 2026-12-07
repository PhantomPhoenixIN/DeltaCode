"""Recheck headline collision and provenance claims against immutable inputs."""
import csv,json
import numpy as np
from common import HERE,OUT,PLAN,write_table
from information import describe
from deltacode.extension_v1.collisions import group_rows
from deltacode.extension_v1.design import matrices
from deltacode.extension_v1.cohort import CLASSES
from deltacode.pbs import atomic_json,file_digest

def run():
    idx,features=matrices();y=np.array([CLASSES.index(v) for v in idx['label_value']])
    results=[]
    prior=list(csv.DictReader((OUT/'conditional_information.csv').open()))
    for name in ['legacy_full','legacy_relational','legacy_dependency']:
        value=describe(group_rows(features[name]),y)
        old=next(r for r in prior if r['representation']==name and r['outcome']=='transition' and r['context']=='none')
        for field in ['accuracy_ceiling','mixed_rows','entropy_nats','opposite_label_pairs']:
            assert abs(float(value[field])-float(old[field]))<1e-10,(name,field)
        results.append({'representation':name,**value})
    coverage=int(np.count_nonzero(features['legacy_dependency'][:,-5]))
    assert coverage==0
    gate=json.loads((OUT/'confirmation_gate.json').read_text())
    blind=OUT/'confirmatory_blind_predictions.json'
    assert gate['prediction_sha256']==file_digest(blind)
    blob=json.loads(blind.read_text())
    keys=list(csv.DictReader((OUT/'confirmatory_screen_keys.csv').open()))
    assert blob['sample_ids']==[r['sample_id'] for r in keys]
    assert len(keys)==4487 and len(set(r['clone_component'] for r in keys))==46
    support=gate['observed_class_support'];assert sum(support)==4487 and min(support)>=20
    source=(HERE/'confirm_evaluate.py').read_text()
    assert source.index('atomic_json(raw,submissions)')<source.index('labels=load_candidate(["label_value"]')
    report={'rows':len(y),'groups':len(set(idx['split_group_id'])),'provenance_eligible':coverage,
            'representations':results,'followup':{'rows':len(keys),'components':46,'minimum_class_support':min(support),
                'frozen_prediction_sha256':file_digest(blind),'prediction_before_label_evidence':'verified source order and frozen digest; no independent external timestamp or preregistration',
                'allowed_author_overlap':True,'near_clone_comparisons':gate['source_screen']['near_clone_comparisons'],
                'bucket_caps':gate['source_screen']['bucket_caps']},
            'verification':'collision statistics recomputed from verified feature shards; follow-up cache and code-order audit'}
    atomic_json(OUT/'next_revision/retention_provenance_check.json',report)

if __name__=='__main__':run()
