"""Export blinded-study extractor predictions privately, without reference labels."""
from collections import Counter
import json
from pathlib import Path
from common import HERE
from deltacode.extension_v1.features import extract,inspect_endpoint,RELATIONAL
from deltacode.pbs import atomic_json,file_digest

def run():
    from deltacode.extension_v1.cohort import load_index
    index=load_index()
    keys=list(__import__('csv').DictReader((HERE/'annotation/private/selection_key.csv').open()))
    groups={row['case_id']:index['split_group_id'][int(row['row'])] for row in keys}
    atomic_json(HERE/'annotation/private/annotation_groups.json',groups)
    packet=HERE/'annotation/private/blinded_cases.jsonl'
    output=HERE/'annotation/private/extractor_events.jsonl'
    feature_output=HERE/'annotation/private/extractor_presence.jsonl'
    with output.open('w') as stream,feature_output.open('w') as feats:
        for line in packet.open():
            case=json.loads(line);old,new,lang=case['before'],case['after'],case['language']
            result=extract(old,new,lang,include_events=True)
            if not result['available']:raise ValueError('Unsupported selected case')
            events=[{'category':category,'before_span':list(e['old_span']),'after_span':list(e['new_span'])}
                    for e in result['events'] for category in e['evidence']]
            names={};left=inspect_endpoint(old,lang,names)['roles'];right=inspect_endpoint(new,lang,names)['roles']
            for path in sorted(left.keys()|right.keys()):
                if path not in right or path in left and left[path][0]!=right[path][0]:
                    events.append({'category':'structural_role_removed','before_span':list(left[path][-2:]),'after_span':None})
                if path not in left or path in right and left[path][0]!=right[path][0]:
                    events.append({'category':'structural_role_added','before_span':None,'after_span':list(right[path][-2:])})
            counts=Counter(e['category'] for e in events)
            assert [counts[k] for k in RELATIONAL]==result['relational']
            stream.write(json.dumps({'case_id':case['case_id'],'complete':True,'events':events,'ambiguous':[],
                'unavailable':[],'notes':'Extractor predictions only; withheld from independent reviewers.'})+'\n')
            feats.write(json.dumps({'case_id':case['case_id'],'counts':dict(zip(RELATIONAL,result['relational']))})+'\n')
    atomic_json(HERE/'results/next_revision/annotation_export.json',{'cases':500,'packet_sha256':file_digest(packet),
        'extractor_events_sha256':file_digest(output),'presence_sha256':file_digest(feature_output),
        'validation':'all exported event category totals match original relational feature counts',
        'human_annotations':0,'ground_truth':'absent'})

if __name__=='__main__':run()
