"""Mechanically specified tests; these do not simulate human review."""
import json
from pathlib import Path
from annotation_score import match_events, score, agreement, load

event={'category':'operand_swap','before_span':[7,10],'after_span':[7,10]}
assert match_events([event,event],[event])==1
assert match_events([event],[event,event])==1
assert match_events([{**event,'category':'literal_substitution'}],[event])==0
assert match_events([{**event,'before_span':[20,23]}],[event])==0
insert={**event,'before_span':None}
assert match_events([insert],[event])==0
assert match_events([insert],[insert])==1
ref={'one':{'events':[event],'complete':True},'two':{'events':[event],'complete':True}}
pred={'one':{'events':[event,event],'complete':True},'two':{'events':[],'complete':True}}
result=score(ref,pred,1000)['operand_swap']
assert (result['tp'],result['fp'],result['fn'])==(1,1,1)
assert result['precision']['estimate']==.5 and result['recall']['estimate']==.5
excluded={'one':{'events':[event],'ambiguous':['operand_swap'],'complete':True},'two':{'events':[event],'complete':True}}
assert score(excluded,pred,1000)['operand_swap']['excluded_ambiguous_or_unavailable']==1
assert agreement(ref,ref,['operand_swap'])['operand_swap']['kappa'] is None
assert score(ref,pred,1000,casegroups={'one':'g','two':'g'})['operand_swap']['f1']['bootstrap_95ci']==[None,None]
pilot=load(Path(__file__).parents[1]/'annotation/pilot_examples.jsonl')
pilot_scores=score(pilot,pilot,1000)
assert pilot_scores['operand_swap']['f1']['estimate']==1
assert pilot_scores['operator_substitution']['f1']['estimate']==1
out=Path(__file__).parents[1]/'results/next_revision/annotation_scorer_check.json'
out.parent.mkdir(exist_ok=True,parents=True)
out.write_text(json.dumps({'status':'passed','checks':13,'scope':'explicit event fixtures only; no human annotations',
                           'known_counts':result},indent=2)+'\n')
print('Annotation scorer: fixture checks passed; no human annotation scores computed.')
