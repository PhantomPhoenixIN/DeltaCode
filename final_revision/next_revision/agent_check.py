"""Mechanical fixtures for the added audit pipeline, not natural edit gold labels."""
from agent_analyze import validate,symmetric_eligible,pooled_score,taxonomy
from annotation_score import score

e={'category':'operand_swap','before_span':[0,3],'after_span':[0,3]}
a={'x':{'complete':True,'events':[e],'ambiguous':[],'unavailable':[]}}
b={'x':{'complete':True,'events':[],'ambiguous':['operand_swap'],'unavailable':[]}}
aa,bb=symmetric_eligible(a,b)
assert aa['x']['events']==bb['x']['events']==[]
assert aa['x']['ambiguous']==bb['x']['ambiguous']==['operand_swap']
cases={'x':{'language':'C','before':'abc','after':'bac'}}
assert validate(a,cases)['span_endpoints_checked']==2
for bad in [{'category':'invented','before_span':[0,3],'after_span':[0,3]},
            {**e,'before_span':[0,5]}, {**e,'before_span':[0,1.5]}]:
    try:validate({'x':{**a['x'],'events':[bad]}},cases)
    except (ValueError,TypeError):pass
    else:raise AssertionError('Malformed event accepted')
try:validate({'x':{**a['x'],'events':[e,e]}},cases)
except ValueError:pass
else:raise AssertionError('Duplicates accepted')
try:validate({'x':{**a['x'],'events':[{**e,'before_span':[0,1]}]}},{'x':{**cases['x'],'before':'ébc'}})
except UnicodeDecodeError:pass
else:raise AssertionError('UTF8 split accepted')
a2={**a,'y':a['x']};b2={**a,'y':{'complete':True,'events':[],'ambiguous':[],'unavailable':[]}}
r=pooled_score(a2,b2,{'x':'g1','y':'g2'},1000)
assert (r['tp'],r['fp'],r['fn'])==(1,0,1)
assert r['precision']['estimate']==1 and r['recall']['estimate']==.5
s=score(a2,b2,1000,casegroups={'x':'g1','y':'g2'})['operand_swap']
assert s['finite_bootstrap_replicates']['precision']<1000
assert s['finite_bootstrap_replicates']['recall']==1000
assert len(taxonomy())==20
print('Agent audit: paired abstention, pooling, span validation and undefined-bootstrap fixtures passed.')
