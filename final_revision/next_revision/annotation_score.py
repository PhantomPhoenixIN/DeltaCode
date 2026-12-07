"""Score exhaustive reference events; no human labels are supplied by this script."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

def span_match(a,b,threshold=.5):
    if a is None or b is None:return a is None and b is None
    intersection=max(0,min(a[1],b[1])-max(a[0],b[0]))
    union=max(a[1],b[1])-min(a[0],b[0])
    return union>0 and intersection/union>=threshold

def match_events(predicted,reference):
    if not predicted or not reference:return 0
    eligible=np.asarray([[a['category']==b['category'] and
                          span_match(a['before_span'],b['before_span']) and
                          span_match(a['after_span'],b['after_span']) for b in reference] for a in predicted],dtype=int)
    i,j=linear_sum_assignment(-eligible)
    return int(eligible[i,j].sum())

def load(path):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    out={r['case_id']:r for r in rows}
    if len(out)!=len(rows):raise ValueError('Duplicate case IDs')
    for row in rows:
        if not row.get('complete'):raise ValueError('Incomplete reference review')
        for event in row['events']:
            spans=[event[k] for k in ['before_span','after_span']]
            if all(s is None for s in spans):raise ValueError('Event needs evidence span')
            if any(s is not None and (len(s)!=2 or s[0]<0 or s[1]<=s[0]) for s in spans):
                raise ValueError('Invalid byte span')
    return out

def score(reference,predicted,replicates=10000,casegroups=None):
    if set(reference)!=set(predicted):raise ValueError('Prediction/reference case mismatch; include empty predictions')
    taxonomy=set(re.findall(r'\| ([a-z_]+) \|',(Path(__file__).parents[1]/'annotation/GUIDE.md').read_text()))
    categories=sorted(taxonomy|{e['category'] for r in [*reference.values(),*predicted.values()] for e in r['events']})
    output={}
    for category in categories:
        counts=[];case_ids=[];excluded=0
        for case in sorted(reference):
            ref=reference[case]; pred=predicted[case]
            if category in ref.get('ambiguous',[]) or category in ref.get('unavailable',[]):
                excluded+=1;continue
            a=[e for e in pred['events'] if e['category']==category]
            b=[e for e in ref['events'] if e['category']==category]
            tp=match_events(a,b);counts.append((tp,len(a)-tp,len(b)-tp));case_ids.append(case)
        values=np.asarray(counts,dtype=int).reshape(-1,3)
        def metrics(c):
            tp,fp,fn=np.moveaxis(c,-1,0)
            return np.stack([np.divide(tp,tp+fp,out=np.full_like(tp,np.nan,dtype=float),where=tp+fp>0),
                             np.divide(tp,tp+fn,out=np.full_like(tp,np.nan,dtype=float),where=tp+fn>0),
                             np.divide(2*tp,2*tp+fp+fn,out=np.full_like(tp,np.nan,dtype=float),where=2*tp+fp+fn>0)],axis=-1)
        summed=values.sum(axis=0);point=metrics(summed.astype(float))
        if casegroups is not None:
            _,inverse=np.unique([casegroups[k] for k in case_ids],return_inverse=True)
            clustered=np.zeros((int(inverse.max())+1 if len(inverse) else 0,3),dtype=int)
            np.add.at(clustered,inverse,values)
        else:clustered=values
        rng=np.random.default_rng(692061)
        samples=[]
        if len(clustered)>=2:
            for start in range(0,replicates,250):
                weights=rng.multinomial(len(clustered),np.full(len(clustered),1/len(clustered)),size=min(250,replicates-start))
                samples.extend(metrics(weights@clustered))
        limits=[];finite_counts=[]
        for i in range(3):
            finite=np.array(samples)[:,i] if samples else np.array([])
            finite=finite[np.isfinite(finite)];finite_counts.append(len(finite))
            limits.append(np.quantile(finite,[.025,.975]).tolist() if len(finite) else [None,None])
        output[category]={'tp':int(summed[0]),'fp':int(summed[1]),'fn':int(summed[2]),'eligible_cases':len(values),
                          'bootstrap_unit':'connected cohort group' if casegroups is not None else 'annotated case',
                          'bootstrap_groups':len(clustered),
                          'reference_positive_groups':int(((clustered[:,0]+clustered[:,2])>0).sum()),
                          'prediction_positive_groups':int(((clustered[:,0]+clustered[:,1])>0).sum()),
                          'bootstrap_replicates_requested':replicates,
                          'finite_bootstrap_replicates':dict(zip(['precision','recall','f1'],finite_counts)),
                          'excluded_ambiguous_or_unavailable':excluded,'support':int(summed[0]+summed[2]),
                          **{k:{'estimate':float(v) if np.isfinite(v) else None,'bootstrap_95ci':ci}
                             for k,v,ci in zip(['precision','recall','f1'],point,limits)}}
    return output

def agreement(a,b,categories):
    if set(a)!=set(b):raise ValueError('Reviewers did not cover same cases')
    output={}
    for category in categories:
        pairs=[]
        for case in a:
            if any(category in r.get('ambiguous',[])+r.get('unavailable',[]) for r in [a[case],b[case]]):continue
            pairs.append(tuple(int(any(e['category']==category for e in r['events'])) for r in [a[case],b[case]]))
        n=len(pairs);counts=Counter(pairs)
        observed=sum(x==y for x,y in pairs)/n if n else None
        pa=sum(x for x,y in pairs)/n if n else 0;pb=sum(y for x,y in pairs)/n if n else 0
        expected=pa*pb+(1-pa)*(1-pb)
        output[category]={'paired_cases':n,'agreement':observed,'kappa':(observed-expected)/(1-expected) if n and expected<1 else None,
                          'binary_contingency':{f'{x},{y}':counts[x,y] for x in [0,1] for y in [0,1]}}
    return output

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('reference');parser.add_argument('prediction');parser.add_argument('--output',required=True);parser.add_argument('--groups')
    args=parser.parse_args();Path(args.output).write_text(json.dumps(score(load(args.reference),load(args.prediction),casegroups=json.loads(Path(args.groups).read_text()) if args.groups else None),indent=2)+'\n')
