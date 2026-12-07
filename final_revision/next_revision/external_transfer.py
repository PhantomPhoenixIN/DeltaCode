"""Locked project transfer of ChangeGuard's released manual behavior labels."""
import ast,csv,hashlib,json,keyword,os,subprocess,textwrap,time,tokenize,warnings
from collections import Counter
from io import StringIO
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score
from sklearn.exceptions import ConvergenceWarning
from scipy import sparse
from common import HERE,OUT,ROOT,scores,write_table
from behavior import vectors
from deltacode.codenet_lexical import diff,terms
from deltacode.pbs import atomic_json,file_digest

DEST=OUT/'next_revision/external_changeguard'
SOURCE=ROOT/'content/datasets/changeguard_next'
ARMS=['length','edited_tokens','original','original_roles','l5','tokens_original','tokens_original_roles']
LABEL={'semantics_changing':1,'semantics_preserving':0}
CVALUES=[.1,1.]
PROTOCOL=Path(__file__).with_name('external_protocol.json')

def digest(text):return hashlib.sha256(text.encode()).hexdigest()
def normalized(text):
    tokens=[]
    for token in tokenize.generate_tokens(StringIO(text).readline):
        if token.type in [tokenize.COMMENT,tokenize.ENCODING,tokenize.NL,tokenize.NEWLINE,tokenize.ENDMARKER]:continue
        tokens.append('<id>' if token.type==tokenize.NAME and not keyword.iskeyword(token.string) else token.string)
    return digest(json.dumps(tokens))

def run():
    start=time.monotonic();DEST.mkdir(exist_ok=True,parents=True)
    path=SOURCE/'LExecutorCC/annotated_changes.json'
    expected_blob=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','058c40fc1b4e12a968180a004f65100504b7205a:LExecutorCC/annotated_changes.json'],text=True).strip()
    assert subprocess.check_output(['git','-C',str(SOURCE),'hash-object',str(path)],text=True).strip()==expected_blob
    raw=json.loads(path.read_text());eligible=[];excluded=[]
    for i,row in enumerate(raw):
        # Membership eligibility does not use which of the two supported labels was assigned.
        if row['annotation'] not in LABEL:
            excluded.append({'row':i,'repo':row['repo'],'reason':'authors_unclear_annotation'});continue
        try:
            before,after=[textwrap.dedent(row[k]) for k in ['old_function','new_function']]
            ast.parse(before);ast.parse(after)
            built=vectors(before,after,'python')
            endpoint={digest(before),digest(after),normalized(before),normalized(after)}
        except (SyntaxError,ValueError,IndentationError,tokenize.TokenError) as error:
            excluded.append({'row':i,'repo':row['repo'],'reason':'parse_or_extractor_'+type(error).__name__});continue
        eligible.append({'id':i,'repo':row['repo'],'sha':row['sha'],'before':before,'after':after,'features':built,
                         'endpoints':endpoint,'document':diff(before,after,True)})
    repositories=sorted({r['repo'] for r in eligible})
    write_table(DEST/'exclusions.csv',excluded)
    if len(eligible)<150 or len(repositories)<5:
        atomic_json(DEST/'manifest.json',{'status':'insufficient_eligible_sources','rows':len(eligible),'repositories':repositories});return
    def labels(indices):return np.array([LABEL[raw[eligible[int(i)]['id']]['annotation']] for i in indices])
    count=len(eligible);all_indices=np.arange(count)
    matrices={k:np.array([r['features'][k] for r in eligible]) for k in ['legacy','relational','l5']}
    length=np.array([[len(terms(r['before'])),len(terms(r['after'])),len(terms(r['after']))-len(terms(r['before']))] for r in eligible])
    def purge(train,test):
        seen=set().union(*(eligible[int(i)]['endpoints'] for i in test))
        return np.array([i for i in train if not eligible[int(i)]['endpoints']&seen],dtype=int)
    def build(arm,train,test):
        blocks=[]
        if arm in ['edited_tokens','tokens_original','tokens_original_roles']:
            vectorizer=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,min_df=1,
                                      max_features=25000,ngram_range=(1,2),dtype=np.float64)
            vectorizer.fit(eligible[int(i)]['document'] for i in train)
            blocks.append((vectorizer.transform([eligible[int(i)]['document'] for i in train]),
                           vectorizer.transform([eligible[int(i)]['document'] for i in test])))
        key={'length':None,'original':'legacy','original_roles':'relational','l5':'l5',
             'tokens_original':'legacy','tokens_original_roles':'relational'}.get(arm)
        if arm=='length' or key:
            matrix=length if arm=='length' else matrices[key]
            scaler=StandardScaler().fit(matrix[train])
            blocks.append((scaler.transform(matrix[train]),scaler.transform(matrix[test])))
        combine=lambda vals:sparse.hstack(vals,format='csr') if any(sparse.issparse(v) for v in vals) else np.column_stack(vals)
        return combine([r[0] for r in blocks]),combine([r[1] for r in blocks])
    def fit(x,y,c):
        model=LogisticRegression(C=c,solver='lbfgs',max_iter=10000,tol=1e-4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning);model.fit(x,y)
        assert np.array_equal(model.classes_,[0,1])
        return model,not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    metrics=[];support=[]
    for repo in repositories:
        test=np.array([i for i,r in enumerate(eligible) if r['repo']==repo]);initial=np.setdiff1d(all_indices,test)
        train=purge(initial,test);y=labels(train)
        n0,n1=np.bincount(y,minlength=2)
        support.append({'repo':repo,'eligible_test':len(test),'initial_train':len(initial),'purged_train':len(train),
                        'overlap_removed':len(initial)-len(train),'train_0':n0,'train_1':n1,
                        'raw_or_normalized_endpoint_overlap':0})
        fallback=bool(len(train)<60 or min(n0,n1)<10)
        for arm in ARMS:
            clock=time.monotonic();trials=[]
            if not fallback:
                fold_scores={c:[] for c in CVALUES}
                train_groups=[eligible[int(i)]['repo'] for i in train]
                for tr,va in GroupKFold(3).split(train,groups=train_groups):
                    inner_val=train[va];inner_train=purge(train[tr],inner_val)
                    inner_y=labels(inner_train);inner_truth=labels(inner_val)
                    for c in CVALUES:
                        if len(np.unique(inner_y))<2:
                            prior=np.bincount(inner_y,minlength=2)+1
                            score=f1_score(inner_truth,np.full(len(inner_val),int(prior.argmax())),labels=[0,1],average='macro',zero_division=0)
                        else:
                            x,z=build(arm,inner_train,inner_val);model,converged=fit(x,inner_y,c)
                            score=f1_score(inner_truth,model.predict(z),labels=[0,1],average='macro',zero_division=0)
                        fold_scores[c].append(float(score))
                selected=max(CVALUES,key=lambda c:np.mean(fold_scores[c]))
                x,z=build(arm,train,test);model,converged=fit(x,y,selected)
                probability=model.predict_proba(z);iterations=int(model.n_iter_.max())
                trials=[{'C':c,'inner_macro_f1':values} for c,values in fold_scores.items()]
            else:
                prior=(np.bincount(y,minlength=2)+1)/(len(y)+2)
                probability=np.tile(prior,(len(test),1));selected=None;converged=None;iterations=None
            assert np.isfinite(probability).all() and np.allclose(probability.sum(axis=1),1,atol=1e-12)
            folder=DEST/repo.replace('/','_');folder.mkdir(exist_ok=True)
            prediction_path=folder/(arm+'.parquet')
            # Freeze held-out predictions before this fold's label accessor is called for scoring.
            pq.write_table(pa.table({'row_id':[eligible[int(i)]['id'] for i in test],
                'repo':[repo]*len(test),'sha':[eligible[int(i)]['sha'] for i in test],
                'predicted':probability.argmax(axis=1),'probability':probability.tolist()}),prediction_path)
            truth=labels(test)
            result=scores(truth,probability.argmax(axis=1),probability,2)
            both=len(np.unique(truth))==2
            point={'repo':repo,'arm':arm,'rows':len(test),'positive':int(truth.sum()),'prevalence':float(truth.mean()),
                   'macro_f1':result['macro_f1'],'accuracy':result['accuracy'],'log_loss':result['log_loss'],
                   'auc':roc_auc_score(truth,probability[:,1]) if both else None,
                   'ap':average_precision_score(truth,probability[:,1]) if both else None,
                   'converged':converged,'C':selected,'iterations':iterations,'fallback':fallback,
                   'seconds':time.monotonic()-clock}
            atomic_json(prediction_path.with_suffix('.json'),{**point,'test':result,'trials':trials,
                'prediction_sha256':file_digest(prediction_path),'protocol_sha256':file_digest(PROTOCOL)})
            metrics.append(point);print(repo,arm,result['macro_f1'],flush=True)
    write_table(DEST/'fold_metrics.csv',metrics);write_table(DEST/'support.csv',support)
    aggregate=[]
    for arm in ARMS:
        values=[r for r in metrics if r['arm']==arm]
        aggregate.append({'arm':arm,'repositories':len(values),'rows':sum(r['rows'] for r in values),
            'both_class_repos':sum(r['auc'] is not None for r in values),
            **{k:float(np.mean([r[k] for r in values if r[k] is not None])) for k in ['macro_f1','accuracy','log_loss','auc','ap']}})
    write_table(DEST/'summary.csv',aggregate)
    rng=np.random.default_rng(125611);weights=rng.multinomial(len(repositories),np.full(len(repositories),1/len(repositories)),size=10000)
    comparisons=[]
    for arm,baseline in [('original_roles','original'),('tokens_original_roles','tokens_original'),('tokens_original_roles','edited_tokens')]:
        row={'arm':arm,'baseline':baseline,'repositories':len(repositories),'replicates':10000}
        for metric in ['macro_f1','accuracy','log_loss']:
            per=np.array([next(r[metric] for r in metrics if r['repo']==repo and r['arm']==arm)-
                          next(r[metric] for r in metrics if r['repo']==repo and r['arm']==baseline) for repo in repositories])
            if metric=='log_loss':per=-per
            draws=weights@per/len(repositories)
            row[metric+'_gain']=float(per.mean());row[metric+'_lower']=float(np.quantile(draws,.025));row[metric+'_upper']=float(np.quantile(draws,.975))
        comparisons.append(row)
    write_table(DEST/'paired_contrasts.csv',comparisons)
    all_labels=labels(all_indices)
    atomic_json(DEST/'manifest.json',{'status':'complete' if np.bincount(all_labels,minlength=2).min()>=20 else 'insufficient_label_support',
        'revision':'058c40fc1b4e12a968180a004f65100504b7205a','source_sha256':file_digest(path),
        'protocol_sha256':file_digest(PROTOCOL),'license_sha256':file_digest(SOURCE/'LICENSE'),
        'raw_rows':len(raw),'eligible_rows':count,'class_support':np.bincount(all_labels,minlength=2).tolist(),
        'repositories':repositories,'exclusions':dict(Counter(r['reason'] for r in excluded)),
        'seconds':time.monotonic()-start,'cpu_job':os.getenv('PBS_JOBID'),'note':'author-provided manual labels; no natural code executed; no extractor-event ground truth or independent agreement score inferred'})

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--expanded-grid',action='store_true')
    if parser.parse_args().expanded_grid:
        DEST=OUT/'next_revision/external_changeguard_expanded'
        CVALUES=[.001,.01,.1,1.,10.,100.,1000.]
        PROTOCOL=Path(__file__).with_name('external_expanded_protocol.json')
    run()
