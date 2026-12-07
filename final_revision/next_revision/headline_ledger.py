"""One row per headline contrast with explicit evidence level and analysis unit."""
import csv,json
from statistics import mean
from common import HERE,OUT,write_table
from deltacode.pbs import file_digest

DEST=OUT/'next_revision'
def records(name):return list(csv.DictReader((DEST/name).open()))

def run():
    rows=[]
    def add(claim,task,population,n,unit,comparator,protocol,metric,value,uncertainty,source,status):
        rows.append(dict(claim=claim,task=task,population=population,sample_size=n,analysis_unit=unit,
            comparator=comparator,fitting_protocol=protocol,metric=metric,estimate=value,uncertainty=uncertainty,
            source_artifact=source,evidence_status=status))
    retained=json.loads((DEST/'retention_provenance_check.json').read_text())
    for r in retained['representations']:
        add(r['representation']+' ceiling','nine-transition ambiguity','fixed CodeNet cohort',153388,'edit pair within exact-vector group',
            'same cohort, original vector','no fitting; canonical exact float serialization','empirical accuracy ceiling',r['accuracy_ceiling'],
            'descriptive finite cohort; no population CI','results/next_revision/retention_provenance_check.json',
            'independently recomputed from verified static feature shards')
    claims=records('claim_ledger.csv');effects=records('paired_contrasts.csv')
    for setting,arm,base in [('known','context_relational','context_matched'),('known','context_relational','context_original'),
                             ('known','tokens_original_roles','tokens_original'),('code','tokens_original_roles','lexical_original'),
                             ('code','encoder_tokens_l5','encoder_tokens')]:
        subset=[r for r in effects if r['setting']==setting and r['arm']==arm and r['baseline']==base]
        if not subset:continue
        for metric in ['delta_macro_f1','delta_accuracy','log_loss_gain_nats']:
            add(f'{setting}: {arm} minus {base}',setting+' prediction','previously examined CodeNet grouped splits',
                '29152 in seed42; 28479--33953 per split','pair; connected-test-group bootstrap',base,
                'multinomial lbfgs; train-only scaling/TFIDF; validation macro-F1 C selection',metric,
                mean(float(r[metric]) for r in subset),f'{len(subset)} split(s); 10000 paired group resamples per split; mean descriptive; no pooled independent-split CI',
                'results/next_revision/paired_contrasts.csv','verified against saved predictions and independently recomputed metrics')
    retrieval=records('retrieval_full_index.csv')
    for arm in ['edit_tfidf','legacy','relational']:
        r=next(r for r in retrieval if r['arm']==arm)
        add(arm+' full-index retrieval','template correspondence','authored 26 families x12 contexts x4 languages',
            '312 templates, 3744 language-direction queries','transformation family; contexts and directions kept together','original vector; edited-token baseline',
            'cosine similarity; lexical vocabulary fitted on candidate documents; uniform tie metrics','MRR',r['mrr'],
            f"95% family percentile CI [{r['mrr_lower']}, {r['mrr_upper']}]; fixed candidate index",'results/next_revision/retrieval_full_index.csv; results/next_revision/retrieval_rank_trace.csv',
            'independently recomputed from source feature similarities for all 11232 headline query-method ranks; exact match to saved tie-aware ranks')
    behavior=list(csv.DictReader((OUT/'behavior_auc_intervals.csv').open()))
    for arm in ['legacy','relational']:
        r=next(r for r in behavior if r['arm']==arm)
        add(arm+' pooled behavior','witnessed finite-domain change','312 authored contextualized templates',312,
            'family-disjoint scores, averaged language renderings; family bootstrap','original vector',
            'fixed C1 logistic, GroupKFold5 on family; positive=one witnessed difference','ROC-AUC',r['auc'],
            f"95% fixed-score family interval [{r['auc_lower']}, {r['auc_upper']}]; cross-fold scale caveat",'results/behavior_predictions.csv; results/behavior_auc_intervals.csv',
            'verified against saved predictions; orientation, joins and within-family values independently recomputed')
    swe=records('swe_recomputed.csv')
    for arm in ['length','original','relational']:
        sub=[r for r in swe if r['arm']==arm]
        add(arm+' SWE-bench repository holdout','recorded test-suite resolution','fixed SWE candidate pool',
            '416 candidates across318 issues; 7 eligible repositories','candidate scores within repository; issue grouping','length',
            'saved issue- and endpoint-purged repository holdouts','mean repository AP',mean(float(r['average_precision']) for r in sub),
            'descriptive repository mean; issue-bootstrap intervals retained separately','results/next_revision/swe_recomputed.csv',
            'independently recomputed from saved candidate predictions')
    add('restricted argument-provenance coverage','feature availability','fixed CodeNet cohort',153388,'edit pair',
        'eligibility indicator','no fitting','eligible pairs',retained['provenance_eligible'],'exact observed count',
        'results/next_revision/retention_provenance_check.json','independently recomputed from verified static features')
    add('unused-problem follow-up support','separate source-screened CodeNet evaluation','same-source unused problem components',4487,
        '46 publisher components','historical seed42 models','frozen predictions before label-read in code; authors may recur',
        'minimum transition support',retained['followup']['minimum_class_support'],
        '28 minimum class support; 549 capped clone buckets; no independent external timestamp',
        'results/confirmation_gate.json; results/next_revision/retention_provenance_check.json','verified frozen cache digest and source order; not independent external confirmation')
    for suffix,scope in [('external_changeguard','locked two-point grid'),('external_changeguard_expanded','exploratory seven-point grid')]:
        base=DEST/suffix
        if not (base/'verification.json').exists():continue
        for value in csv.DictReader((base/'summary.csv').open()):
            add(scope+': '+value['arm'],'released manual behavior annotation','ChangeGuard natural Python function edits',224,
                'equal-repository metric mean;10 held-out projects','length and edited-token controls',
                'nested3-fold project validation; train-only transforms; '+scope,
                'macroF1; accuracy; ROC-AUC; NLL nats per pair',
                json.dumps({k:float(value[k]) for k in ['macro_f1','accuracy','auc','log_loss']}),
                'paired10000-project-resample intervals in recomputed_contrasts.csv; fitted models fixed',
                'results/next_revision/'+suffix+'/summary.csv; verification.json',
                'independently recomputed from frozen per-example probabilities and author labels')
        for value in csv.DictReader((base/'recomputed_contrasts.csv').open()):
            add(scope+': '+value['arm']+' minus '+value['baseline'],'released manual behavior annotation',
                'ChangeGuard natural Python function edits',224,'paired repository contrast;10 projects',value['baseline'],
                'same eligibility, nested selection and transforms; '+scope,'delta macroF1',value['macro_f1_gain'],
                '['+value['macro_f1_lower']+', '+value['macro_f1_upper']+'];10000 conditional paired project resamples',
                'results/next_revision/'+suffix+'/recomputed_contrasts.csv',
                'independently recomputed from frozen per-example probabilities and author labels')
    diagnostic=DEST/'unchanged_context_diagnostic.json'
    if diagnostic.exists():
        result=json.loads(diagnostic.read_text())
        add('Unchanged-callee behavioral collision','bounded-execution diagnostic','two authored helper contexts x4 languages',8,
            'two template identities repeated in four languages','addition versus subtraction helper, same call permutation',
            '367 fixed inputs per endpoint; sandboxed execution; independent arithmetic reference functions',
            'equal vectors for original, original+roles and L0--L5',
            sum(sum(r['equal_vectors'].values()) for r in result['rows']),
            '32 deterministic equality checks; not a population interval or another performance cohort',
            'results/next_revision/unchanged_context_diagnostic.json','independently executed and checked')
    agent=DEST/'agent_audit/summary.json'
    if agent.exists():
        r=json.loads(agent.read_text());v=r['agent_event_agreement']['f1']
        add('Agent-assisted pre-adjudication event agreement','syntactic event annotation consistency',
            'language-balanced subset of enriched natural-edit packet',r['cases'],
            str(r['connected_groups'])+' connected cohort groups; fixed same-family AI passes',
            'two fresh-context AI passes, no human reference','fixed20-category rubric; endpointIoU>=0.5; symmetric abstention',
            'event Dice',v['estimate'],str(v['ci95'])+';10000 conditional group resamples; not corpus or model-generation uncertainty',
            'results/next_revision/agent_audit/pre_adjudication_agreement.json',
            'independently scored saved AI annotations; not correctness validation')
    write_table(DEST/'headline_ledger.csv',rows)

if __name__=='__main__':run()
