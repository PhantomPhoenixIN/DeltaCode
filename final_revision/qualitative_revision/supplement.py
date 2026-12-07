"""Build supplementary tables, overlap audit and claim/evidence records."""
from pathlib import Path
import sys,json,csv,itertools,hashlib
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from study import DEST,HERE,OUT,ROOT,dump,lines
from common import write_table
records=list(map(json.loads,(DEST/'selection.jsonl').read_text().splitlines()));src=json.loads((DEST/'source_records.local.json').read_text());over=[]
for a,b in itertools.combinations('ABCD',2):
 ra={r for c in records if c['study']==a for r in c['rows']};rb={r for c in records if c['study']==b for r in c['rows']}
 def vals(rows,key):return {src[str(r)][key] for r in rows}
 def ends(rows):return {src[str(r)][key] for r in rows for key in ['source_hash_before','source_hash_after']}
 over.append({'study_a':a,'study_b':b,'edit_rows':len(ra&rb),'problems':len(vals(ra,'problem_id')&vals(rb,'problem_id')),'clone_components':len(vals(ra,'split_group_id')&vals(rb,'split_group_id')),'exact_source_endpoints':len(ends(ra)&ends(rb))})
write_table(DEST/'overlap_detailed.csv',over)
# Attach all original receipt configurations to the comparisons; pure representation causality is not claimed.
from study import prediction_paths
configs=[]
for seed in [42,123,2026,3407,7777]:
 for arm,path in prediction_paths(seed).items():
  r=json.loads(path.with_suffix('.json').read_text());configs.append({'seed':seed,'arm':arm,'prediction_path':str(path.relative_to(HERE)),'prediction_sha256':r['prediction_sha256'],'protocol_sha256':r['protocol_sha256'],'selected':r['selected'],'dimensions':r['dimensions']})
dump(DEST/'prediction_settings.json',configs)
rows=list(csv.DictReader((DEST/'collision_decomposition.csv').open()));tex=[]
for r in rows:
 tex.append(r['representation'].replace('_',r'\_')+' & '+f"{int(r['mixed_groups']):,} & {int(r['rows_in_mixed_groups']):,} & {round(float(r['empirical_error_floor'])*153388):,} & {int(r['mixed_label_pairs']):,} & {float(r['empirical_accuracy_ceiling']):.4f} & {float(r['entropy_nats']):.4f}"+r'\\')
(HERE/'manuscript/qualitative_decomposition.tex').write_text('\n'.join(tex))
new=[('RQ1 / Qualitative A','Full-cohort role enrichment separates 199458764 opposite-label pairs; largest parent accounts for94.4268%','CodeNet153388','legacy_full vs legacy_relational','finite-cohort canonical float32 partition','artifacts/qualitative/concentration_summary.json','fig:qual-collisions; sec:qualitative','exact descriptive enumeration','global groups; cross-language pairs included'),
('Qualitative design','150 sampled units; A30 B30 C30 D40 E20;220 unique natural edits','CodeNet and authored312','all named settings','frozen stratified selection','artifacts/qualitative/eligibility_summary.csv','SectionXII.A','descriptive sample','not population prevalence; one assistant'),
('Qualitative A','All30 sampled A contrasts already separate at L0','CodeNet sample','legacy_full,legacy_relational,L0','full-source re-extraction','artifacts/qualitative/verified_collisions.jsonl','fig:qual-collisions; tab:qual-categories','exact equality/separation','direct versus cumulative paths differ'),
('Qualitative B','30 persistent contrasts equal under original,roles andL5','CodeNet sample','legacy_full,legacy_relational,L5','full-source canonical equality','artifacts/qualitative/verified_collisions.jsonl','fig:qual-collisions','exact equality','judge differences not behavioral proof'),
('Qualitative B','14 numeric,8 name/API/header,8 other context primary categories','CodeNet30 sampled persistent contrasts','strongest collision','single-assistant source inspection','artifacts/qualitative/interpretive_annotations.csv','fig:qual-complementarity panel B','no inferential interval','interpretive taxonomy; no human reliability estimate'),
('Qualitative C','8686 held-out resolved-ambiguity rows:5013 wrong/wrong,17 corrected,5 harmed,3651 correct/correct','CodeNet seed42','matched original vs roles','9-class unweighted multinomial; historical split','artifacts/qualitative/population_details.json','tab:resolution-prediction','full descriptive enumeration','resolution uses full-cohort labels retrospectively'),
('Qualitative D','10499 both correct;12624 both wrong;3233 tokens only;2796 static only;415 hybrid only','CodeNet seed42 n29152','tokens,roles,hybrid','matched learner/grid/convergence; per-arm C','artifacts/qualitative/predictive_complementarity.csv','fig:qual-complementarity panel A','paired descriptive counts','hybrid-only overlaps both-wrong; no pooled split inference'),
('Qualitative D','D20 unchanged executable suffix despite107 added and107 removed role observations','CodeNet single C++ edit','path matcher','byte-anchor correspondence check','artifacts/qualitative/D20_anchor_check.json','SectionXII.E','mechanical source equality','not behavioral equivalence'),
('Qualitative E','Q-E01 ranks156.5,1,5;Q-E08 ranks156.5,156.5,1','authored312 index','original,roles,tokens','full-index tie-averaged ranking','artifacts/qualitative/retrieval_cases.csv','SectionXII.F','replayed similarities and ranks','exact contextualized template relevance'),
('Qualitative B','Fresh four-language unchanged-callee execution preserves all checked vector collisions','authored helper diagnostic','original,roles,L0–L5','367-domain sandboxed execution','artifacts/qualitative/execution_witnesses.json','SectionXII.C','direct executable references','bounded domain only;outside150 cases')]
claims=[]
for i,r in enumerate(csv.DictReader((OUT/'next_revision/headline_ledger.csv').open()),1):
 claims.append({'claim_id':f'H{i:03}','manuscript_section':r['task'],'claim':r['claim'],'supporting_experiment':r['fitting_protocol'],'dataset':r['population'],'representation_setting':r['comparator'],'evaluation_setting':r['analysis_unit'],'result_artifact':'; '.join(str(Path(r['source_artifact'].split(';')[0].strip()).parent / q.strip()) if '/' not in q.strip() else q.strip() for q in r['source_artifact'].split(';')),'table_or_figure':'existing main/appendix table and headline ledger','statistical_support':r['uncertainty'],'qualification':r['evidence_status'],'verification_status':'preserved claim ledger; source/output hashes and key recomputations recorded separately'})
for i,r in enumerate(new,1):
 sec,claim,dataset,rep,ev,path,table,stats,qual=r
 claims.append({'claim_id':f'Q{i:03}','manuscript_section':sec,'claim':claim,'supporting_experiment':'qualitative-20261207-v1','dataset':dataset,'representation_setting':rep,'evaluation_setting':ev,'result_artifact':path,'table_or_figure':table,'statistical_support':stats,'qualification':qual,'verification_status':'computed and verified; interpretive claims explicitly identified'})
# Map headline claims to concrete manuscript tables/figures instead of a generic ledger reference.
for i,row in enumerate(claims[:50],1):
    if i<=3:where='sec:rq1; tab:collision; fig:collision-refinement'
    elif i<=9:where='sec:rq2 known prior; tab:context-effects; tab:known-prior'
    elif i<=15:where='sec:rq2 roles above edited tokens; tab:next-matched; fig:next-controls'
    elif i<=18:where='sec:rq2 encoder complementarity; tab:next-encoder'
    elif i<=21:where='sec:rq3; tab:next-retrieval'
    elif i<=23:where='sec:rq3 family-disjoint behavior; fig:expanded-tasks'
    elif i<=26:where='sec:rq5 repository holdout; tab:repo-holdout'
    elif i==27:where='sec:rq1 coverage; supplementary decomposition'
    elif i==28:where='sec:rq5 follow-up; tab:final-confirmation'
    elif i<=38:where='sec:rq5 external annotation transfer; tab:external-annotations'
    elif i<=48:where='Appendix Natural-Change Annotation Transfer: Complete Controls, equal-repository table'
    elif i==49:where='RQ3 behavioral collision after role enrichment; Qualitative B diagnostic'
    else:where='app:agent-audit; extraction reliability'
    row['table_or_figure']=where
# Preserve the broader historical trace map as additional, explicitly scoped claims.
import glob
for i,r in enumerate(csv.DictReader((HERE/'reports/claim_to_evidence.csv').open()),1):
    source=r['source'];resolved=[]
    # Expand known path shorthand without assuming an outcome exists.
    for item in source.split(';'):
        item=item.strip().replace('{seed}','*')
        if ' and code-' in item:
            first,second=item.split(' and ');items=[first,str(Path(first).parent/second)]
        else:items=[item]
        for item in items:
            candidates=[]
            for root in [HERE,ROOT]:
                candidates=[Path(x) for x in glob.glob(str(root/item)) if Path(x).is_file()]
                if candidates:break
            if not candidates:raise ValueError(('Missing historical claim support',r['claim'],item))
            resolved.extend(str(p.relative_to(HERE)) if p.is_relative_to(HERE) else '../'+str(p.relative_to(ROOT)) for p in candidates)
    text=r['claim'].lower()
    if 'quixbugs' in text:where='tab:quix-retrieval; Supporting QuixBugs Retrieval appendix'
    elif 'gumtree' in text:where='tab:gumtree-comparison'
    elif 'chronolog' in text:where='tab:temporal-support'
    elif 'calibrat' in text or 'ece' in text:where='Projection and Calibration Sensitivities appendix'
    elif 'dice' in text or 'ai reference' in text or 'java class' in text:where='app:agent-audit; sec:rq6'
    elif 'latency' in text or 'storage' in text:where='sec:rq6; fig:measured-static-cost'
    elif 'entropy' in text or 'ceiling' in text:where='sec:rq1; tab:collision; fig:collision-refinement'
    elif 'direction' in text:where='sec:rq2 full-cohort directional controls'
    elif 'fusion' in text or 'encoder' in text or 'qwen' in text:where='sec:rq2; tab:final-encoder; Secondary Decoder appendix'
    elif 'behavior' in text or '312' in text:where='sec:rq3; fig:expanded-tasks'
    elif 'author' in text or 'follow-up' in text:where='sec:rq5; tab:final-confirmation'
    else:where='Experimental Design and corresponding Results and Artifact Map appendix'
    claims.append({'claim_id':f'P{i:03}','manuscript_section':where,'claim':r['claim'],'supporting_experiment':r['scope'],'dataset':'population and eligibility recorded in the cited historical artifact','representation_setting':'historical setting identified by the linked result file; never pooled with new fits','evaluation_setting':r['scope'],'result_artifact':'; '.join(resolved),'table_or_figure':where,'statistical_support':'preserved reported estimates/intervals; direct receipts verified where available','qualification':'archived or exploratory scope retained; source-specific labels and fitting protocols','verification_status':'supporting artifacts located and hashed; original audit provenance retained'})
write_table(HERE/'artifacts/manuscript/claim_evidence_matrix.csv',claims)
# Recursive manuscript input/figure/bibliography traceability, independent of generated historical commands.
trace=[];seen=set()
def visit(p):
 if p in seen:return
 seen.add(p);s=p.read_text();trace.append({'path':str(p.relative_to(HERE)),'kind':'latex','sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'exists':True})
 import re
 for name in re.findall(r'\\input\{([^}]+)\}',s):
  q=HERE/'manuscript'/name
  if not q.suffix:q=q.with_suffix('.tex')
  assert q.exists(),q
  visit(q)
 for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',s):
  q=HERE/'manuscript'/name
  assert q.exists(),q
  trace.append({'path':str(q.relative_to(HERE)),'kind':'figure','sha256':hashlib.sha256(q.read_bytes()).hexdigest(),'exists':True})
visit(HERE/'manuscript/main.tex')
for r in claims:
 for name in r['result_artifact'].split(';'):
  name=name.strip();q=HERE/name
  if not q.exists():q=ROOT/name
  trace.append({'path':name,'kind':'claim artifact','sha256':hashlib.sha256(q.read_bytes()).hexdigest() if q.is_file() else '', 'exists':q.exists()})
write_table(HERE/'artifacts/manuscript/result_traceability.csv',trace)
print('claims',len(claims),'traceability entries',len(trace),'unresolved paths',[r['path'] for r in trace if not r['exists']])
