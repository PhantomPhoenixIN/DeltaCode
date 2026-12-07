"""Finalize the evidence memo and an anonymous editable submission package."""
import csv,json,re,shutil,subprocess,zipfile
from pathlib import Path
from datetime import datetime,timezone
from statistics import mean
from common import HERE,OUT,ROOT,PLAN,write_table
from deltacode.pbs import atomic_json,file_digest

DEST=OUT/'next_revision'
def records(name):return list(csv.DictReader((DEST/name).open()))
def duration(value):
    return sum(float(v)*m for v,m in zip(value.split(':'),[3600,60,1])) if value else 0

def run():
    expected=[DEST/str(seed)/f'{setting}-{arm}.json' for seed in PLAN['seeds'] for setting,arm in
              [('known','tokens'),('known','tokens_original'),('known','tokens_original_roles'),('code','tokens_original_roles')]]
    expected += [DEST/'42'/f'code-{arm}.json' for arm in ['encoder_tokens','encoder_tokens_l5']]
    if not all(p.exists() for p in expected):raise ValueError('Some planned new selected predictions remain missing')
    for p in expected:
        row=json.loads(p.read_text())
        if row['prediction_sha256']!=file_digest(p.with_suffix('.parquet')):raise ValueError('Prediction hash mismatch')
    effects=records('paired_contrasts.csv')
    def summary(setting,arm,base):
        rows=[r for r in effects if r['setting']==setting and r['arm']==arm and r['baseline']==base]
        return {'splits':len(rows),'f1':mean(float(r['delta_macro_f1']) for r in rows),
                'loss':mean(float(r['log_loss_gain_nats']) for r in rows),
                'intervals_include_zero':sum(float(r['macro_f1_lower'])<=0<=float(r['macro_f1_upper']) for r in rows)}
    known=summary('known','tokens_original_roles','tokens_original')
    code=summary('code','tokens_original_roles','lexical_original')
    encoder=summary('code','encoder_tokens_l5','encoder_tokens')
    publication=json.loads((HERE/'manifests/publication.json').read_text())['builds'][0]
    converged=sum(bool(json.loads(p.read_text())['selected']['converged']) for p in expected)
    jobs=list(csv.DictReader((HERE/'reports/pbs_execution_status.csv').open()))
    current=[r for r in jobs if int(r['job'].split('.')[0])>=92442]
    write_table(DEST/'execution_status.csv',current)
    wall=sum(duration(r['walltime']) for r in current);cpu=sum(duration(r['cpu_time']) for r in current)
    aggregate={'new_selected_fits':22,'external_selected_fits':140,'converged_selected_fits':converged,'scheduled_attempts':len(current),
               'aggregate_job_wall_hours':wall/3600,'aggregate_cpu_hours':cpu/3600,'new_gpu_allocations':0,
               'known_role_above_tokens':known,'code_role_above_tokens':code,'encoder_l5_above_tokens':encoder,
               'publication':publication}
    atomic_json(DEST/'completion.json',aggregate)
    memo=f'''# DeltaCode revision memo

The revision answers three distinct questions: exact ambiguity on a fixed cohort, utility under a specified learner and information setting, and cross-language correspondence or behavioral discrimination on held-out transformation families. The single anonymous PDF has {publication['main_pages']} main pages and {publication['appendix_pages']} appendix pages ({publication['pages']} total). Appendices are integrated; there is no separate supplementary deliverable.

## Evidence and source of truth

The starting PDF, its matching main source, appendix and bibliography are preserved under `manuscript/archive/before_next_revision_20261206/`; the complete prior editable tree is recoverable at nested Git commit `10195e3`. Its title, known-prior table, 312-template retrieval results and behavioral estimates match the supplied manuscript. The dated `next_revision/protocol.json` records the input PDF digest before new fitting. Data, splits, original implementation, archived predictions and encoder caches remain preserved. No result was reproduced merely from a PDF.

The compact headline ledger is `results/next_revision/headline_ledger.csv`; the per-split ledger is `claim_ledger.csv`. Each records task, population, sample size, unit, comparator, fitting protocol, metric, uncertainty and evidence source. Static collision statistics were recomputed from checksum-verified feature shards. Classification metrics were recomputed from saved per-example probabilities and confusion counts. All 11,232 headline query-method rank intervals were independently reconstructed from cached features and candidate text and matched saved ranks. All 1,248 stored witness/count records were checked on the 367 reference inputs; this is a cache/reference-function verification, not a fresh four-language runtime replication.

## Resolved attribution and new controlled fits

The context-to-entire-enriched-vector gain is +0.0237131701 three-class macro-F1. The incremental original-to-original-plus-roles gain with context fixed is +0.0110511457. Both are now explicit in abstract, results and conclusion. Four of five role-versus-original conditional macro-F1 intervals exclude zero; split 3407 includes zero. Two paired log-loss intervals favor roles and three include zero; the mean change is small. Increased Compile Error recall is accompanied by lower precision and losses in correct Accepted/Wrong Answer decisions. Per-class metrics and confusion counts are retained for every split.

Twenty-two new selected fits completed: three matched known-prior token arms on each of five splits, one code-only token+original+roles arm per split, and two representative GraphCodeBERT token fusion arms on split 42. Existing compatible baselines were reused. {converged}/22 selected fits recorded convergence. With tokens and original held fixed, roles change known-prior macro-F1 by {known['f1']:+.6f} (mean log-loss reduction {known['loss']:+.6f} nats per pair); {known['intervals_include_zero']}/5 conditional macro-F1 intervals include zero. For code-only transitions the corresponding change is {code['f1']:+.6f}, log-loss reduction {code['loss']:+.6f}; {code['intervals_include_zero']}/5 intervals include zero. GraphCodeBERT+tokens+L5 versus GraphCodeBERT+tokens changes seed 42 macro-F1 by {encoder['f1']:+.6f}, log-loss increase {-encoder['loss']:.6f}. L5 includes lexical and structural evidence; none of its gain is assigned wholly to roles.

All these fits retain eligible rows and group assignments, fit TF-IDF and dense scales on training rows only, select C on validation macro-F1 and report cold-start iteration schedules and selected convergence. The historical test assignments overlap and informed development: means remain descriptive and 10,000-resample intervals condition on fitted models within each connected-group test split. The new dated protocol is prospective for execution and explicitly exploratory; it is not a retrospective preregistration.

## Principal favorable and unfavorable findings

The exact ceiling rises from 0.8229522518 to 0.8859957754 after roles (see recomputed ledger for full precision). Independent random coordinates can make vectors unique and the empirical ceiling perfect without corresponding held-out utility. The invertible signed recoding supplies the complementary example: unchanged retained count information can be easier for a linear learner to use.

Full-index retrieval MRR is 0.984816 for edited tokens, 0.202669 for the original vector and 0.615497 for original+roles. Roles improve the original mean in 25 families and tie in one; they lose to tokens in all 26 family means. The main text shows all three baselines, recall, tie rates, paired family uncertainty and deterministically selected success/failure cases. These authored renderings share vocabulary and helper code and do not establish broad semantic retrieval.

Pooled family-disjoint behavioral ROC-AUC remains 0.235462 versus 0.309620; the paired difference interval spans zero. Only `subtract_order` and `reflect` contain both labels, each with one square-context agreement among 12 contexts. Original within-family AUC is 0.5 in both; roles score 1 and 0 respectively, also averaging 0.5. Within-fold and by-context results are retained; score orientation is never flipped. The other 24 families are explicitly excluded from within-family AUC, not from pooled reporting.

The frozen sparse class-weighted probabilities are normalized and finite, with consistent class order and stored decisions. Their extreme losses persist: many true-class probabilities are below machine epsilon. Clipped reported losses can understate the full extremity. This is an optimization/calibration sensitivity, not a row-normalization success story. Historical counterparts remain preserved.

## Outstanding human and data dependencies

No genuine independent feature-event annotations were found for the 500-case sample. Two blank reviewer packets, provenance forms, the revised guide, explicit pilot keys, adjudication form and a fixture-checked one-to-one span scorer are complete. Private event exports cover all 500 cases and exactly reproduce the original 20 relational feature counts. Reviewers must independently inspect each entire edit, enumerate missed as well as emitted events, record ambiguities and unsupported categories, then preserve pre-adjudication labels before an independent adjudication. The diversity-enriched sample does not support unweighted corpus prevalence or corpus-wide accuracy. Natural-edit event precision/recall and agreement remain unmeasured: this is a substantive limitation, not a completed validation study.

The restricted argument-provenance rule has zero eligible CodeNet pairs; dependency utility is not established. The 4,487-pair follow-up has 46 publisher components, allowed author overlap and 549 capped near-clone buckets. We verified its frozen prediction digest and the code order of serialization before label access; no independently timestamped external record establishes that chronology. It remains a same-source follow-up. A separate locked ChangeGuard study adds 224 author-annotated natural Python edits in 10 repository holdouts. Its original two-point regularization grid and an explicitly exploratory seven-point sensitivity each have 70 converged selected outer fits. Direct role gains persist above tokens+original, but the full hybrid is not reliably better than the stronger expanded-grid token baseline and has worse log loss. These are author-provided judgments with unavailable inter-rater provenance, not execution witnesses or extractor-event reference labels. No bug-fix or refactoring label is silently converted to semantic change. SWE-bench remains a separate recorded-resolution target: reverified mean repository AP is 0.400 for length, 0.248 original and 0.205 original+roles.

The inherited receipt-cache test failure remains documented. Publication verification uses direct content digests, rather than the problematic timestamp-cache invalidation path. A fresh public-download reconstruction of the exact CodeNet cohort, broader natural behavioral validation and independently annotated alignment remain outstanding.

## Execution and deliverables

New CPU scheduler attempts recorded {wall/3600:.3f} aggregate job wall hours and {cpu/3600:.3f} CPU hours; these sums are not elapsed calendar time. No new GPU allocation was used. Workers requested two CPUs and18 GiB for matched fitting; trial/model receipts and `execution_status.csv` retain actual times, peak memory and scheduler outcomes. Mixed workers were deliberately stopped after all known-prior selected and fixed-budget outputs were saved, because dedicated workers owned code-only and encoder arms; scheduling adjustments are preserved rather than classified as missing scientific results. Hardware/software inspection and dependencies are in `next_revision/resource_snapshot.json` and `environment.txt`.

The publication PDF is `paper/DeltaCode_Final_Revised.pdf` in the parent repository. Editable sources are under `manuscript/`. Runnable commands for every new analysis are in `next_revision/README.md`. The compact submission ZIP contains the PDF, editable LaTeX, bibliography, figure/table inputs, this memo and the headline ledger. Complete per-example outputs and blinded annotation material remain in the research directory rather than the anonymous submission ZIP.
'''
    # Never embed an assumed high-resolution ceiling in the memo.
    retained=json.loads((DEST/'retention_provenance_check.json').read_text())['representations']
    memo=memo.replace('0.8859957754',f"{retained[1]['accuracy_ceiling']:.10f}")
    agent=json.loads((DEST/'agent_audit/summary.json').read_text())
    dice=agent['agent_event_agreement']['f1']
    audit_note=f'''

## Exploratory agent-assisted audit

Two fresh same-model-family agent instances annotated 40 natural edits (ten per language; 38 connected groups) without extractor outputs. Original passes and digests were preserved before a third agent adjudicated differences, still blind to extraction. Pre-adjudication event Dice is {dice['estimate']:.6f}, conditional 95% group interval [{dice['ci95'][0]:.6f}, {dice['ci95'][1]:.6f}]. Extractor agreement with these AI references is low, particularly for structural events. This is a disagreement diagnostic, not independently established extraction accuracy. The independent Python AST check found no corroborated discrepancy among its single eligible operator prediction; its negative finding and Python2 parse limitation are retained. A separate byte-anchor diagnostic finds57 additions and57 removals inside one unchanged Java class suffix; this is syntactic correspondence evidence, not behavioral equivalence. reports/AGENT_ASSISTED_AUDIT.md, annotation/agent_audit/ and results/next_revision/agent_audit/ preserve protocol, prompts, raw annotations, adjudication, scores and support. Shared model errors, procedural blinding and enriched sampling preclude human-validation or corpus-accuracy claims. The 500-case human study remains outstanding.
'''
    memo+=audit_note
    (HERE/'reports/DETAILED_REVISION_AUDIT.md').write_text(memo)
    concise=f'''# DeltaCode revision memo

The revision separates fixed-cohort ambiguity, learner-conditional prediction, and held-out transformation correspondence or behavioral discrimination. The single anonymous manuscript has {publication['main_pages']} main pages plus {publication['appendix_pages']} integrated appendix pages ({publication['pages']} total). The prior PDF and editable inputs are preserved in `manuscript/archive/before_next_revision_20261206/`; prior Git revision `10195e3` preserves the complete source tree.

## Main corrections and findings

- Context to the entire original-plus-roles vector: +0.023713 three-class macro-F1. Original to original-plus-roles with context fixed: +0.011051. These are now explicit separate contrasts. Four of five role-contrast intervals exclude zero; one includes zero. The changes favor Compile Error recall while sacrificing precision and some correct decisions elsewhere. Two log-loss intervals favor roles and three include zero; the changes are small.
- With edited tokens and original fixed, roles change known-prior macro-F1 by {known['f1']:+.6f} and code-only macro-F1 by {code['f1']:+.6f}. Respectively {known['intervals_include_zero']}/5 and {code['intervals_include_zero']}/5 conditional intervals include zero. Three-class and nine-class targets remain separate. Mean log-loss reductions are {known['loss']:+.6f} and {code['loss']:+.6f} nats per pair.
- In the prespecified seed 42 GraphCodeBERT control, L5 above embedding+tokens changes macro-F1 by {encoder['f1']:+.6f} and increases log loss by {-encoder['loss']:.6f} nats. L5 includes lexical and structural evidence, so its change is not assigned wholly to roles.
- Full-index retrieval MRR is 0.984816 for edited tokens, 0.202669 original and 0.615497 original+roles. Roles improve on original in 25 of 26 family means, but lose to tokens in all 26. The main table includes recall, tie frequency and paired family uncertainty; examples follow fixed favorable/adverse selection rules.
- Family-disjoint behavioral AUC remains 0.235462 versus 0.309620, with a paired difference interval spanning zero. Only two families contain both labels. Their mean within-family AUC is 0.5 for both representations. Cross-fold score scales and family-label dependence constrain interpretation; scores were never reversed.

## Completed execution and verification

Twenty-two new selected fits completed ({converged}/22 converged), using unchanged eligible rows, training-only TF-IDF/scaling, common validation-selected regularization and explicit convergence budgets. All historical means remain descriptive: overlapping test assignments are not independent replications. Ten-thousand-resample intervals condition on fitted models within connected test groups. The dated protocol precedes new fitting and labels this work exploratory, not preregistered.

Exact collision ceilings and zero restricted-provenance coverage were recomputed from verified feature shards. All 11,232 headline query-method ranks were reconstructed and matched saved results. A separate two-context call-permutation diagnostic also retains identical vectors under an unchanged addition versus subtraction callee, despite different bounded-domain outcomes in all four languages. This diagnostic is not pooled into the 312 templates. The first Java attempt required a JDK 11 correction; its failed compile is retained in the execution ledger.

Stored witnesses and differing-input counts for 1,248 renderings were rechecked against the 367-input reference functions; four-language execution was reused, not newly replicated. Sparse probabilities are normalized, but extreme clipped losses persist. The reverified SWE-bench mean repository AP remains 0.400 for length, 0.248 original and 0.205 with roles.

New scheduled work consumed {wall/3600:.3f} aggregate job wall hours and {cpu/3600:.3f} CPU hours, with no GPU allocation. These sums are not calendar elapsed time. Scheduling changes stopped mixed workers after known-prior outputs were saved to avoid duplicate work owned by dedicated workers. Raw and summarized scheduler records are retained.

## Substantive outstanding dependencies

Independent human role-event validation for the 500-case sample is absent. Complete blinded 500-case packets, provenance forms, pilot keys, adjudication records, private extractor-event exports and a fixture-checked span scorer are ready. Actual independent language-qualified annotation and adjudication are still required; event precision/recall and human agreement remain unmeasured. Diversity enrichment prevents unweighted corpus extrapolation.

The 4,487-pair follow-up allows author overlap and capped near-clone screening. Its frozen digest and serialization-before-label program order were verified, without an independent external timestamp. It is same-source evidence. A locked natural-change annotation study on 224 released ChangeGuard pairs across 10 repository holdouts is complete, along with an exploratory wider-grid sensitivity. All 140 selected outer fits converge. In the wider grid the full-hybrid versus token macro-F1 interval includes zero and the hybrid log loss is worse. These released judgments have no per-rater agreement record and supply no feature-event ground truth. Other external inventories remain incomplete. Exact public-download cohort reconstruction and the inherited receipt-cache test failure remain unresolved; publication verification uses direct content hashes.

## Deliverables

`paper/DeltaCode_Final_Revised.pdf` and `paper/DeltaCode_Submission_Package.zip` are in the parent repository. Editable sources are in `manuscript/`; `results/next_revision/headline_ledger.csv` records task, population, sample size, unit, comparator, protocol, metric, uncertainty and evidence source. The detailed prediction ledger and paired effects are alongside it. `next_revision/README.md` gives runnable commands. `reports/DETAILED_REVISION_AUDIT.md` records additional provenance and limitations.
'''
    concise=concise.replace('## Substantive outstanding dependencies',audit_note+'\n## Substantive outstanding dependencies')
    (HERE/'reports/REVISION_MEMO.md').write_text(concise)
    package=ROOT/'paper/DeltaCode_Submission_Package.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT/'paper/DeltaCode_Final_Revised.pdf','DeltaCode_Final_Revised.pdf')
        for path in sorted((HERE/'manuscript').rglob('*')):
            if not path.is_file() or 'archive' in path.parts:continue
            if path.suffix in ['.tex','.bib'] or path.parent.name=='figures' and path.suffix in ['.pdf','.png','.svg']:
                archive.write(path,'source/'+str(path.relative_to(HERE/'manuscript')))
        for name in ['IEEEtran.cls','IEEEtran.bst']:
            archive.write(ROOT/'cache/latex'/name,'source/'+name)
        archive.writestr('source/README.txt','Compile with pdflatex main.tex; bibtex main; pdflatex main.tex; pdflatex main.tex. The appendix is included by main.tex. Scientific tables are fixed generated outputs; analysis commands and provenance accompany the research artifact.\n')
        archive.write(HERE/'reports/REVISION_MEMO.md','REVISION_MEMO.md')
        archive.write(DEST/'headline_ledger.csv','headline_ledger.csv')
        archive.write(HERE/'reports/AGENT_ASSISTED_AUDIT.md','AGENT_ASSISTED_AUDIT.md')
        archive.write(HERE/'annotation/agent_audit/protocol.json','audit/protocol.json')
        archive.write(DEST/'agent_audit/category_summary.csv','audit/category_summary.csv')
    atomic_json(HERE/'manifests/submission_package.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
        'zip_sha256':file_digest(package),'pdf_sha256':file_digest(ROOT/'paper/DeltaCode_Final_Revised.pdf'),
        'next_protocol_sha256':file_digest(HERE/'next_revision/protocol.json'),'new_selected_predictions':22,
        'source_files':{str(p.relative_to(HERE)):file_digest(p) for p in sorted((HERE/'next_revision').glob('*.py'))}})
    print(f'Packaged one PDF, editable sources, revision memo and claim ledger: {package.name}')

if __name__=='__main__':run()
