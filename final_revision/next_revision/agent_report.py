"""Generate explicitly labelled AI audit tables and report from frozen responses."""
import csv,hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results/next_revision/agent_audit'
def fmt(x):return '--' if x is None else f'{x:.3f}'
def run():
    summary=json.loads((OUT/'summary.json').read_text())
    agreement=json.loads((OUT/'pre_adjudication_agreement.json').read_text())
    scores=json.loads((OUT/'extractor_against_agent_references.json').read_text())['references']
    ref=scores.get('adjudicated')
    if ref is None:raise ValueError('Adjudication is required before manuscript reporting')
    table=[r'\begin{table*}[!t]',r'\centering\footnotesize',r'\caption{Exploratory AI-assisted natural-edit audit: 40 selected edits, ten per language. Presence agreement and $\kappa$ precede adjudication and exclude category-level abstentions from either agent. Event Dice uses category-matched one-to-one spans with endpoint IoU $\geq0.5$. $n$ is paired eligible cases; $s$ is adjudicated AI-reference event support. P/R/F1 compare the extractor with that surrogate reference, excluding its abstentions; they are not independently established extraction accuracy. Undefined quantities are dashes. Full contingencies, separate-pass scores, support and conditional connected-group intervals accompany the artifact.}',r'\label{tab:agent-audit}',r'\begin{tabular}{lrrrrrrrr}',r'\toprule',r'Category & $n$ & Presence agr. & $\kappa$ & Event Dice & $s$ & Apparent P & Apparent R & Apparent F1 \\',r'\midrule']
    for cat,pa in agreement['presence'].items():
        ev=agreement['event_A_against_B'][cat]['f1']['estimate'];c=ref['per_category'][cat]
        table.append(cat.replace('_',r'\_')+' & '+str(pa['paired_cases'])+' & '+fmt(pa['agreement'])+' & '+fmt(pa['kappa'])+' & '+fmt(ev)+' & '+str(c['support'])+' & '+fmt(c['precision']['estimate'])+' & '+fmt(c['recall']['estimate'])+' & '+fmt(c['f1']['estimate'])+r' \\')
    table += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    (BASE/'manuscript/tables/agent_audit.tex').write_text('\n'.join(table)+'\n')
    dice=summary['agent_event_agreement']['f1'];ap=ref['pooled']
    note=(f"Two fresh agent instances from the same model family independently annotated a fixed 40-edit subsample (ten per language) before inspecting extractor outputs. Their pooled event Dice was {fmt(dice['estimate'])} under the fixed span rule. A third agent adjudicated their differences while remaining blind to extractor predictions. Against the adjudicated AI reference, the extractor's apparent event F1 was {fmt(ap['f1']['estimate'])}; this is a disagreement diagnostic rather than an established accuracy estimate. These are AI surrogate references, not human ground truth. Section~\\ref{{app:agent-audit}} reports support, abstentions and separate-pass comparisons; shared model errors and the enriched sampling design prevent a corpus-wide accuracy interpretation.\n")
    (BASE/'manuscript/tables/agent_note.tex').write_text(note)
    lines=['# Agent-assisted natural-edit audit','',
           'This is an exploratory consistency and surrogate-reference audit. It is not human annotation, event ground truth or independent model-family replication.','',
           f"The frozen sample has {summary['cases']} edits and {summary['connected_groups']} connected cohort groups, with ten edits per language. It was drawn before annotation from the existing diversity-enriched 500-case packet; its sample mix is not corpus representative.",'',
           'Two agents used fresh contexts with the same inherited model configuration. The exact backend checkpoint is not exposed. Blinding was procedural on a shared filesystem. Neither extractor output nor verdict/selection metadata was supplied. No human or agent pilot calibration occurred. Both raw passes were preserved and hashed before third-agent adjudication; all original abstentions and explanations remain available.','',
           f"Pre-adjudication pooled event Dice: {fmt(dice['estimate'])}, conditional 95% connected-group interval [{fmt(dice['ci95'][0])}, {fmt(dice['ci95'][1])}]. Event agreement is based on the symmetric supported-category mask. Presence agreement/kappa and all four contingency cells are in pre_adjudication_agreement.json. Exact-span agreement is a separately labelled sensitivity.",'',
           'Extractor comparisons against each agent and the adjudicated agent reference use that reference’s category eligibility. They do not estimate established extraction accuracy. Event-micro pooling gives more weight to cases with more events.']
    for name,s in scores.items():
        p=s['pooled'];lines+=['',f"Against {name}: TP={p['tp']}, FP={p['fp']}, FN={p['fn']}; apparent P={fmt(p['precision']['estimate'])}, R={fmt(p['recall']['estimate'])}, F1={fmt(p['f1']['estimate'])}. 95% conditional F1 interval [{fmt(p['f1']['ci95'][0])}, {fmt(p['f1']['ci95'][1])}]."]
    corroboration=OUT/'alignment_corroboration.json'
    if corroboration.exists():
        lines += ['', 'The independent Python AST operator check is retained in alignment_corroboration.json, including its zero-discrepancy finding and Python2 parsing limitation. It does not validate other categories.']
    java=OUT/'java_anchor_corroboration.json'
    if java.exists():
        j=json.loads(java.read_text())['summary']
        lines += ['', f"A post-annotation text-anchor check included all{j['java_pair_count']} sampled Java pairs. Three met the unchanged-public-class-suffix rule; N422 retained a byte-identical class suffix despite import/comment deletion. It emitted 57 additions and 57 removals inside that suffix, all mapped to exact surviving counterpart text. These are 114 exported event records, not 114 independent edits. Import changes can affect compilation; no behavior-preservation claim follows. The rule was introduced after inspecting disagreements, so this is exploratory corroboration, not a predefined error-rate estimate."]
    strata=json.loads((OUT/'language_and_case_sensitivity.json').read_text())
    sensitivity=strata['adjudicated']
    lines += ['', f"The mean defined per-case F1 sensitivity is {sensitivity['mean_defined_case_f1']:.6f} over {sensitivity['defined_cases']} cases; cases with neither reference nor prediction events remain undefined. Language-stratified micro scores and each case's event contribution are preserved in language_and_case_sensitivity.json. Event-micro and case-balanced summaries answer different weighting questions and neither is corpus accuracy."]
    lines+=['', 'Each interval conditions on the fixed agent responses, rubric and selected cases; it does not repeat agent generation or reproduce the language-balanced/enriched sampling design. Finite bootstrap replicate counts and event-bearing group counts are retained; sparse-feature intervals can be undefined or degenerate. No inferential claim about corpus accuracy follows.', '',
            'All schema, event taxonomy, case coverage, source bounds, UTF-8 boundaries and duplicate-event checks are independently implemented. Python stdlib AST evidence corroborates syntax/spans only. Neither parsing nor AI adjudication proves exhaustive event correctness. No executable outcome is inferred from these role labels. The pre-existing executed challenge cases and public ChangeGuard author-label study remain separate.', '',
            'The 500-case language-qualified independent human study remains outstanding. Priority human work is to adjudicate broad rewrites, statement relocation/insertion and coordinated renames, and establish reference completeness for missed-event recall.', '',
            'Reproduce with next_revision/agent_prepare.py, agent_check.py, agent_analyze.py and agent_report.py. Saved raw AI responses are fixed analysis inputs; repeat generations may differ. See annotation/agent_audit/README.md and protocol.json for the design, access rules and omissions.']
    (BASE/'reports/AGENT_ASSISTED_AUDIT.md').write_text('\n'.join(lines)+'\n')
    print('Generated AI audit appendix table and report; no human validation claim.')
if __name__=='__main__':run()
