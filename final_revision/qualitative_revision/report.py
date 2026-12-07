"""Generate transparent case interpretations, tables, and vector figures from verified cases."""
from collections import Counter
import csv
import difflib
import json
from pathlib import Path
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from study import DEST, HERE, OUT, dump, lines
from common import write_table
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FIG=HERE/'manuscript/figures'
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
BLUE='#0072B2';ORANGE='#D55E00';GREEN='#009E73';GREY='#707070'


def run():
    cases=[json.loads(l) for l in (DEST/'sampled_cases.jsonl').read_text().splitlines()]
    src=json.loads((DEST/'source_records.local.json').read_text())
    selected=['Q-A02','Q-A08','Q-B01','Q-B03','Q-C01','Q-C17','Q-D20','Q-D26','Q-E01','Q-E08']
    # Interpretive classifications are explicitly assigned by this assistant after source inspection.
    literal=[1,2,4,5,6,8,12,13,14,16,22,23,25,27]
    names=[3,7,9,10,11,17,19,28]
    contextual=[15,18,20,21,24,26,29,30]
    notes={
      'Q-A02':'Index-source replacement and an output-index replacement have equal original vectors but different index/argument/source-role counts. Several reported loop/threshold flags occur outside the edited line; do not treat these as validated semantic edit labels.',
      'Q-A08':'Reassociation of multiplication and division occurs in assignment versus call-argument context. The implemented source-role versus argument-role count distinguishes the edits; integer arithmetic, overflow and judge behavior are not independently resolved.',
      'Q-B01':'The buffer extents 1024->1002 and 1000->1024 are different numeric substitutions with equal L5 vectors. Neither edit emits a relational flag. Literal spellings exist in the parser events, but count aggregation discards the values.',
      'Q-B03':'scan->scanf and scanf_s->scan share one call-target-change count and identical strongest vectors. Callee spellings are not retained as model coordinates. The recorded compilation transitions are not a controlled API execution experiment.',
      'Q-C01':'A[a][b]->A[a][aa] produces an index observation, but the enriched classifier still predicts Wrong Answer->Wrong Answer for a Compile Error->Wrong Answer case; true-label probability falls. The changed subscript does not explain all remaining errors.',
      'Q-C17':'print(ans)->print(int(ans)) is distinguished from merely adding print(ans). The lexical and hybrid models predict the recorded Wrong Answer->Accepted transition; both static models predict Wrong Answer->Wrong Answer. Conversion spelling is available to tokens; its causal role in the decision was not tested.',
      'Q-D20':'Adding only <algorithm> accompanies Compile Error->Accepted. Tokens and hybrid predict that transition, while enriched static predicts Wrong Answer->Wrong Answer. The latter emits 107 structural additions and 107 removals although a byte-anchor confirms the executable suffix is unchanged: an extraction-correspondence limitation.',
      'Q-D26':'Changing a modulus from 998244353 to 1e9+7 leaves a Wrong Answer->Wrong Answer transition. Static predicts that label while tokens and hybrid predict Wrong Answer->Accepted. This contradicts a uniform lexical advantage and illustrates that the hybrid need not inherit the correct constituent decision.',
      'Q-E01':'Boolean-order/direct Python->Java has original expected rank156.5, enriched1, tokens5. Ordered relational observations recover a useful correspondence despite language-specific Boolean syntax. No tested output differs.',
      'Q-E08':'Parentheses/first_index C++->C has original and enriched expected rank156.5, tokens1. Wrapping the same expression leaves zero or tied static evidence; tokens preserve the changed parentheses. The exact template is relevant even when all tested outputs agree.'}
    annotated=[];review=[];freq=Counter()
    for case in cases:
        key=case['case_id'];study=case['study'];categories=[]
        if study=='B':
            num=int(key[-2:]);categories=['observed_outcome_unexplained']
            if num in literal:categories+=['literal_value_abstraction']
            if num in names:categories+=['identifier_spelling_abstraction']
            if num in contextual:categories+=['context_not_encoded']
        elif study=='C':categories=['role_observation_difference','prediction_nonimprovement']
        elif study=='A':categories=['role_observation_difference']
        elif study=='D':
            pat=case['prediction']['lexical_static_pattern'];categories=['lexical_static_disagreement'] if pat in ['correct_wrong','wrong_correct'] else ['shared_decision']
        else:categories=['template_correspondence']
        summaries=[]
        for e in case.get('evidence',[]):
            row=src[str(e['row'])]
            edits=[l for l in difflib.unified_diff(row['program_before'].splitlines(),row['program_after'].splitlines(),n=1) if not l.startswith(('---','+++'))]
            summaries.append({'row':e['row'],'sample_id':e['sample_id'],'label':e['label'],'full_changed_line_context':'\n'.join(edits),'role_flags':e['role_flags']})
        if study=='E':
            interpretation=notes.get(key,'Exact authored-template counterpart; inspect the saved per-method tie intervals and similarities. Changes in rank do not establish functional equivalence or predict unseen-family behavior.')
        else:
            interpretation=notes.get(key, 'The source changes and implemented flags are recorded below. '+('Distinct judge transitions persist under all checked vectors; no independent behavioral witness establishes their explanation.' if study=='B' else 'The recorded decision pattern is descriptive; no causal explanation of model behavior is established.'))
        annotated.append({'case_id':key,'study':study,'categories':';'.join(categories),'interpretation':interpretation,'origin':'single-assistant source inspection plus deterministic evidence; no human annotation','representative':key in selected})
        review.append({'case_id':key,'source_diffs':summaries,'categories':categories,'interpretation':interpretation,'prediction':case.get('prediction'),'ranks':case.get('ranks')})
        freq.update((study,c) for c in categories)
    write_table(DEST/'interpretive_annotations.csv',annotated);lines(DEST/'case_review.jsonl',review)
    write_table(DEST/'taxonomy_distribution.csv',[{'study':s,'category':c,'sample_count':n,'scope':'purposive stratified sample; assistant interpretation, not population prevalence'} for (s,c),n in sorted(freq.items())])
    dump(DEST/'representative_selection.json',{'rule':'ten prespecified after codebook freeze: two per investigation, distinct success/failure mechanisms and compact changed-line excerpts; complete contrasting peer source retained locally','cases':selected,'shortening':'all snippets are excerpts; equalities concern complete original source, not snippets'})
    # All original/natural case sources remain local; public supplement has hashes and original URLs.
    lines(DEST/'case_metadata.jsonl',[{**c,'query':{k:v for k,v in c.get('query',{}).items() if k not in ['before','after']} ,'counterpart':{k:v for k,v in c.get('counterpart',{}).items() if k not in ['before','after']}} for c in cases])
    # Verify the D20 extraction correspondence issue using byte-exact unchanged suffixes.
    d=next(c for c in cases if c['case_id']=='Q-D20');r=src[str(d['evidence'][0]['row'])];a=r['program_before'].encode();b=r['program_after'].encode()
    suffix=0
    while suffix<min(len(a),len(b)) and a[-suffix-1]==b[-suffix-1]:suffix+=1
    assert suffix>len(a)*.9
    dump(DEST/'D20_anchor_check.json',{'case_id':'Q-D20','old_bytes':len(a),'new_bytes':len(b),'identical_suffix_bytes':suffix,'added_header':'#include <algorithm>','role_additions':107,'role_removals':107,'scope':'unchanged-source correspondence, not behavioral equivalence'})
    # Add machine-readable sources of execution evidence, preserving the original rerun separately.
    witnesses=json.loads((DEST/'execution_witnesses.json').read_text())
    lines(DEST/'execution_witnesses.jsonl',[{'diagnostic':'unchanged_callee','domain':json.loads((OUT/'behavior_fixtures.json').read_text())['input_domain'],**r} for r in witnesses['rows']])
    # Table: overlapping implemented observation categories in Study A.
    counts=Counter(k for c in cases if c['study']=='A' for k in c['role_differences'])
    groups={'Identity/structural role':['identifier_role_change','structural_role_added','structural_role_removed'], 'Control/conditional':['loop_condition_change','conditional_change'], 'Literal/threshold':['literal_substitution','numeric_threshold_change'], 'Arguments/callee':['argument_change','call_target_change'], 'Assignment roles':['assignment_target_change','assignment_source_change'], 'Index':['index_change'], 'Return/cast/operator':['return_substitution','cast_change','operator_substitution']}
    table=[]
    for name,features in groups.items():
        n=sum(any(f in c['role_differences'] for f in features) for c in cases if c['study']=='A')
        table.append((name,n))
    (HERE/'manuscript/qualitative_categories.tex').write_text(chr(10).join(f'{name} & {n}/30'+chr(92)*2 for name,n in table))
    # Complementarity panel and sample taxonomy panel: distinct denominators are explicit.
    comp=[r for r in csv.DictReader((DEST/'predictive_complementarity.csv').open()) if r['seed']=='42']
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.6),layout='constrained')
    names=['both_correct','lexical_only','static_only','both_wrong']; labels=['Both correct','Tokens only','Static only','Both wrong']
    vals=[int(next(r for r in comp if r['category']==k)['count']) for k in names]
    axes[0].barh(labels,vals,color=[GREEN,BLUE,ORANGE,GREY],hatch=['','//','xx','..']);axes[0].invert_yaxis();axes[0].set_xlabel('Held-out edits (n = 29,152)');axes[0].set_title('A  Paired correctness, seed 42',loc='left')
    for i,v in enumerate(vals):axes[0].text(v+160,i,f'{v:,}',va='center',fontsize=8)
    axes[0].set_xlim(0,15500)
    labs=['Numeric values','Names / API / headers','Other context / layout']; vv=[freq['B','literal_value_abstraction'],freq['B','identifier_spelling_abstraction'],freq['B','context_not_encoded']]
    axes[1].barh(labs,vv,color=[BLUE,ORANGE,GREY],hatch=['//','xx','..']);axes[1].invert_yaxis();axes[1].set(xlim=(0,17),xlabel='Sampled persistent cases (n = 30)');axes[1].set_title('B  Source-inspected abstraction categories',loc='left')
    for i,v in enumerate(vv):axes[1].text(v+.3,i,str(v),va='center')
    fig.savefig(FIG/'qualitative_complementarity.pdf');plt.close(fig)
    assert sum(vv)==30
    dump(DEST/'figure_data.json',{'complementarity_seed42':dict(zip(names,vals)),'persistent_sample_taxonomy':dict(zip(labs,vv)),'taxonomy_origin':'interpretive_annotations.csv, Study B'})
    # Empirical evidence hierarchy; annotations, not new measurements.
    fig,ax=plt.subplots(figsize=(7.2,1.85),layout='constrained');ax.set(xlim=(0,6),ylim=(0,1));ax.axis('off')
    labels=['L0\nTokens / lines','L1\nNode histograms','L2\nDirection','L3\nLocal context','L4\nOrdered roles','L5\nControl proxies']
    examples=['edited spelling','node counts','added vs removed','unmatched events','index / arguments','ancestry; limited\nPython coverage']
    for i,(lab,example) in enumerate(zip(labels,examples)):
        ax.text(i+.48,.65,lab,ha='center',va='center',bbox=dict(boxstyle='round,pad=.45',fc='#eef4f8',ec=BLUE),fontsize=9)
        ax.text(i+.48,.19,example,ha='center',va='center',fontsize=7.5)
        if i<5:ax.annotate('',(i+1.06,.65),(i+.9,.65),arrowprops=dict(arrowstyle='->'))
    fig.savefig(FIG/'qualitative_hierarchy.pdf');plt.close(fig)
    # Actual resolved and persistent collision panels; code is verbatim changed-line excerpts.
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.1),layout='constrained')
    panels=[('A  Resolved: Q-A02', 'Edit 1  AC -> WA\n-dp[i][j] = dp[i-1][j] + dp[i][j-1];\n+dp[i][j] = dp[i][j] + dp[i][j-1];\n\nEdit 2  AC -> AC\n-printf("%d\\n",ans[i][w-1]);\n+printf("%d\\n",ans[i][j]);', 'Original: equal\n+ roles: different\nindex_change: 2 versus 1'),('B  Persistent: Q-B01','Edit 1  AC -> AC\n-char str[1024],ho[]="Hoshino";\n+char str[1002],ho[]="Hoshino";\n\nEdit 2  WA -> AC\n-char str[1000],ho[]="Hoshino";\n+char str[1024],ho[]="Hoshino";','Original, + roles, L5: equal\nrole flags: none\nLiteral values lost in aggregation')]
    for ax,(title,code,footer) in zip(axes,panels):
        ax.axis('off');ax.set_title(title,loc='left',fontweight='bold',fontsize=10);ax.text(0,.96,code,transform=ax.transAxes,va='top',family='monospace',fontsize=8.3);ax.text(0,.28,footer,transform=ax.transAxes,va='top',fontsize=8,color=BLUE)
    fig.savefig(FIG/'qualitative_collisions.pdf');plt.close(fig)
    dump(DEST/'report_receipt.json',{'cases':len(cases),'representatives':selected,'interpretive_category_counts':{f'{k[0]}:{k[1]}':v for k,v in freq.items()},'source_inspection':'full source retained locally; changed-line review sheet for all natural cases; contextual interpretations deliberately conservative'})
    print('Case review, interpretations, three vector figures and category table generated')

if __name__=='__main__':run()

# Conceptual framework separates representation construction from label evidence.
if __name__=='__main__':
    fig,ax=plt.subplots(figsize=(7.2,2.05),layout='constrained');ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    top=[(.11,'Ordered edit\n(before, after)'),(.36,'Parser observations\n+ availability'),(.63,'Static coordinates\noriginal / L0–L5')]
    for x,t in top:ax.text(x,.78,t,ha='center',va='center',bbox=dict(boxstyle='round,pad=.5',fc='#eef4f8',ec=BLUE),fontsize=9)
    for a,b in [(.22,.25),(.49,.51)]:ax.annotate('',(b,.78),(a,.78),arrowprops=dict(arrowstyle='->'))
    for x,t in [(.17,'Distinguishability\nexact-vector partitions'),(.50,'Predictive utility\nmatched held-out fits'),(.83,'Behavior / correspondence\nwitnesses / retrieval relevance')]:
        ax.text(x,.35,t,ha='center',va='center',bbox=dict(boxstyle='round,pad=.4',fc='#f1f7f1',ec=GREEN),fontsize=8.5)
        ax.annotate('',(x,.51),(.63,.63),arrowprops=dict(arrowstyle='->',color=GREY))
    ax.text(.5,.04,'Evaluation evidence: judge outcomes | fixed splits / controls | execution domains / exact template identities',ha='center',fontsize=7.7)
    fig.savefig(FIG/'framework.pdf');plt.close(fig)
