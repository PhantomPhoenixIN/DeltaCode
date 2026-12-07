"""Generate manuscript text directly from reverified prediction summaries."""
import csv
import json
from collections import defaultdict
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import HERE,OUT,PLAN,write_table

DEST=OUT/'next_revision';MANU=HERE/'manuscript'
def read(name):return list(csv.DictReader((DEST/name).open()))
def save(name,text):(MANU/name).write_text(text.strip()+'\n')
def table(rows):return '\n'.join(' & '.join(map(str,r))+r' \\' for r in rows)
def f(x):return f'{float(x):.4f}'

def run():
    claims=read('claim_ledger.csv');effects=read('paired_contrasts.csv')
    def selected(setting,arm):return [r for r in claims if r['task']==setting and r['claim'].split('/')[1]==arm]
    def avg(setting,arm,metric):return mean(float(r[metric]) for r in selected(setting,arm))
    total=avg('known','context_relational','macro_f1')-avg('known','context_matched','macro_f1')
    roles=avg('known','context_relational','macro_f1')-avg('known','context_original','macro_f1')
    context_rows=[]
    for arm,label in [('prior_probability','Prior verdict'),('prior_language_probability','Prior verdict + language'),
                      ('context_matched','Joint context, matched learner'),('context_original','Joint context + original'),
                      ('context_relational','Joint context + original + roles'),('context_l5','Joint context + cumulative L5')]:
        values=[json.loads((OUT/'prediction'/str(seed)/f'known-{arm}.json').read_text()) for seed in PLAN['seeds']]
        context_rows.append([label,*[f(mean(r['test'][k] for r in values)) for k in ['macro_f1','accuracy','log_loss']],
                             f(mean(r['reconstructed_nine']['macro_f1'] for r in values))])
    save('tables/next_context_summary.tex',table(context_rows))
    save('next_attribution.tex',r'''
The enriched-vector versus context contrast and the incremental-role contrast answer different questions. Recomputing each prediction file gives descriptive five-split gains of '''+f'{total:+.4f} and {roles:+.4f}'+r''' macro-F1, respectively. For roles versus the original vector, four of five conditional group-bootstrap intervals exclude zero; split 3407 includes zero. Two of five log-loss intervals favor roles and three include zero; the probability changes are small. These are paired within-split intervals conditional on fitted models, not five independent replications.

The decision changes concentrate on Compile Error. Its mean recall rises from 0.0737 with context + original to 0.1031 with roles, while precision falls from 0.3726 to 0.3591. Accepted recall falls from 0.4359 to 0.4326 (precision 0.7408 to 0.7451), and Wrong Answer recall falls from 0.8942 to 0.8938 (precision 0.6153 to 0.6150). On split 42, roles yield 104 correctly classified Compile Errors versus 76, but 35 fewer correct Accepted and 10 fewer correct Wrong Answer cases. The net loss of 17 correct decisions explains how macro-F1 rises while accuracy falls. Confusion counts and per-class metrics are retained for every split in the artifact.
''')
    perclass=read('class_metrics.csv');out=[]
    for c,label in [('0','Accepted'),('1','Compile Error'),('2','Wrong Answer')]:
        row=[label]
        for arm in ['context_matched','context_original','context_relational']:
            sub=[r for r in perclass if r['setting']=='known' and r['arm']==arm and r['class']==c]
            row += [f(mean(float(r[k]) for r in sub)) for k in ['precision','recall']]
        out.append(row)
    save('tables/next_class.tex',table(out))
    detail_rows=[]
    for r in effects:
        if 'accuracy_lower' not in r:continue
        interval=lambda point,lo,hi: f"{float(r[point]):+.4f} [{float(r[lo]):+.4f}, {float(r[hi]):+.4f}]"
        label=f"{r['seed']} {r['setting']} {r['arm']} vs {r['baseline']}".replace('_',r'\_')
        detail_rows.append([label,interval('delta_macro_f1','macro_f1_lower','macro_f1_upper'),
                           interval('delta_accuracy','accuracy_lower','accuracy_upper'),
                           interval('log_loss_gain_nats','log_loss_gain_lower','log_loss_gain_upper')])
    save('next_statistical_details.tex',r'''\footnotesize
+\begin{longtable}{@{}p{5.0cm}rrr@{}}
+\caption{Direct paired contrasts. Positive macro-F1 and accuracy changes favor the appended input; positive log-loss gain means lower loss in nats per pair. Brackets are conditional 95\% percentile intervals from 10,000 connected-test-group resamples. Known uses three verdicts and code uses nine transitions. Split rows are not independent replications.}\\
+\toprule Split, setting and contrast & Macro-F1 change & Accuracy change & Log-loss gain\\\midrule\endhead
+'''.replace('\n+','\n')+table(detail_rows)+r'''\bottomrule\end{longtable}\normalsize''')
    pairedrows=[]
    for seed in PLAN['seeds']:
        row=[seed]
        for arm,baseline in [('context_relational','context_matched'),('context_relational','context_original')]:
            r=next(r for r in effects if int(r['seed'])==seed and r['arm']==arm and r['baseline']==baseline)
            row += [f"{float(r['delta_macro_f1']):+.4f} [{float(r['macro_f1_lower']):+.4f}, {float(r['macro_f1_upper']):+.4f}]"]
        pairedrows.append(row)
    save('next_context_intervals.tex',r'''
\begin{table*}[t]\centering\small
\caption{Known-prior attribution on identical historical test pairs. Changes are three-class macro-F1: enriched minus comparator. Brackets are 95\% percentile intervals from 10,000 paired connected-group resamples conditional on each fitted model.}
\label{tab:context-effects}
\begin{tabular}{@{}rll@{}}\toprule
Split & Entire enriched vector vs context & Roles vs context + original\\\midrule
'''+table(pairedrows)+r'''
\bottomrule\end{tabular}
\end{table*}
\begin{table*}[t]\centering\small
\caption{Known-prior next-verdict precision (P) and recall (R), descriptive means over five historical splits. All arms receive identical before-verdict and language context. Each split evaluates 28,479--33,953 pairs.}
\label{tab:context-class}
\begin{tabular}{@{}lrrrrrr@{}}\toprule
 & \multicolumn{2}{c}{Context} & \multicolumn{2}{c}{Context + original} & \multicolumn{2}{c}{Context + original + roles}\\
Verdict & P & R & P & R & P & R\\\midrule
\input{tables/next_class.tex}
\bottomrule\end{tabular}\end{table*}
''')
    rows=[]
    for setting,label,arms in [('known','Next verdict (3)', [('tokens','Context + tokens'),('tokens_original','+ original'),('tokens_original_roles','+ original + roles')]),
                               ('code','Transition (9)', [('lexical','Tokens'),('lexical_original','+ original'),('tokens_original_roles','+ original + roles')])]:
        for arm,name in arms:
            values=selected(setting,arm)
            if len(values)!=5:continue
            rows.append([label,name,*[f(avg(setting,arm,k)) for k in ['macro_f1','accuracy','log_loss_nats']]])
    save('tables/next_matched.tex',table(rows))
    paragraphs=[r'''\subsection{Roles Above Edited Tokens}
The matched token input is fixed across all three arms within each information setting. Every known-prior arm also receives the identical joint before-verdict and language context. Original + roles concatenates the original vector and the role block; it is distinct from cumulative L5. Vocabularies and scales use training rows only. All arms select regularization on validation macro-F1 using the same grid and convergence schedule. Table~\ref{tab:next-matched} separates the three-class and nine-class tasks.
\begin{table*}[t]\centering\small
\caption{Matched edited-token controls on identical CodeNet test pairs within each split. Entries are descriptive means over five historical splits. Macro-F1 uses the indicated class space; accuracy is per pair; log loss is nats per pair. ``+ original + roles'' appends both blocks to the token baseline.}
\label{tab:next-matched}
\begin{tabular}{@{}llrrr@{}}\toprule
Target (classes) & Input & Macro-F1 & Accuracy & Log loss\\\midrule
\input{tables/next_matched.tex}
\bottomrule\end{tabular}\end{table*}
''']
    for setting,label in [('known','known-prior next-verdict'),('code','code-only transition')]:
        arm='tokens_original_roles';base='tokens_original' if setting=='known' else 'lexical_original'
        sub=[r for r in effects if r['setting']==setting and r['arm']==arm and r['baseline']==base]
        if len(sub)==5:
            delta=mean(float(r['delta_macro_f1']) for r in sub);loss=mean(float(r['log_loss_gain_nats']) for r in sub)
            positive=sum(float(r['macro_f1_lower'])>0 for r in sub);includes=sum(float(r['macro_f1_lower'])<=0<=float(r['macro_f1_upper']) for r in sub)
            paragraphs.append(f"For {label} prediction, the direct gain from appending roles to tokens + original is {delta:+.4f} macro-F1; "
                              f"the mean log-loss reduction is {loss:+.4f} nats per pair. {positive} of five conditional macro-F1 intervals lie above zero and {includes} include zero. "
                              "These are exploratory fitted-model contrasts on overlapping historical test assignments. The per-split paired estimates and intervals are shown in Figure~\\ref{fig:next-controls}.")
    paragraphs.append(r'''The archived edited-token score of 0.226 used a different class weighting and fitting schedule. It is a separate reference, rather than the denominator of these matched effects. The class-weighted fixed-epoch sensitivity retains its adverse log losses. Its saved probabilities are finite, have the expected class order and normalized rows, and their argmax matches the stored decision. Nevertheless, many true-class probabilities are at or below numerical epsilon. Reported log losses clip these probabilities at machine epsilon, so they can understate more extreme losses. Stable normalized sigmoid probabilities therefore do not establish adequate optimization or calibration. We retain these results separately from the converged multinomial comparisons and do not relabel a normalization change as a new scientific gain.''')
    save('next_matched.tex','\n\n'.join(paragraphs)+r'''
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/next_controls.pdf}
\caption{Incremental roles above fixed edited tokens and original DeltaCode. Points show enriched-minus-baseline macro-F1 on each historical split; bars are 95\% conditional percentile intervals from 10,000 paired connected-test-group resamples. The known-prior panel uses three verdict classes and retains language context in both arms. The code-only panel uses nine transition classes. Split means are descriptive.}
\label{fig:next-controls}\end{figure*}
''')
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.25),layout='constrained')
    for ax,setting,base,label in zip(axes,['known','code'],['tokens_original','lexical_original'],['Known prior (3 classes)','Code only (9 classes)']):
        sub=[r for r in effects if r['setting']==setting and r['arm']=='tokens_original_roles' and r['baseline']==base]
        for y,r in enumerate(sub):
            x=float(r['delta_macro_f1']);lo=float(r['macro_f1_lower']);hi=float(r['macro_f1_upper'])
            ax.errorbar(x,y,xerr=[[max(0,x-lo)],[max(0,hi-x)]],fmt='o',color='#0072B2',capsize=2)
        ax.axvline(0,color='#888888',ls='--',lw=.7);ax.set_yticks(range(len(sub)),[r['seed'] for r in sub]);ax.set_title(label,fontsize=9)
        ax.set_xlabel('Macro-F1 change (roles appended)',fontsize=8);ax.set_ylabel('Split seed',fontsize=8);ax.tick_params(labelsize=8)
    fig.savefig(MANU/'figures/next_controls.pdf');plt.close(fig)
    encoder=[]
    for folder,arm,label in [(OUT/'edited_primary/42','lexical','Edited tokens'),(OUT/'prediction/42','encoder','Signed embedding'),(DEST/'42','encoder_tokens','Embedding + tokens'),
                             (OUT/'prediction/42','encoder_l5','Embedding + L5'),(DEST/'42','encoder_tokens_l5','Embedding + tokens + L5')]:
        path=folder/f'code-{arm}.json'
        if path.exists():
            r=json.loads(path.read_text());encoder.append([label,*[f(r['test'][k]) for k in ['macro_f1','accuracy','log_loss']],
                str(r['selected']['iterations']),str(r['selected']['converged'])])
    save('next_encoder.tex',r'''
\begin{table*}[t]\centering\small
\caption{Prespecified representative GraphCodeBERT comparison, split 42 (29,152 test pairs; nine transitions). Log loss is nats per pair. Encoder arms reuse the 256-token signed endpoint cache, training-only block scaling and validation-selected regularization. Iterations and convergence refer to the selected fit.}
\label{tab:next-encoder}
\begin{tabular}{@{}lrrrrl@{}}\toprule
Input & Macro-F1 & Accuracy & Log loss & Iterations & Converged\\\midrule
'''+table(encoder)+r'''
\bottomrule\end{tabular}\end{table*}
''')
    neural=next((r for r in effects if r['arm']=='encoder_tokens_l5' and r['baseline']=='encoder_tokens'),None)
    if neural:
        with (MANU/'next_encoder.tex').open('a') as stream:
            stream.write(f"\nAdding L5 to the fixed embedding-plus-tokens input changes macro-F1 by {float(neural['delta_macro_f1']):+.4f}, "
                         f"with conditional group interval [{float(neural['macro_f1_lower']):+.4f}, {float(neural['macro_f1_upper']):+.4f}]. "
                         f"It increases log loss by {-float(neural['log_loss_gain_nats']):.4f} nats per pair "
                         f"(interval [{-float(neural['log_loss_gain_upper']):.4f}, {-float(neural['log_loss_gain_lower']):.4f}]). "
                         "Both selected fits converge. The decision improvement therefore coexists with poorer probability scoring and does not isolate a role-only effect.\n")
    ret=read('retrieval_full_index.csv');rr=[]
    for arm,label in [('edit_tfidf','Edited-token TF--IDF'),('legacy','Original DeltaCode'),('relational','Original + roles')]:
        r=next(r for r in ret if r['arm']==arm)
        rr.append([label,f"{float(r['mrr']):.4f} [{float(r['mrr_lower']):.4f}, {float(r['mrr_upper']):.4f}]",f(r['recall_1']),f(r['recall_5']),f(r['tied'])])
    save('next_retrieval.tex',r'''
\begin{table*}[t]\centering\small
\caption{Full-index cross-language correspondence: 312 candidates, 312 distinct contextualized template identities repeated over 12 ordered language directions (3,744 queries). MRR and recall average uniform tie orderings; tie frequency counts queries whose relevant score is tied. Brackets are 95\% percentile intervals over 10,000 paired family resamples (26 families, all contexts/directions retained together). The lexical vocabulary uses candidate documents only.}
\label{tab:next-retrieval}
\begin{tabular}{@{}llrrr@{}}\toprule
Input & MRR [family interval] & Recall@1 & Recall@5 & Tie frequency\\\midrule
'''+table(rr)+r'''
\bottomrule\end{tabular}\end{table*}
''')
    save('next_behavior.tex',r'''
Only two families, \texttt{subtract\_order} and \texttt{reflect}, contain both labels (11 witnessed differences and one tested-domain agreement each). Both agreement cases occur in the square context, which removes the sign distinction. The other 24 are single-class and cannot support within-family AUC; their names, label counts and exclusion from that calculation are recorded in the artifact. Original DeltaCode has within-family AUC 0.5 in each mixed family. Original + roles scores 1.0 on \texttt{subtract\_order} and 0.0 on \texttt{reflect}, giving an equally weighted within-family AUC of 0.5. Two families supply insufficient support for a broad within-family discrimination claim.

The pooled estimate also compares probabilities from five separately fitted models whose score scales and training-family prevalence differ. Within-fold AUCs range from 0.083 to 0.500 for the original vector and from 0.040 to 0.500 with roles. Thus cross-fold score comparability alone does not account for the weak discrimination. Each template enters once after averaging its four renderings, joins match the manifest, and positive scores always refer to the witnessed-difference class. Family identity is strongly associated with the label, and the contexts provide limited independent behavioral diversity. We retain the original score orientation and the paired interval spanning zero.
''')
    save('next_retrieval_examples.tex',r'''
The full-index edited-token baseline reaches MRR 0.9848, substantially above both static vectors. The roles-minus-token contrast is $-0.3693$ with family interval $[-0.4461,-0.2981]$; no family has a positive mean gain over tokens. Roles improve on the original vector in 25 families, tie in one, and improve the mean in all 12 language directions. The authored renderings share expression vocabulary and helper functions, making lexical correspondence particularly strong. The result supports a gain within the compact static design, not superiority over lexical retrieval.

For reproducible examples we fix Python-to-C++ queries and take the lexicographically first template meeting each criterion. In \texttt{argument\_order/direct}, the query changes \texttt{mix(x,y)} to \texttt{mix(y,x)}. Tokens rank the square-context version above the direct counterpart (reciprocal rank 0.5); roles place the direct counterpart uniquely first. A recorded witness at $(-8,-7)$ changes the output from $-23$ to $-22$. For a strict enriched-score failure, \texttt{branch\_complement/offset\_x} changes a complementary conditional within an $x$-offset context. Roles prefer its \texttt{nested\_difference} context, giving expected reciprocal rank 0.225 for the true counterpart; tokens rank the correct context first. The actual Python returns are \texttt{x+(((x) if (x>0) else (y)))} before and \texttt{x+(((y) if (x<=0) else (x)))} after; the preferred distractor places the conditional inside $x-(y-\cdot)$. This edit agrees on all tested inputs. Full before/after sources, top distractors, similarities and witnesses are preserved in the example artifact. These selection rules illustrate favorable and adverse cases without estimating their prevalence.
''')
    save('next_abstract.tex',r'''Static edit representations can assign identical vectors to revisions with different observed outcomes. We distinguish exact ambiguity within a fixed cohort, predictive utility under a specified learner and information setting, and correspondence or behavioral discrimination on held-out transformations. On 153,388 CodeNet edit pairs, appending syntactic roles raises the empirical nine-transition accuracy ceiling from 0.823 to 0.886. Independent random coordinates can make that ceiling perfect without comparable held-out gains. With prior verdict and language fixed, adding the entire original-plus-roles vector improves three-class macro-F1 by '''+f'{total:.4f}'+r'''; the incremental gain from roles above the original vector is '''+f'{roles:.4f}'+r''', with little accuracy or log-loss change. Matched edited-token and frozen-encoder controls delimit the contribution of the appended evidence. A controlled benchmark contains 312 contextualized edits from 26 families, rendered in four languages and checked on 367 inputs per endpoint. Full-index cross-language retrieval MRR rises from 0.203 for the original vector to 0.615 with roles, while edited-token TF--IDF reaches 0.985. Family-disjoint behavioral ROC-AUC rises from 0.235 to 0.310, but the paired family interval spans zero. Only two families contain both behavioral labels, and their mean within-family AUC is 0.5 for both representations. These results establish task- and learner-dependent utility from retained syntactic distinctions while leaving general behavioral discrimination and independently annotated natural-edit accuracy unresolved.''')


    diagnostic=DEST/'unchanged_context_diagnostic.json'
    if diagnostic.exists():
        result=json.loads(diagnostic.read_text())
        assert len(result['rows'])==4
        assert all(all(r['equal_vectors'].values()) for r in result['rows'])
        save('next_context_diagnostic.tex',r'''
+\subsection{A Behavioral Collision After Role Enrichment}
+We specified a separate authored diagnostic before executing it. Both revisions replace \texttt{mix(x,y)} with \texttt{mix(y,x)}. One pair keeps an addition callee unchanged; the other keeps a subtraction callee unchanged. Within each language, both pairs have identical original vectors, identical original-plus-roles vectors, and identical L0--L5 vectors. Nevertheless, the addition pair agrees on all 367 tested inputs while the subtraction pair has a witnessed difference. At $(-8,-7)$ the addition outputs remain $-15$, whereas the subtraction outputs change from $-1$ to $1$.
+
+All four language renderings were executed in isolated harnesses and checked against separately specified arithmetic references. This is an explanatory two-context diagnostic, not another independent performance benchmark or an expansion of the 26 families. The roles retain the call permutation but omit the behaviorally relevant unchanged callee operator in this case. Additional evidence about that callee would be needed to separate the two observed behavioral labels. Successful event extraction alone would not remove this ambiguity.
+'''.replace('\n+','\n'))
    token_effects={}
    for setting,base in [('known','tokens_original'),('code','lexical_original')]:
        values=[r for r in effects if r['setting']==setting and r['arm']=='tokens_original_roles' and r['baseline']==base]
        if len(values)==5:token_effects[setting]=mean(float(r['delta_macro_f1']) for r in values)
    if len(token_effects)==2:
        sentence=(f"With edited tokens and original DeltaCode fixed, roles change macro-F1 by {token_effects['known']:+.4f} "
                  f"in the known-prior setting and {token_effects['code']:+.4f} in the code-only setting. ")
        path=MANU/'next_abstract.tex'
        text=path.read_text().replace('Matched edited-token and frozen-encoder controls delimit the contribution of the appended evidence. ',sentence)
        path.write_text(text)
        save('next_conclusion_controls.tex',sentence+"All five known-prior and four of five code-only conditional macro-F1 intervals include zero. "
             "The code-only mean log-loss reduction of 0.0055 nats per pair has a positive interval in each split, while known-prior probability effects are mixed. "
             "Thus most of the measured role-based class-balance improvement is not additional to the strong token signal under this learner.")


    if (DEST/'external_changeguard_expanded/summary.csv').exists():
        save('next_abstract.tex',r"""Static edit representations can assign identical vectors to revisions with different observed outcomes. We distinguish exact cohort ambiguity, predictive utility under a specified learner and information setting, and task-specific correspondence or behavioral discrimination. On 153,388 CodeNet pairs, appending roles raises the empirical nine-transition accuracy ceiling from 0.823 to 0.886. Independent random coordinates can make that ceiling perfect without comparable held-out gains. With prior verdict and language fixed, adding the entire original-plus-roles vector improves three-class macro-F1 by 0.0237; roles above the original vector contribute 0.0111, with small accuracy and log-loss changes. With edited tokens and original fixed, roles change macro-F1 by $-0.0004$ in the known-prior setting and $+0.0018$ in the nine-transition code-only setting. On 224 natural Python edits with released manual annotations, repository-transfer gains depend on baseline tuning and coexist with worse hybrid log loss than tokens alone. A controlled benchmark has 312 edits from 26 families, four language renderings and 367 inputs per endpoint. Full-index retrieval MRR rises from 0.203 for original DeltaCode to 0.615 with roles, while edited-token TF--IDF reaches 0.985. Family-disjoint behavioral ROC-AUC rises from 0.235 to 0.310, but its paired family interval spans zero. Only two families contain both labels; their mean within-family AUC is 0.5 for both representations. An executed unchanged-callee diagnostic retains behavioral collisions after enrichment. A blinded agent-assisted natural-edit audit exposes extractor/reference disagreements without establishing human-reference accuracy. These results establish conditional utility while leaving general behavioral discrimination and natural-edit extraction fidelity unresolved.""")

if __name__=='__main__':run()
