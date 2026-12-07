"""Write both the locked external result and its exploratory grid sensitivity."""
import csv,json
from pathlib import Path
from common import HERE,OUT

M=HERE/'manuscript';D=OUT/'next_revision'
def read(path):return list(csv.DictReader(path.open()))
def table(rows):return '\n'.join(' & '.join(str(x) for x in row)+r' \\' for row in rows)
def run():
    root=D/'external_changeguard';wide=D/'external_changeguard_expanded'
    labels={'length':'Length','edited_tokens':'Edited-token TF--IDF','original':'Original DeltaCode',
            'original_roles':'Original + roles','l5':'Cumulative L5','tokens_original':'Tokens + original',
            'tokens_original_roles':'Tokens + original + roles'}
    locked=read(root/'summary.csv');expanded=read(wide/'summary.csv')
    rows=[[labels[r['arm']],*(f"{float(r[k]):.4f}" for k in ['macro_f1','accuracy','auc','log_loss'])] for r in locked]
    text=r'''
\subsection{Repository Transfer of Released Natural-Change Annotations}
We acquired the released ChangeGuard corpus \cite{changeguard} at revision \texttt{058c40fc1b4e} under its repository license and froze a separate protocol before local fitting. It contains 299 Python function edits from ten projects. We retain the 224 pairs with explicit author annotations (93 preserving and 131 changing), excluding the authors' 75 unclear cases. All 224 satisfy the common parsing and feature-availability criteria. The prediction target is this released human judgment. These annotations supply neither feature-event reference labels nor fresh execution witnesses; their inter-annotator agreement is not available in the released records.

Each outer fold holds out one repository. Exact and identifier-masked token endpoint conflicts are purged from training, with the same procedure inside three-fold repository-grouped validation. No conflicts were found under these checks; approximate clone recall remains unknown. All inputs share eligible rows, training-only vocabulary/scales and validation macro-F1 selection of $C\in\{0.1,1\}$. Source functions are parsed without executing downloaded code. All 70 selected outer fits converge. We average each metric over repositories, avoiding pooled cross-model AUC. This tests transfer between repositories within a separate annotation corpus, rather than zero-shot transfer of CodeNet judge labels.

\begin{table*}[t]\centering\small
\caption{Protocol-locked natural-change annotation prediction: 224 function edits, ten held-out Python repositories, two author-annotated classes. Entries are equal-repository metric means; log loss is nats per pair within each repository. All test repositories support both classes. Regularization uses the original two-point validation grid.}
\label{tab:external-annotations}
\begin{tabular}{@{}lrrrr@{}}\toprule
Input & Macro-F1 & Accuracy & ROC-AUC & Log loss\\\midrule
'''+table(rows)+r'''
\bottomrule\end{tabular}\end{table*}

Under that locked grid, roles above tokens + original add 0.0974 mean repository macro-F1, with conditional 95\% project-bootstrap interval $[0.0223,0.1848]$. The entire enriched vector above tokens adds 0.1773, interval $[0.0965,0.2636]$; this latter gain includes the original block. Mean log loss is worse for the full hybrid than for tokens alone (0.7757 versus 0.6155 nats). Table~\ref{tab:external-annotations} therefore supports decision gains under this pipeline, with a probability trade-off.

Both length and tokens select the upper grid boundary in every fold. We consequently retain the locked analysis and add a dated, explicitly exploratory sensitivity with the same seven-point $C$ grid from $10^{-3}$ to $10^3$ for every arm. Tokens rise to 0.6194 macro-F1 and the full hybrid scores 0.6933. Roles above tokens + original still add 0.1067, interval $[0.0171,0.2055]$, but the full-hybrid versus tokens contrast is 0.0738 with interval $[-0.0370,0.1922]$. Its mean log loss is 1.6922 versus 0.6508 for tokens; the paired loss increase is 1.0414 nats, interval $[0.1777,2.0355]$. Thus the strong-baseline advantage is sensitive to regularization search and scoring criterion. The appendix retains every arm from both grids.

Project intervals resample all cases from each of ten repositories together, conditional on their fitted models. The source population was selected partly through refactoring-related commit keywords and excludes unclear annotations. These features of the dataset limit generalization. No threshold, grid point or annotation is selected using an outer fold's test scores, and the post hoc sensitivity is not presented as independent confirmation.
'''
    (M/'next_external.tex').write_text(text.strip()+'\n')
    rows=[]
    for grid,values in [('Locked',locked),('Expanded',expanded)]:
        for r in values:rows.append([grid,labels[r['arm']],*(f"{float(r[k]):.4f}" for k in ['macro_f1','accuracy','auc','ap','log_loss'])])
    details=r'''\section{Natural-Change Annotation Transfer: Complete Controls}
\small\begin{longtable}{@{}llrrrrr@{}}
\caption{Equal-repository means over ten outer folds on the same 224 author-annotated Python changes. Locked uses $C\in\{0.1,1\}$; expanded uses $10^{-3}$ through $10^3$ in seven logarithmic steps and is exploratory. Log loss is nats per pair; AP means average precision.}\\
\toprule Grid & Input & Macro-F1 & Accuracy & AUC & AP & Log loss\\\midrule\endhead
'''+table(rows)+r'''\bottomrule\end{longtable}\normalsize
The wider grid was introduced after checking training-validation boundary selections. Both analyses retain the same source eligibility, class definitions, grouped folds, feature scaling, selection criterion and held-out examples. The first two-point execution encountered a NumPy Boolean serialization failure after saving its first prediction matrix. That matrix is preserved and exactly matches the corrected retry. This engineering correction changed no scientific setting. The released authors' manual annotations have no recoverable per-rater pre-adjudication labels in this artifact; no agreement score is inferred.
'''
    (M/'next_external_appendix.tex').write_text(details+'\n')

if __name__=='__main__':run()
