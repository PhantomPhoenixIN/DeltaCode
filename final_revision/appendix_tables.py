"""Generate appendix evidence summaries and secondary figures."""

import csv
import json
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import HERE, OUT, PLAN
from manuscript_tables import gather, mean_test
from publication_figures import TEAL, RUST, NAVY, SLATE, tidy, save

MANU=HERE/"manuscript"


def read(path):
    if not path.is_file():return []
    with path.open() as src:return list(csv.DictReader(src))


def table(title, heads, rows):
    if not rows:
        return ""
    fmt="l"+"r"*(len(heads)-1)
    return "\\subsection{"+title+"}\n\\begin{center}\\small\n\\begin{tabular}{"+fmt+"}\\toprule\n"+" & ".join(heads)+r" \\\midrule" +"\n" + "\n".join(
        " & ".join(str(v) for v in row)+r" \\" for row in rows)+"\n\\bottomrule\\end{tabular}\n\\end{center}\n"


def cal_plot():
    root=OUT/"calibration/42"
    bins=read(root/"bins.csv")
    curve=read(root/"risk.csv")
    if not bins or not curve:return False
    fig,(a,b)=plt.subplots(1,2,figsize=(7.15,2.6),layout="constrained")
    for arm,label,color in (("original","Original",NAVY),("edit_lexical","Edited-token TF–IDF",RUST),
                            ("l5","L5",TEAL),("encoder_l5","Frozen encoder + L5",SLATE)):
        observed=[r for r in bins if r["setting"]=="code" and r["method"]=="temperature"
                  and r["arm"]==arm and int(r["n"])>=40]
        a.plot([float(r["mean_confidence"]) for r in observed],[float(r["accuracy"]) for r in observed],
               marker="o",markersize=3,color=color,label=label)
        vals=[r for r in curve if r["setting"]=="code" and r["method"]=="temperature" and r["arm"]==arm]
        b.plot([float(r["coverage"]) for r in vals],[float(r["risk"]) for r in vals],color=color,label=label)
    a.plot([0,1],[0,1],color=SLATE,linestyle="--",linewidth=.8)
    a.set(xlim=(.18,1),ylim=(.18,1),xlabel="Mean confidence per bin",ylabel="Observed accuracy")
    tidy(a,"A   Top-label reliability","both")
    b.set(xlabel="Coverage",ylabel="Observed error among kept predictions",ylim=(0,.62))
    b.legend(frameon=False,fontsize=8)
    tidy(b,"B   Selective risk","both")
    save(fig,"final_calibration")
    return True


def ablation_plot():
    root=OUT/"ablations"
    records={}
    for learner in ("logistic","histogram"):
        parent=root/learner
        base=parent/"edit_magnitude/42/code-full.json"
        if not base.is_file():continue
        base=json.loads(base.read_text())["test"]["macro_f1"]
        records[learner]={path.parents[1].name:base-json.loads(path.read_text())["test"]["macro_f1"]
                          for path in parent.glob("*/42/code-without.json")}
    if not records or len(set.intersection(*(set(x) for x in records.values())))<5:return False
    labels=sorted(set.intersection(*(set(x) for x in records.values())))
    fig,ax=plt.subplots(figsize=(6.9,max(2.7,len(labels)*.20+.85)),layout="constrained")
    for offset,learner,color in ((-.13,"logistic",TEAL),(.13,"histogram",RUST)):
        if learner in records:
            ax.scatter([records[learner][key] for key in labels],np.arange(len(labels))+offset,
                       color=color,s=20,label=learner.capitalize(),zorder=3)
    ax.axvline(0,color=SLATE,linewidth=.8)
    ax.legend(frameon=False,fontsize=8)
    ax.set(yticks=range(len(labels)),yticklabels=[x.replace("_"," ") for x in labels],
           ylim=(len(labels)-.5,-.5),xlabel="Macro-F1 of full input minus macro-F1 without the family")
    tidy(ax,"Contribution under a fixed-budget refit")
    save(fig,"final_ablations")
    return True


def main():
    parts=[]
    core=gather("prediction")
    lexical_arms=(
        ("before_tfidf","Before tokens"),("after_tfidf","After tokens"),
        ("concat_tfidf","Concatenated endpoints"),("signed_tfidf_difference","Signed endpoint difference"),
        ("absolute_tfidf_difference","Absolute endpoint difference"),("edited_tfidf","Edited tokens"),
        ("inserted_tfidf","Inserted tokens"),("removed_tfidf","Deleted tokens"),
        ("normalized_edited_tfidf","Identifier-normalized edits"),("character_tfidf","Character n-grams"),
        ("two_channel_edit_tfidf","Two-channel add/delete tokens"))
    lexical_rows=[]
    for arm,label in lexical_arms:
        rows=core["code",arm]
        if len(rows)==5:
            lexical_rows.append((label,f"{mean_test(rows,'macro_f1'):.4f}",f"{mean_test(rows,'log_loss'):.4f}"))
    parts.append(table("Train-vocabulary lexical representation baselines",("Representation","Macro-F1","Log loss"),lexical_rows))
    # Fixed-budget versus extended optimizer statistics.
    rows=[]
    for arm,label in (("original","Original static"),("relational","Relational static"),("l5","L5"),
                      ("encoder","GraphCodeBERT"),("encoder_l5","GraphCodeBERT + L5")):
        fixed=core["code",arm+"_fixed300"]
        extended=core["code",arm]
        if len(fixed)==len(extended)==5:
            rows.append((label, f"{mean_test(fixed,'macro_f1'):.4f}",f"{mean_test(extended,'macro_f1'):.4f}",
                         sum(x["selected"]["converged"] for x in fixed.values()),
                         sum(x["selected"]["converged"] for x in extended.values()), 
                         int(mean(x["selected"]["iterations"] for x in extended.values()))))
    parts.append(table("Explicit optimization budget comparison",
                       ("Arm","300-iter F1","Extended F1","Conv. fixed","Conv. ext.","Mean iter."),rows))
    mlp=defaultdict(list)
    for path in (OUT/"learner_sensitivity/mlp").glob("*/*/*.json"):
        record=json.loads(path.read_text())
        mlp[record["arm"]].append(record["test"]["macro_f1"])
    parts.append(table("Validation-stabilized MLP on historical folds",("Arm","Fits","Macro-F1 mean","Range"),
                       [(arm,len(values),f"{mean(values):.4f}",f"{min(values):.4f}--{max(values):.4f}")
                        for arm,values in sorted(mlp.items())]))
    transfer=[]
    for folder in sorted((OUT/"transfer").glob("*-42")):
        if not (folder/"support.json").exists():continue
        support=json.loads((folder/"support.json").read_text())
        for arm in ("raw_namespaced","raw_shared","original","relational","l5","lexical","lexical_relational","encoder","encoder_l5"):
            f=folder/f"code-{arm}.json"
            if f.exists():
                record=json.loads(f.read_text())["test"]
                transfer.append((folder.name.removesuffix("-42"),arm.replace("_"," "),support["train"],support["test"],
                                 f"{record['macro_f1']:.4f}",f"{record['macro_f1_supported']:.4f}"))
    if transfer:
        parts.append(r"\subsection{Language and chronological transfer}"+"\n"+
                     r"\small\begin{longtable}{@{}llrrrr@{}}"+"\n"+
                     r"\toprule Target & Input & Train & Test & F1 all & F1 supported\\\midrule\endhead"+"\n"+
                     "\n".join(" & ".join(map(str,row))+r" \\" for row in transfer)+
                     "\n"+r"\bottomrule\end{longtable}\normalsize")
    support=read(OUT/"leakage_support.csv")
    parts.append(table("Leakage sensitivity test support",("Seed","Protocol","Train","Validation","Test"),
        [(seed,protocol.replace("_"," "),*(by[seed,protocol,part] for part in ("train","validation","test")))
         for by in [{(r["seed"],r["protocol"],r["partition"]):r["retained"] for r in support}]
         for seed,protocol in sorted({(r["seed"],r["protocol"]) for r in support})]))
    leakage=[]
    for protocol in ("author","problem_clone_author_purged"):
        for seed in PLAN["seeds"]:
            n=next((r["retained"] for r in support if r["seed"]==str(seed) and
                    r["protocol"]==protocol and r["partition"]=="test"),"--")
            for arm in ("original","relational","l5"):
                marker=OUT/"leakage_prediction"/protocol/str(seed)/f"code-{arm}.json"
                if marker.exists():
                    metric=json.loads(marker.read_text())["test"]["macro_f1"]
                    leakage.append((seed,protocol.replace("_"," "),n,arm.replace("_"," "),f"{metric:.4f}"))
    if leakage:
        parts.append(table("Author-disjoint and problem-clone-author-purged predictions",
                           ("Seed","Protocol","Test rows","Input","Macro-F1"),leakage))
    swe=read(OUT/"swe_metrics.csv")
    summary=defaultdict(list)
    for row in swe: summary[row["protocol"],row["arm"]].append(row)
    parts.append(table("SWE-bench recorded resolution",("Protocol","Arm","Folds","Mean AP","Gain vs length"),
                        [(p,arm.replace("_"," "),len(vals),f"{mean(float(x['ap']) for x in vals):.3f}",
                           f"{mean(float(x['gain_over_length']) for x in vals):+.3f}")
                         for (p,arm),vals in sorted(summary.items())
                         if arm in ("length","original","relational","l5_file_aggregation","edit_lexical","lexical_plus_original")]))
    lexical_ci=read(OUT/"matched_lexical_bootstrap.csv")
    if lexical_ci:
        parts.append(table("Matched edited-token lexical contrasts",("Seed","Added block","Macro-F1 gain [95\\% group CI]","Log-loss gain [95\\% group CI]"),
            [(r["seed"],r["arm"].replace("lexical_",""),
              f"{float(r['delta_macro_f1']):+.4f} [{float(r['macro_f1_lower']):+.4f}, {float(r['macro_f1_upper']):+.4f}]",
              f"{float(r['log_loss_gain_nats']):+.4f} [{float(r['log_loss_gain_lower']):+.4f}, {float(r['log_loss_gain_upper']):+.4f}]")
             for r in lexical_ci if r["arm"] in ("lexical_original","lexical_roles","lexical_l5")]))
    qwen=[]
    for model,label in (("01_qwen_coder_1_5b","Qwen 1.5B"),("02_qwen_coder_7b","Qwen 7B")):
        rows=read(OUT/"qwen"/model/"metrics.csv")
        for arm,arm_label in (("embedding","Selected endpoint"),("l5","Endpoint + L5"),("relational","Endpoint + roles")):
            selected=[r for r in rows if r["arm"]==arm and r["probability"]=="calibrated"]
            if selected:
                qwen.append((label,arm_label,len(selected),f"{mean(float(r['macro_f1']) for r in selected):.4f}",
                             f"{mean(float(r['log_loss']) for r in selected):.4f}",
                             f"{mean(float(r['ece']) for r in selected):.4f}"))
    if qwen:
        parts.append(table("Frozen Qwen decoder fusion on the cached 5,000-pair sample",("Checkpoint","Input","Folds","Macro-F1","Log loss","Top-label ECE"),qwen))
        parts.append("Endpoint selection and temperature calibration use validation data within each historical fold. These fold results concern a sampled subset and should not be interpreted as full-cohort estimates. The L5 contrast is small and checkpoint-specific; macro-F1 changes do not imply calibrated probability gains.")
    if cal_plot():
        parts.append(r'''
\subsection{Confidence after validation-only temperature scaling}
Figure-level estimates use code-only seed 42. A plotted reliability bin requires at least 40 test examples. Risk is the error rate within the most confident retained examples. Equal-confidence ordering is stable by original test row. This can affect the low-coverage part of a curve.
\begin{center}\includegraphics[width=\linewidth]{figures/final_calibration.pdf}\end{center}
''')
    if ablation_plot():
        parts.append(r'''
\subsection{Leave-one-family-out feature effects}
The points compare fixed-configuration refits on split 42. Positive values indicate that removing the named family reduces macro-F1. Noise replacement and family-only arms are in the machine-readable results.
\begin{center}\includegraphics[width=\linewidth]{figures/final_ablations.pdf}\end{center}
''')
    (MANU/"appendix_generated.tex").write_text("\n\n".join(x.strip() for x in parts if x.strip())+"\n")


if __name__=="__main__":
    main()
