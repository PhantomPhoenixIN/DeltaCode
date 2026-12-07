"""Build evidence-backed vector charts for the final manuscript."""

import csv
import json
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from common import HERE, OUT, PLAN, ROOT

FIG=HERE/"manuscript"/"figures"
NAVY="#17364e"
TEAL="#087a74"
RUST="#af5036"
SLATE="#596c81"
GRID="#dce5eb"


def read(name):
    path=OUT/name
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def tidy(ax, title="", direction="x"):
    ax.spines[["top","right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=direction,color=GRID,linewidth=.7)
    ax.set_title(title,loc="left",color=NAVY,fontweight="bold",fontsize=10)


def save(fig, name):
    fig.savefig(FIG/f"{name}.pdf")
    plt.close(fig)


def diagram():
    fig,ax=plt.subplots(figsize=(7.15,2.16),layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    blocks=((.10,.67,"Before and after\nsource programs"),
            (.35,.67,"Language-specific parse\nand shared observations"),
            (.61,.67,"Signed and localized\nchanges + syntactic roles"),
            (.88,.67,"Nested vectors\nL0 through L5"),
            (.61,.19,"In-cohort\ncollision analysis"),
            (.88,.19,"Held-out prediction,\nretrieval, and behavior"))
    for i,(x,y,label) in enumerate(blocks):
        ax.text(x,y,label,ha="center",va="center",fontsize=8.6,color=NAVY,
                bbox={"boxstyle":"round,pad=.52","fc":"#e5f4f2" if i>=4 else "#eef3f7","ec":"#9db9c6"})
    for a,b in ((.198,.235),(.478,.495),(.727,.790)):
        ax.annotate("",(b,.67),(a,.67),arrowprops={"arrowstyle":"->","color":SLATE})
    for x in (.61,.88):
        ax.annotate("",(x,.34),(x,.50),arrowprops={"arrowstyle":"->","color":SLATE})
    ax.text(.12,.18,"Judge labels and runtime witnesses\nenter evaluation separately",fontsize=8.2,ha="center",color=SLATE)
    ax.text(.33,.18,"Evaluate availability\nand split integrity",fontsize=8.2,ha="center",color=SLATE)
    save(fig,"framework")


def predictions():
    observations=defaultdict(list)
    for path in (OUT/"prediction").glob("*/*.json"):
        rec=json.loads(path.read_text())
        if "test" in rec and not rec["arm"].endswith("_fixed300"):
            observations[rec["setting"],rec["arm"]].append(rec)
    return observations


def prior_and_entropy(groups):
    sets=[("prior_probability","Prior verdict"),("prior_language_probability","Prior + language"),
          ("context_matched","Context fit"),("context_original","Context + original"),
          ("context_relational","Context + original + roles"),("context_l5","Context + L5")]
    fig,(a,b)=plt.subplots(1,2,figsize=(7.15,2.7),layout="constrained")
    for y,(arm,label) in enumerate(sets):
        scores=groups["known",arm]
        if len(scores)!=5: continue
        values=[x["test"]["macro_f1"] for x in scores]
        a.scatter(values,np.repeat(y,len(values)),facecolors="none",edgecolors=SLATE,s=19)
        a.scatter(mean(values),y,marker="D",color=TEAL,s=25,zorder=3)
    a.set(yticks=range(len(sets)),yticklabels=[v for _,v in sets],
          xlabel="Held-out next-verdict macro-F1",ylim=(len(sets)-.4,-.6))
    tidy(a,"A   Prediction with the prior verdict")
    rows={(r["representation"],r["context"],r["outcome"]):r for r in read("conditional_information.csv")}
    arms=[("none","as_named","No context"),("prior","as_named","Prior verdict"),
          ("prior_language","as_named","Prior + language"),
          ("legacy_full","prior_language","Context + original"),
          ("legacy_relational","prior_language","Context + original + roles"),("l5","prior_language","Context + L5")]
    vals=[float(rows[name,context,"after"]["entropy_nats"]) for name,context,label in arms]
    b.barh(range(len(vals)),vals,color=[SLATE]*3+[TEAL]*3,height=.57)
    for y,v in enumerate(vals): b.text(v+.013,y,f"{v:.3f}",va="center",fontsize=8)
    b.set(xlim=(0,.96),yticks=range(len(vals)),yticklabels=[x[2] for x in arms],
          xlabel="Empirical entropy (nats per edit)",ylim=(len(vals)-.4,-.6))
    tidy(b,"B   In-cohort next-verdict ambiguity")
    save(fig,"context_and_entropy")


def ceiling_accuracy(groups):
    by_name={r["representation"]:float(r["accuracy_ceiling"]) for r in read("conditional_information.csv")
        if r["outcome"]=="transition" and r["context"]=="none"}
    x,y,labels=[],[],[]
    for name,score in (("length","length"),("legacy_full","original"),("legacy_relational","relational"),
                       ("l5","l5")):
        rec=groups["code",score]
        if len(rec)==5:
            x.append(by_name[name])
            y.append(mean(r["test"]["accuracy"] for r in rec))
            labels.append(score.capitalize())
    noise=[]
    for seed in PLAN["seeds"]:
        path=ROOT/f"results/extension_v2/direction_grid/{seed}/legacy_full_noise.parquet"
        if path.is_file():
            prediction=pq.read_table(path,columns=["actual","predicted"]).to_pydict()
            noise.append(float(np.mean(np.asarray(prediction["actual"])==prediction["predicted"])))
    if len(noise)==5:
        x.append(by_name["original_plus_noise"]); y.append(mean(noise)); labels.append("Original + noise")
    fig,ax=plt.subplots(figsize=(3.45,2.55),layout="constrained")
    ax.scatter(x,y,s=33,color=TEAL,zorder=3)
    offsets={"Length":(3,-13),"Original":(-9,-15),"Relational":(-19,8),"L5":(-12,8),"Original + noise":(-67,-17)}
    for a,b,label in zip(x,y,labels):
        ax.annotate(label,(a,b),xytext=offsets[label],textcoords="offset points",fontsize=8,color=NAVY)
    ax.set(xlabel="Empirical in-cohort accuracy ceiling",ylabel="Held-out transition accuracy",
           xlim=(min(x)-.03,1.03),ylim=(min(y)-.018,max(y)+.021))
    tidy(ax,direction="both")
    save(fig,"ceiling_and_accuracy")


def tasks():
    retrieval=read("retrieval_group_intervals.csv")
    behavior=read("behavior_auc_intervals.csv")
    if not retrieval or not behavior: return
    fig,(a,b)=plt.subplots(1,2,figsize=(7.15,2.7),layout="constrained")
    sizes=sorted({int(r["candidates"]) for r in retrieval})
    for arm,label,color,style in (("legacy","Original",SLATE,"--"),("relational","+ Roles",TEAL,"-"),
                                  ("edit_tfidf","Token TF-IDF",RUST,":")):
        points=[]
        for size in sizes:
            row=next(r for r in retrieval if r["arm"]==(arm if arm!="legacy" else "relational")
                     and int(r["candidates"])==size and float(r["targeted_fraction"])==.5)
            points.append(float(row["legacy_mrr"] if arm=="legacy" else row["mrr"]))
        a.plot(sizes,points,style,color=color,marker="o",markersize=4,label=label)
    a.set(xlabel="Candidates per query",ylabel="Mean reciprocal rank",xticks=sizes,ylim=(0,1))
    a.legend(frameon=False,fontsize=8)
    tidy(a,"A   Retrieval with targeted distractors","y")
    order=(("length","Length"),("legacy","Original"),("relational","+ Roles"),("l0","L0"),("l5","L5"))
    b.axvline(.5,color=SLATE,linestyle="--",linewidth=1)
    for y,(arm,label) in enumerate(order):
        row=next(r for r in behavior if r["arm"]==arm)
        value,lo,hi=(float(row[k]) for k in ("auc","auc_lower","auc_upper"))
        b.errorbar(value,y,xerr=[[value-lo],[hi-value]],fmt="o",color=RUST if arm=="relational" else TEAL,
                   capsize=3,markersize=4)
    b.set(xlabel="Family-disjoint ROC-AUC",yticks=range(len(order)),yticklabels=[label for _,label in order],
          xlim=(0,1),ylim=(len(order)-.5,-.5))
    tidy(b,"B   Behavioral discrimination")
    save(fig,"retrieval_and_behavior")


def efficiency(groups):
    values=read("efficiency_cpu_summary.csv")
    if not values: return
    fig,ax=plt.subplots(figsize=(3.45,2.25),layout="constrained")
    for name,label in (("original","Original"),("relational","+ Roles"),("l5","L5")):
        rows=groups["code",name]
        if len(rows)!=5: continue
        cost=next(r for r in values if r["method"]==name and r["length_stratum"]=="all")
        x=float(cost["median_ms"]); score=mean(r["test"]["macro_f1"] for r in rows)
        ax.scatter(x,score,s=28,color=TEAL)
        ax.annotate(f"{label}, {cost['float32_bytes']} B",(x,score),xytext=(4,4),
                    textcoords="offset points",fontsize=7.5)
    ax.set(xlabel="Warm median CPU extraction (ms / pair)",ylabel="Held-out transition macro-F1",
           ylim=(.089,.132),xlim=(0,22))
    tidy(ax,direction="both")
    save(fig,"measured_static_cost")


if __name__=="__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"pdf.fonttype":42})
    groups=predictions()
    diagram()
    prior_and_entropy(groups)
    ceiling_accuracy(groups)
    tasks()
    efficiency(groups)
