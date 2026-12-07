"""Detailed retrieval, holdout, and controlled extraction figures."""

import csv
import json
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import OUT
from manuscript_tables import gather
from publication_figures import TEAL, RUST, NAVY, SLATE, tidy, save

LANGS=(("c","C"),("cpp","C++"),("java","Java"),("python","Python"))


def read(name):
    file=OUT/name
    if not file.is_file():return []
    with file.open() as stream:return list(csv.DictReader(stream))


def heatmap():
    rows=read("retrieval_summary.csv")
    if not rows:return
    lookup={(r["source"],r["target"],int(r["size"]),float(r["requested_hard_fraction"]),r["method"]):
            float(r["mean_mrr"]) for r in rows}
    fig,axes=plt.subplots(1,3,figsize=(7.15,2.5),layout="constrained")
    for ax,size in zip(axes,(24,100,312)):
        table=np.full((4,4),np.nan)
        for i,(a,_) in enumerate(LANGS):
            for j,(b,_) in enumerate(LANGS):
                if a!=b:
                    table[i,j]=lookup[a,b,size,.5,"relational"]
        image=ax.imshow(table,vmin=0,vmax=1,cmap="viridis")
        for i,j in zip(*np.where(np.isfinite(table))):
            ax.text(j,i,f"{table[i,j]:.2f}",ha="center",va="center",fontsize=8,
                    color="white" if table[i,j]<.5 else "#15292d")
        ax.set_title(f"{size} candidates")
        ax.set(xticks=range(4),yticks=range(4),xticklabels=[x[1] for x in LANGS],
               yticklabels=[x[1] for x in LANGS],xlabel="Target language")
    axes[0].set_ylabel("Query language")
    fig.colorbar(image,ax=axes,fraction=.045,pad=.025,label="MRR with relational features")
    save(fig,"retrieval_heatmaps")


def transfer_plot():
    methods=(("original","Original"),("relational","+ Roles"),("l5","L5"),("lexical","Edited TF–IDF"),("encoder_l5","Encoder + L5"))
    data={}
    for key,label in LANGS:
        path=OUT/"transfer"/f"{key}-42"
        for arm,_ in methods:
            f=path/f"code-{arm}.json"
            if f.exists(): data[key,arm]=json.loads(f.read_text())["test"]
    available=[(k,l) for k,l in methods if all((language,k) in data for language,_ in LANGS)]
    if len(available)<2:return
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.45),layout="constrained")
    colors=[SLATE,TEAL,NAVY,RUST,"#775496"]
    for ax,key,heading in zip(axes,("macro_f1","macro_f1_supported"),("A   All nine transitions","B   Test-supported classes")):
        for i,(arm, label) in enumerate(available):
            vals=[data[lang,arm][key] for lang,_ in LANGS]
            ax.plot(range(4),vals,"o-",color=colors[i],label=label,markersize=3)
        ax.set(xticks=range(4),xticklabels=[l for k,l in LANGS],ylabel="Macro-F1",xlabel="Held-out language")
        tidy(ax,heading,"y")
    axes[1].legend(frameon=False,fontsize=7,loc="best")
    save(fig,"language_holdout")


def alignment_plot():
    probes=read("alignment_challenge.csv")
    if not probes:return
    families=(("operand_swap","Operand order"),("operator_replace","Operator replacement"),
              ("threshold","Threshold"),("argument_swap","Argument order"),("assignment_target","Assignment target"),
              ("assignment_source","Assignment source"),("index_change","Index expression"),("insert_shift","Insertion"),
              ("insert_shift_two","Insertion shifts paths"),("move_shift","Statement relocation"),
              ("rename","Coordinated rename"),("parentheses","Parentheses"),("mixed","Swap plus insertion"))
    methods=(("ast_path","AST path"),("sequence","Sequence"),("parent_aware","Parent aware"),("hybrid","Hybrid"))
    index={(r["case"],r["method"]):int(r["matches_reference"]=="True") for r in probes}
    matrix=np.array([[index[case,method] for method,_ in methods] for case,_ in families])
    from matplotlib.colors import ListedColormap
    fig,ax=plt.subplots(figsize=(4.2,3.35),layout="constrained")
    ax.imshow(matrix,cmap=ListedColormap(["#eac0b3","#cde9e4"]),aspect="auto",vmin=0,vmax=1)
    for i,j in np.ndindex(matrix.shape):
        ax.text(j,i,"match" if matrix[i,j] else "miss",ha="center",va="center",color=NAVY,fontsize=7)
    ax.set(xticks=range(4),xticklabels=[label for _,label in methods],
           yticks=range(len(families)),yticklabels=[label for _,label in families])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    save(fig,"alignment_probes")


def lexical_plot():
    sparse=gather("sparse_sensitivity")
    primary=gather("edited_primary")
    groups=(("lexical","TF-IDF"),("lexical_original","+ Original"),("lexical_roles","+ Roles"),
            ("lexical_l5","+ L5"),("lexical_length","+ Length"),("lexical_noise","+ Noise"))
    if not all(len(primary["code",key])==5 for key,_ in groups[:4]):return
    fig,ax=plt.subplots(figsize=(6.2,2.9),layout="constrained")
    for offset,collection,label,color in ((-.13,primary,"L-BFGS, unweighted",TEAL),(.13,sparse,"Averaged SGD, weighted",RUST)):
        for i,(key,title) in enumerate(groups):
            values=[r["test"]["macro_f1"] for r in collection["code",key].values()]
            if len(values)!=5:continue
            ax.plot([min(values),max(values)],[i+offset]*2,color=color,linewidth=1.3)
            ax.scatter(mean(values),i+offset,color=color,s=30,label=label if i==0 else None,zorder=4)
    ax.set(yticks=range(len(groups)),yticklabels=[title for _,title in groups],ylim=(len(groups)-.55,-.55),
           xlabel="Code-only macro-F1")
    tidy(ax,"Matched lexical augmentation by learner objective")
    ax.legend(frameon=False,fontsize=8)
    save(fig,"lexical_complementarity")


if __name__=="__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"pdf.fonttype":42})
    heatmap()
    transfer_plot()
    alignment_plot()
    lexical_plot()
