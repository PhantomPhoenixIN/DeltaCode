"""Reconstruct full-index tie intervals for all headline retrieval methods."""
import csv,json
from itertools import permutations
import numpy as np
from common import OUT,write_table
from deltacode.codenet_lexical import diff
from retrieval import metrics,method_similarities

def run():
    source=json.loads((OUT/'behavior_fixtures.json').read_text())['rows']
    languages=sorted({r['language'] for r in source})
    corpus={l:sorted((r for r in source if r['language']==l),key=lambda r:r['template']) for l in languages}
    docs={l:[diff(r['before'],r['after'],True) for r in rows] for l,rows in corpus.items()}
    stored={}
    for row in csv.DictReader((OUT/'retrieval_queries.csv').open()):
        if row['size']=='312' and row['requested_hard_fraction']=='0.5' and row['method'] in ['legacy','relational','edit_tfidf']:
            stored[row['source'],row['target'],row['method'],row['template']]=row
    output=[]
    for src,dst in permutations(languages,2):
        a,b=corpus[src],corpus[dst]
        sims,_=method_similarities(a,b,docs[src],docs[dst])
        for arm in ['legacy','relational','edit_tfidf']:
            for i,row in enumerate(a):
                assert row['template']==b[i]['template']
                scores=sims[arm][i];reference=scores[i]
                low=int(np.sum(scores>reference+1e-12))+1;high=int(np.sum(scores>=reference-1e-12))
                recomputed=metrics(scores,i);old=stored[src,dst,arm,row['template']]
                for key in ['mrr','recall_1','recall_5','expected_rank','tied']:
                    assert abs(float(recomputed[key])-float(old[key]))<1e-9,(src,dst,arm,row['template'],key)
                top=int(scores.argmax())
                output.append({'source':src,'target':dst,'arm':arm,'template':row['template'],'family':row['family'],
                    'rank_low':low,'rank_high':high,'relevant_similarity':float(reference),'top_similarity':float(scores[top]),
                    'first_maximum_candidate':b[top]['template'],'top_candidate_selection':'index order only; metrics average all tie orderings',
                    **recomputed})
        print(f'{src}->{dst}: all 936 headline ranks verified',flush=True)
    write_table(OUT/'next_revision/retrieval_rank_trace.csv',output)

if __name__=='__main__':run()
