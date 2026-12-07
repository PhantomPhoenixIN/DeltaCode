import csv
from pathlib import Path
import numpy as np
from common import PLAN, OUT
from inference import read_arm, paired_bootstrap
rows=[]
for seed in PLAN['seeds']:
    folder=OUT/'edited_primary'/str(seed)
    for arm,baseline in [('lexical_original','lexical'),('lexical_roles','lexical'),('lexical_l5','lexical')]:
        a,y,pred_a,pa=read_arm(folder,'code',arm)
        b,_,pred_b,pb=read_arm(folder,'code',baseline)
        assert all(a[k]==b[k] for k in ('row','sample_id','group','actual','previous'))
        result=paired_bootstrap(a['group'],y,pred_a,pred_b,pa,pb,9,10000,PLAN['bootstrap']['seed']+seed)
        rows.append({'seed':seed,'arm':arm,'baseline':baseline,**result})
path=OUT/'matched_lexical_bootstrap.csv'
with path.open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
print(path)
