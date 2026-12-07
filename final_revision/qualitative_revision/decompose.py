"""Full-cohort feature resolution, group concentration and edit-size diagnostics."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from study import *
from information import describe
idx,x=matrices();y=np.array([CLASSES.index(v) for v in idx['label_value']]);base=group_rows(x['legacy_full']);enriched=group_rows(x['legacy_relational'])
original=describe(base,y);rows=[]
for j,name in enumerate(RELATIONAL):
 child=group_rows(np.column_stack((base,x['legacy_relational'][:,180+j])))
 s=describe(child,y)
 rows.append({'feature':name,'resolved_opposite_label_pairs':original['opposite_label_pairs']-s['opposite_label_pairs'],'minority_rows_removed':round((s['accuracy_ceiling']-original['accuracy_ceiling'])*len(y)),'entropy_reduction_nats':original['entropy_nats']-s['entropy_nats'],'scope':'one feature appended to original; contributions overlap'})
write_table(DEST/'feature_resolution_full_cohort.csv',rows)
# Global parent groups, including cross-language pairs, match the published denominator.
parent=defaultdict(list)
for i,g in enumerate(base):parent[int(g)].append(i)
c=[]
for g,rr in parent.items():
 n=np.bincount(y[rr],minlength=9);before=(len(rr)**2-int(n@n))//2
 children=defaultdict(list)
 for i in rr:children[int(enriched[i])].append(i)
 after=0
 for cc in children.values():
  n=np.bincount(y[cc],minlength=9);after+=(len(cc)**2-int(n@n))//2
 if before:c.append({'parent_group':g,'rows':len(rr),'before_pairs':before,'resolved_pairs':before-after})
c.sort(key=lambda r:-r['resolved_pairs']);write_table(DEST/'global_resolution_concentration.csv',c)
assert sum(r['before_pairs'] for r in c)==original['opposite_label_pairs']
total=sum(r['resolved_pairs'] for r in c)
dump(DEST/'concentration_summary.json',{'resolved_pairs':total,'largest_group_fraction':c[0]['resolved_pairs']/total,'top5_group_fraction':sum(r['resolved_pairs'] for r in c[:5])/total,'largest_group_rows':c[0]['rows'],'all_groups':len(c),'note':'global parent groups; unlike within-language qualitative eligibility'})
p=predictions();actual=np.array(p['original']['actual']);test=np.array(p['original']['row']);support=[]
# These flags are mechanically extracted observations, not validated edit-type ground truth.
for j,name in enumerate(RELATIONAL):
 mask=x['legacy_relational'][test,180+j]!=0
 if not mask.any():continue
 a=np.array(p['original']['predicted'])[mask]==actual[mask];b=np.array(p['static']['predicted'])[mask]==actual[mask]
 support.append({'observation':name,'test_support':int(mask.sum()),'original_accuracy':float(a.mean()),'static_accuracy':float(b.mean()),'corrected':int((~a&b).sum()),'harmed':int((a&~b).sum()),'classification':'overlapping implemented observation flag, not independent semantic edit category'})
write_table(DEST/'observation_prediction_breakdown.csv',support)
print('Feature resolution and global concentration verified',flush=True)
