"""Compare non-mutating role alignment alternatives on authored challenges."""

from copy import copy
from difflib import SequenceMatcher
from time import perf_counter_ns

from annotation_package import PROBES
from common import OUT, write_table
from deltacode.extension_v1.features import inspect_endpoint, relational


def expression_signature(item):
    return item[:3]


def sequence_pairs(left, right):
    old, new = sorted(left), sorted(right)
    matcher = SequenceMatcher(None, [expression_signature(left[k]) for k in old],
                              [expression_signature(right[k]) for k in new], autojunk=False)
    pairs = []
    for operation, a, b, c, d in matcher.get_opcodes():
        if operation in {"equal","replace"} and b-a == d-c:
            pairs.extend(zip(old[a:b], new[c:d]))
    return pairs


def stable_pairs(left, right, parent_aware):
    buckets = {}
    def key(path, item):
        return (path[:-1] if parent_aware else None, expression_signature(item))
    for path, item in right.items():
        buckets.setdefault(key(path,item),[]).append(path)
    used=set()
    pairs=[]
    for path in sorted(left):
        candidates=buckets.get(key(path,left[path]),[])
        if len(candidates)==1 and candidates[0] not in used:
            pairs.append((path,candidates[0]))
            used.add(candidates[0])
    occupied={a for a,_ in pairs}
    for path in sorted(left.keys() & right.keys()):
        if path not in occupied and path not in used and left[path][0]==right[path][0]:
            pairs.append((path,path))
            used.add(path)
    return pairs


def remap(old, new, pairs):
    left, right=old["roles"],new["roles"]
    alias_left,alias_right=copy(old),copy(new)
    alias_left["roles"]={(i,):left[a] for i,(a,b) in enumerate(pairs)}
    alias_right["roles"]={(i,):right[b] for i,(a,b) in enumerate(pairs)}
    matched_left,matched_right={a for a,b in pairs},{b for a,b in pairs}
    alias_left["roles"].update({(-1,i):left[a] for i,a in enumerate(sorted(left.keys()-matched_left))})
    alias_right["roles"].update({(-2,i):right[b] for i,b in enumerate(sorted(right.keys()-matched_right))})
    return alias_left,alias_right


def run():
    rows=[]
    for case,a,b,feature,gold in PROBES:
        source=lambda text:"def f(x, y, a):\n" + "\n".join(f"    {line}" for line in text.splitlines()) + "\n"
        roles={}
        old,new=(inspect_endpoint(source(txt),"python",roles) for txt in (a,b))
        left,right=old["roles"],new["roles"]
        for method in ("ast_path","sequence","parent_aware","hybrid"):
            times=[]
            for _ in range(15):
                start=perf_counter_ns()
                if method=="ast_path":
                    alias=old,new
                else:
                    pairs=sequence_pairs(left,right) if method=="sequence" else stable_pairs(left,right,method=="parent_aware")
                    alias=remap(old,new,pairs)
                flags,events=relational(*alias)
                times.append((perf_counter_ns()-start)/1e6)
            found=bool(flags[feature])
            rows.append({"case":case,"method":method,"target":feature,"expected":gold,"observed":found,
                         "matches_reference":found==gold,"all_events":len(events),
                         "median_alignment_ms":sorted(times)[len(times)//2]})
    write_table(OUT/"alignment_challenge.csv",rows)


if __name__=="__main__":
    run()
