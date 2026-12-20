import json,re,statistics,sys
from pathlib import Path
rows=sorted([json.loads(x) for x in Path(sys.argv[1] if len(sys.argv)>1 else "live100.jsonl").read_text(encoding="utf8").splitlines()],key=lambda x:x["id"])
for r in rows:
    a=r.get("answer") or "缺失"
    first=a.strip().splitlines()[0]
    names=set({"湿垃圾":"厨余垃圾","干垃圾":"其他垃圾"}.get(x,x) for x in re.findall("湿垃圾|干垃圾|其他垃圾|厨余垃圾|可回收物|有害垃圾",first))
    docs=[list(t["结果"]) for t in r.get("trace",[]) if t["工具"]=="search" and isinstance(t["结果"],dict)]
    ids=set(sum(docs,[]))
    refs=set(re.findall(r"T\d+-\d+|P\d+",a))
    r.update(correct=names=={r["label"]},search=bool(docs),hit=bool(docs and r["gold"] in docs[0]),cite=bool(refs) and refs<=ids,refs=sorted(refs))
    if not r["correct"]:print(r["id"],r["label"],a[:75])
print(len(rows),{k:sum(r[k] for r in rows) for k in ["correct","search","hit","cite"]})
print("absent", [r["id"] for r in rows if not r["search"]])
print("badcite",[r["id"] for r in rows if not r["cite"]])
print("time",statistics.mean(r["seconds"] for r in rows),sorted(r["seconds"] for r in rows)[int(len(rows)*.95+.999)-1])
m=sum([r["usage"] for r in rows],[])
print(len(m),[sum(x[k] for x in m) for k in ["prompt_tokens","completion_tokens","total_tokens","prompt_cache_hit_tokens"]])
