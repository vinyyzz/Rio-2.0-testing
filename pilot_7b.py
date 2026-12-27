"""Reproduce the first 25 papers from saved Colab calls only. No model access."""
import csv
import json
from collections import Counter
from itertools import groupby, islice

import colab_run as run
from dashboard_data import ROOT, load_results, request_for
from paired import compare, describe, metrics

SOURCE = ROOT / "runs/step7/qwen7b-87fdad1080acab"
OUT = SOURCE / "interim/first-25-papers"
CONTROL = "3B five"
PAIRS = [(CONTROL, "legacy5"), *run.CONTRASTS]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def reason(row, raw):
    """Classify rejected output without modifying or rescoring it."""
    error = row["error"]
    if error["stage"] == "judge":
        return "Incomplete claim extraction"
    if "outside" in error["message"]:
        ids = json.loads(raw)["cited_ids"]
        if all(i.removeprefix("[").removesuffix("]") in row["shown_ids"] for i in ids):
            return "Extra brackets around IDs"
        return "Unrecognized citation IDs"
    if "empty citation" in error["message"]:
        return "Missing citation"
    return "Incomplete generation"


def replay(root=SOURCE):
    spec = run.load(root / "protocol.json")
    progress = run.load(root / "progress.json")
    key = run.fingerprint({k:v for k,v in spec.items() if k != "id"})
    check(root.name == spec["id"] == progress["run_id"] == "qwen7b-"+key[:14], "Protocol mismatch")
    check(progress["questions"] >= 72 and progress["rows"] == progress["questions"]*17, "Incomplete checkpoint")
    check(spec["manifest"] == run.DATA_HASH == run.benchmark.file_digest(run.SNAPSHOT/"manifest.json"), "Benchmark changed")
    check(spec["settings"] == run.SETTINGS and spec["pairs"] == list(map(list,run.CONTRASTS)), "Methods changed")
    for filename, digest in spec["source"].items():
        check(run.benchmark.file_digest(ROOT/filename) == digest, f"Source changed: {filename}")
    manifest, questions, _, papers = run.dataset()
    gold = run.frozen_rows(run.SNAPSHOT, manifest, "references.jsonl", "question_id")
    original = load_results()
    groups = {m:[] for m in run.SETTINGS}
    index, failures, inputs = {}, [], {}
    counts = Counter()
    def read(name):
        path = root/name
        inputs[name] = run.benchmark.file_digest(path)
        return run.get(path)

    for i, (pid, batch) in enumerate(islice(groupby(questions,lambda q:q["paper_id"]),25),1):
        name = f"paper-{i:03}"
        plans = read(name+".plan.gz")
        for j,(q,plan) in enumerate(zip(batch,plans,strict=True)):
            qid = q["question_id"]
            label = f"{name}-{j:03}"
            check(all(plan[k]==v for k,v in q.items()) and list(plan["requests"])==list(groups),label)
            check(qid not in index, "Duplicate question")
            index[qid] = dict(paper=pid, file=name, position=j, question=q["question"])
            old = request_for("five",qid,original.rows["five"][qid])[1]
            new = plan["requests"]["legacy5"]
            for field in ("shown","ranked"):
                check([(c["chunk_id"],c["text"]) for c in old[field]] ==
                      [(c["chunk_id"],c["text"]) for c in new[field]], f"Control passages differ: {qid}")
            saved = read(label+".rows.gz")
            calls = label+".calls.gz"
            worker = run.Batch(root/calls,spec,None,workers=2,offline=True)
            inputs[calls] = run.benchmark.file_digest(root/calls)
            rows = worker.run([plan],gold,papers)
            check(rows == saved and len(rows)==17, "Replay mismatch "+label)
            counts.update(r["stage"] for r in worker.cache.values())
            for row in rows:
                method = row["config"]
                groups[method].append(row)
                if row["error"]:
                    reply = worker.cache.get(row["request_id"],{}).get("reply",{}).get("text","")
                    failures.append(dict(paper=pid,question=qid,method=method,**row["error"],
                                         reason=reason(row,reply),raw_answer=reply))
    check(len(index)==72 and set(index)==set(original.pilot["membership"]), "Pilot IDs differ")
    groups[CONTROL] = [original.rows["five"][qid] for qid in index]
    for name in ("protocol.json","progress.json","training.json"):
        inputs[name] = run.benchmark.file_digest(root/name)
    return spec,index,groups,failures,counts,inputs


def export_csv(path, records):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def build():
    spec,index,groups,failures,counts,inputs = replay()
    papers = {q:v["paper"] for q,v in index.items()}
    scores = {m:{r["question_id"]:metrics(r) for r in rows} for m,rows in groups.items()}
    config = {m:describe(rows,5 if m==CONTROL else run.SETTINGS[m]["k"]) for m,rows in groups.items()}
    pairs = {a+" → "+b:compare(scores[a],scores[b],papers,spec["bootstrap"]) for a,b in PAIRS}
    summary = dict(run_id=spec["id"],papers=25,questions=72,rows=1224,configurations=config,
                   paired=pairs,calls=counts,bootstrap=spec["bootstrap"],index=index,
                   inputs=inputs, digest=run.fingerprint(groups),errors=Counter(f["reason"] for f in failures),
                   failure_digest=run.fingerprint(failures))
    OUT.mkdir(parents=True,exist_ok=True)
    for name, data in (("rows",groups),("summary",summary),("failures",failures)):
        run.write_json(OUT/(name+".json"),data)
    export_csv(OUT/"methods.csv",[dict(method=m,**{k+s:v[t] for k,v in c["metrics"].items()
                    for s,t in [("","mean"),("_n","n")]},answer_failures=c["failures"].get("answer",0),
                    judge_failures=c["failures"].get("judge",0)) for m,c in config.items()])
    export_csv(OUT/"comparisons.csv",[dict(pair=p,metric=k,**{x:v[x] for x in ("n","papers","left","right","difference")},
                   low=(v["ci95"] or [None,None])[0],high=(v["ci95"] or [None,None])[1])
                   for p,stats in pairs.items() for k,v in stats.items()])
    export_csv(OUT/"errors.csv",[{k:v for k,v in f.items() if k!="raw_answer"} for f in failures])
    print(OUT,counts,summary["errors"])


if __name__=="__main__":
    build()
