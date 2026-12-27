"""Read-only views over the verified 25-paper pilot."""
import gzip
import json
from collections import Counter
from html import escape

import streamlit as st

from dashboard_data import ROOT, METHODS, by_question, request_for
from judge import fingerprint
from pilot_7b import SOURCE, OUT, CONTROL, check
from benchmark import file_digest

NAMES = {**METHODS, "hybrid12":"Hybrid L12 · 3 passages", "hybrid5":"Hybrid L12 · 5 passages",
         "paragraph":"Paragraphs", "overlap":"Paragraphs + overlap", "rerank":"Cross-encoder rerank",
         "bge":"BGE rerank", "tuned":"Tuned L12 rerank", "legacy5":"7B · original prompt",
         "tokens5":"7B · token budget", CONTROL:"3B · original prompt"}
METRICS = {
    "token_f1":("Token F1","Word overlap with the closest human extract. Missing answers score zero."),
    "exact_match":("Exact match","Normalized answers that match a human extract exactly."),
    "shown_recall":("Visible recall","Share of complete marked paragraphs that reached the model, averaged over eligible questions."),
    "recall":("Retrieval recall","Mean share of marked paragraphs retrieved before the prompt limit."),
    "reciprocal_rank":("MRR","Mean reciprocal rank of the first complete marked paragraph."),
    "shown_reciprocal_rank":("Visible MRR","Mean reciprocal rank after clipping to the prompt."),
    "yes_no":("Yes/no accuracy","Correct binary answers. There are only 10 eligible questions."),
    "abstention_accuracy":("Refusal accuracy","Correct refusals on four unanimously unanswerable questions."),
    "answered":("Answer rate","Non-abstaining answers out of all 72 trials, including failures in the denominator."),
    "abstained":("Abstention rate","Explicit refusals out of all trials. A higher rate need not be better."),
    "supported_per_question":("Support per question","Supported answers out of all 72 trials, including failures and refusals in the denominator."),
    "supported_given_answer":("Conditional support","Supported answers among successfully judged non-abstentions. Check the sample size."),
    "judge_coverage":("Judge coverage","Share of non-abstaining answers with a completed judgment."),
    "provided":("Valid output","Share of trials with a valid answer or refusal.")}
VIEWS = ["Overview","Compare","Inspect","Errors","3B archive"]


def read(path):
    return json.loads(path.read_bytes())


@st.cache_data(show_spinner=False)
def cached(stamp):
    s, rows, errors = [read(OUT/f"{name}.json") for name in ("summary","rows","failures")]
    check(s["run_id"] == SOURCE.name and s["digest"] == fingerprint(rows)
          and s["failure_digest"] == fingerprint(errors), "Pilot files do not match")
    check(set(rows)==set(NAMES) and len(s["index"])==72 and all(
        [r["question_id"] for r in group]==list(s["index"]) for group in rows.values()),"Incomplete pilot")
    refs = by_question("references.jsonl","references",set(s["index"]))
    return s,rows,errors,refs


def load():
    return cached(tuple((OUT/f"{name}.json").stat().st_mtime_ns for name in ("summary","rows","failures")))


def markup(s):
    st.markdown(f'<div class="rio">{s}</div>',unsafe_allow_html=True)


def navigate(view, method, qid):
    st.session_state.update(screen=view,pilot_method=method,pilot_qid=qid,ranked=False)


def bars(values):
    parts = []
    previous = None
    for i,(label,value,n) in enumerate(sorted(values,key=lambda v:-v[1]),1):
        if previous!=value:
            place=i
        previous=value
        parts.append(f'<div class="barrow"><span class="place">{place}</span><span>{escape(label)}</span>'
                     f'<div class="track"><div style="width:{value:.4%}"></div></div>'
                     f'<b>{value:.2%}</b><small>n = {n}</small></div>')
    markup('<div class="chart tone0">'+"".join(parts)+'</div>')


def outcome(r):
    if r["error"]:
        return r["error"]["stage"].capitalize()+" failure"
    return "Abstained" if r["scores"]["abstained"] else r["scores"]["faithfulness"]


def downloads():
    with st.expander("Download results and review the study design"):
        st.write("The first 25 papers were selected in manifest order after the original study began. "
                 "The same 72 questions appear in every method. Human answer categories overlap. "
                 "The 31 free-form questions have coverage only. No additional human review was performed.")
        st.caption("The 3B judge checks claims against the visible passages. It can support a wrong answer. "
                   "The human references are used for scoring, never for generation.")
        cols=st.columns(3)
        for col,name in zip(cols,("methods","comparisons","errors")):
            col.download_button(name.title()+" CSV",(OUT/(name+".csv")).read_bytes(),
                                f"rio-{name}.csv","text/csv",width="stretch")
        st.caption(f"Frozen snapshot · {SOURCE.name} · CSV rates are fractions. The 3B control is separate from the 1,224 trials.")


def overview(s,rows):
    st.title("How well did the 7B model answer?")
    config=s["configurations"]
    lead=config["rerank"]["metrics"]
    cards=[]
    for i,(name,key) in enumerate([("Token F1","token_f1"),("Visible recall","shown_recall"),("Support per question","supported_per_question")]):
        stat=lead[key]
        detail=["49 extractive questions","64 questions with evidence","57 of 72 trials · four methods tied"][i]
        cards.append(f'<div class="tile tone{i}"><div class="eyeline"><span class="dot"></span>{name}</div>'
                     f'<strong>{stat["mean"]:.2%}</strong><div class="detail">{detail}</div></div>')
    st.caption("Cross-encoder reranking led on token F1 and visible recall. The F1 gain over overlap alone remains uncertain.")
    markup('<div class="tiles">'+"".join(cards)+'</div>')
    a,b=st.columns([1.8,1],gap="medium")
    with a,st.container(border=True,key="ranking"):
        st.subheader("17 methods ranked")
        metric=st.selectbox("Ranking metric",METRICS.keys(),format_func=lambda k:METRICS[k][0],label_visibility="collapsed")
        st.caption(METRICS[metric][1])
        bars([(NAMES[m],v["metrics"][metric]["mean"],v["metrics"][metric]["n"]) for m,v in config.items() if m!=CONTROL])
    with b:
        with st.container(border=True,key="spotlight"):
            markup('<div class="kicker">MATCHED COMPARISON</div><h3>What changed with 7B?</h3>')
            st.caption("Token F1 on the same 49 questions, with identical BM25 passages and the original prompt.")
            markup('<div class="duo"><span>3B <b>13.07%</b></span><span>→</span><span>7B <b>25.36%</b></span></div>')
            st.write("The 7B model gained 12.29 percentage points. The 95% interval runs from +4.94 to +21.29 points.")
            st.button("Compare models",type="primary",width="stretch",
                      on_click=st.session_state.update,args=({"screen":"Compare","pair":next(iter(s["paired"]))},))
        with st.container(border=True,key="guide"):
            st.subheader("All 1,224 trials")
            counts=Counter(outcome(r) for m,g in rows.items() if m!=CONTROL for r in g)
            parts=[]; labels=[]
            for label,color in zip(["Supported","Partial","Unsupported","Abstained","Answer failure","Judge failure"],
                                   ["#087f70","#9970d0","#bd5b42","#a9b5ca","#d49628","#7a4855"]):
                n=counts[label]
                parts.append(f'<i style="width:{n/1224:.4%};background:{color}"></i>')
                labels.append(f'<div class="legend"><i style="background:{color}"></i>{label}<b>{n}</b></div>')
            markup('<div class="strip">'+"".join(parts)+'</div>'+"".join(labels))
            st.caption("853 of 965 judged answers were supported. This measures evidence support, not correctness.")
            st.button("Review failures",width="stretch",on_click=st.session_state.update,args=({"screen":"Errors"},))
    with st.container(border=True):
        st.subheader("When a supported answer misses the question")
        case=next(r for r in rows["rerank"] if r["question_id"].startswith("dce27c49"))
        st.write("On 14 extractive trials, the reranker’s answer received a Supported label but scored zero token F1. "
                 "For example, the model described corrections as “modifications to the model” without naming the methods.")
        st.button("Inspect the brevity example",on_click=navigate,args=("Inspect","rerank",case["question_id"]))
    downloads()


def compare(s,rows):
    st.title("Which changes helped?")
    pairs=s["paired"]
    def pair_label(pair):
        a,b=pair.split(" → ")
        return NAMES[a]+" → "+NAMES[b]
    pair=st.selectbox("Matched comparison",list(pairs),format_func=pair_label,key="pair")
    a,b=pair.split(" → ")
    st.caption("A and B use the same eligible questions for each metric. Changes and 95% intervals are in percentage points.")
    lines=['<div class="pairline labels"><span>Metric</span><span>A</span><span>B</span><span>B − A</span><span>95% interval</span><span>n</span></div>']
    for k,(label,_) in METRICS.items():
        stat=pairs[pair][k]
        if not stat["n"]:
            continue
        ci=stat["ci95"]
        band=f"{ci[0]*100:+.1f} to {ci[1]*100:+.1f}" if ci else "—"
        strong="clear" if ci and ci[0]*ci[1]>0 else ""
        lines.append(f'<div class="pairline {strong}"><span>{label}</span><span>{stat["left"]:.1%}</span>'
                     f'<span>{stat["right"]:.1%}</span><b>{100*stat["difference"]:+.1f}</b><span>{band}</span><span>{stat["n"]}</span></div>')
    markup('<div class="pairscroll"><div class="pairtable">'+"".join(lines)+'</div></div>')
    st.caption("Bold blue changes have intervals excluding zero before rounding. Exploratory intervals use 2,000 paired resamples of papers, seed 42. No adjustment for multiple comparisons.")
    st.subheader("Compare answers to one question")
    options=list(s["index"])
    def f1(r):
        return r["scores"]["answer_scores"].get("extractive",{}).get("token_f1",0)
    order=sorted(range(72),key=lambda i:-abs(f1(rows[b][i])-f1(rows[a][i])))
    i=st.selectbox("Largest F1 differences first",order,format_func=lambda i:rows[a][i]["question"]+" · "+options[i][:6])
    for col,m in zip(st.columns(2),(a,b)):
        r=rows[m][i]
        with col,st.container(border=True):
            st.caption(NAMES[m]+" · "+outcome(r))
            st.text(r["answer"].get("answer") or r["error"]["message"])
            if "extractive" in r["scores"]["answer_scores"]:
                st.caption(f"Token F1 {f1(r):.2%}")
            st.button("Inspect "+NAMES[m],on_click=navigate,args=("Inspect",m,options[i]))
    downloads()


def inspect(s,rows,errors,refs,response,passages,annotations):
    st.title("Inspect the evidence")
    index=s["index"]
    a,b=st.columns([2,1])
    q=a.selectbox("Question",list(index),key="pilot_qid",format_func=lambda q:index[q]["question"]+" · "+q[:6])
    st.session_state.setdefault("pilot_method","rerank")
    m=b.selectbox("Method",list(NAMES),key="pilot_method",format_func=NAMES.get)
    info=index[q]
    row=rows[m][list(index).index(q)]
    if m==CONTROL:
        _,req=request_for("five",q,row)
    else:
        name=info["file"]+".plan.gz"
        check(file_digest(SOURCE/name)==s["inputs"][name],"Saved plan differs from replay")
        with gzip.open(SOURCE/name) as f:
            req=json.load(f)[info["position"]]["requests"][m]
    check(req["request_id"]==row["request_id"],"Request differs from replay")
    with st.container(border=True,key="response"):
        st.caption(f'Paper {info["paper"]} · {NAMES[m]} · {outcome(row)}')
        st.subheader(info["question"])
        scores=row["scores"]
        response(row,{"recall":scores["retrieval"]["recall"],"shown_recall":scores["visible_retrieval"]["recall"]}
                 if scores["retrieval"] else None)
        if row["error"] and m!=CONTROL:
            failure=next(x for x in errors if x["question"]==q and x["method"]==m)
            with st.expander("Raw generator output"):
                st.code(failure["raw_answer"],language="json",wrap_lines=True)
        claims=(row["judge"] or {}).get("claims",[])
        if claims:
            with st.expander(f"Claim judgments ({len(claims)})"):
                for claim in claims:
                    st.caption(f'{claim.get("source","")} · {claim["verdict"]}')
                    st.text(claim["claim"])
                    if claim.get("quote"):
                        st.text("“"+claim["quote"]+"”")
    a,b=st.columns([1.2,1],gap="medium")
    with a:
        passages(req,row,refs.get(q,[]))
    with b:
        annotations(refs.get(q,[]))


def errors_view(s,errors):
    st.title("Where did scoring fail?")
    st.caption("110 generation failures and 10 incomplete claim extractions across 1,224 trials. Every failed attempt remains in the study.")
    a,b=st.columns([1,1],gap="medium")
    with a,st.container(border=True,key="guide"):
        st.subheader("Failure reasons")
        for name,n in s["errors"].items():
            markup(f'<div class="legend">{escape(name)}<b>{n}</b></div>')
        st.write("In 40 of 91 rejected ID lists, removing the outer brackets would match the supplied IDs. No scores were changed.")
        st.caption("Invalid answers score zero where eligible. Judge failures retain answer scores and are excluded from conditional support.")
    with b,st.container(border=True,key="spotlight"):
        st.subheader("Inspect a failed trial")
        cause=st.selectbox("Reason",["All reasons",*s["errors"]])
        filtered=[f for f in errors if cause=="All reasons" or f["reason"]==cause]
        method=st.selectbox("Method",["All methods",*dict.fromkeys(f["method"] for f in filtered)],format_func=lambda m:NAMES.get(m,m))
        filtered=[f for f in filtered if method=="All methods" or f["method"]==method]
        i=st.selectbox(f"Trial ({len(filtered)} matches)",range(len(filtered)),
                       format_func=lambda i:NAMES[filtered[i]["method"]]+" · "+filtered[i]["question"][:8])
        f=filtered[i]
        st.text(s["index"][f["question"]]["question"])
        st.caption(f["message"])
        st.button("Inspect response and passages",type="primary",on_click=navigate,args=("Inspect",f["method"],f["question"]))
    st.subheader("Failures by method")
    data=[]
    for m,c in s["configurations"].items():
        if m!=CONTROL:
            data.append({"Method":NAMES[m],"Answer failures":c["failures"].get("answer",0),
                         "Judge failures":c["failures"].get("judge",0),"Abstentions":c["abstentions"]})
    st.dataframe(sorted(data,key=lambda r:-r["Answer failures"]),hide_index=True,width="stretch",height="content")
    downloads()


def display(response,passages,annotations):
    screen=st.radio("Analysis",VIEWS,horizontal=True,key="screen",width="stretch",
                                 label_visibility="collapsed")
    if screen=="3B archive":
        return False
    s,rows,errors,refs=load()
    markup('<div class="mast"><div class="brand"><span class="mark"><i></i><i></i><i></i></span>'
           'Rio <span>Scientific QA</span></div><div class="run"><b>●</b> Qwen2.5 7B pilot · 25 papers · 72 questions · 17 methods</div></div>')
    if screen=="Compare":
        compare(s,rows)
    elif screen=="Inspect":
        inspect(s,rows,errors,refs,response,passages,annotations)
    elif screen=="Errors":
        errors_view(s,errors)
    else:
        overview(s,rows)
    return True
