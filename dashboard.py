"""Show the saved QASPER comparison, paired questions and original passages.

Run with Streamlit. The only inputs are checkpoint files and local UI assets.
Changing a selection only changes the view of those saved results.
"""

from html import escape

import streamlit as st

from benchmark import MAPPED_STATUSES, reference_answer
from dashboard_data import (
    COST, FINANCE, METHODS, ROOT, RUN, SICK, agreement, load_results, request_for,
)

VIEWS = ["Overview", "Compare methods", "Inspect a question"]
RANKS = {
    "Evidence found": ("recall", "Average share of human-marked paragraphs retrieved before the prompt limit."),
    "Evidence shown": ("shown_recall", "Only complete marked paragraphs that fit in the model’s prompt count."),
    "Answer quality": ("token_f1", "Token F1 measures word overlap with human extracts. Missing answers score zero."),
    "Faithfulness": ("supported_given_answer", "Share of judged, substantive answers fully supported by the supplied text."),
}
CASES = {
    FINANCE: ("hybrid", "Finance embeddings", "Hybrid shows word2vec in passage 2. Passage 1 calls BLSTM a finance-specific embedding model, explaining the competing answer."),
    COST: ("dense", "Evaluation metrics", "Dense L6 cites the cost measure in passage 1 and omits accuracy, which appears in passage 2. The reference covers only accuracy."),
    SICK: ("dense", "SICK dataset", "Passage 3 names SICK explicitly. It starts partway through the marked paragraph, so the full-paragraph score is zero."),
}


def html(markup):
    """Render locally composed markup. Escape paper and model text at the boundary."""
    st.markdown(f'<div class="rio">{markup}</div>', unsafe_allow_html=True)


def inspect_case(qid, method):
    """Open a real question from a shortcut, preserving the chosen method."""
    st.session_state.update(view=VIEWS[2], question=qid, method=method, ranked=False)


def header():
    """Show the checkpoint and persistent native navigation controls."""
    html(f"""<div class="mast"><div class="brand"><span class="mark"><i></i><i></i><i></i></span>
    Rio <span>Scientific QA</span></div><div class="run"><b>●</b> Saved run <code>{RUN.name}</code></div></div>""")
    st.session_state.setdefault("view", VIEWS[0])
    with st.container(key="nav", horizontal=True):
        for name in VIEWS:
            active = st.session_state.view == name
            st.button(name, type="primary" if active else "secondary",
                      on_click=st.session_state.update, args=({"view": name},))


def heading(title, subtitle):
    """Keep the scope of the displayed results next to the title."""
    html(f'<div class="intro"><h1>{title}</h1><p>{subtitle}</p></div>')


def validation():
    """Explain why strong conditional support does not establish judge reliability."""
    group = agreement()
    if not group:
        st.info("Human comparison unavailable. Restore the Step 6 individual comparison.json to see agreement.")
        return
    first, last = group["original"], group["revised"]
    st.markdown(f'**Judge agreement with your labels**  \n'
                f'Original validation {first["matches"]}/{first["n"]} ({first["agreement"]:.1%}, '
                f'κ = {first["kappa"]:.3f}). Revised judge {last["matches"]}/{last["n"]} on '
                'those same cases. No human Partial or Unsupported examples were present. '
                'This retest cannot establish performance on new answers.')


def highlights(data):
    """Summarize each leading method without merging the two sample sizes."""
    cards = []
    for index, label in enumerate(list(RANKS)[:3]):
        metric = RANKS[label][0]
        _, method, value, count = next(data.ranking(metric))
        note = ["retrieved", "in prompt", "token F1"][index]
        cards.append(f'<div class="tile tone{index}"><div class="eyeline"><span class="dot"></span>'
                     f'Best {label.lower()}</div><strong>{value:.2%}</strong><span class="measure">{note}</span>'
                     f'<div class="detail">{METHODS[method]} <small>· n = {count}</small></div></div>')
    html('<div class="tiles">' + "".join(cards) + "</div>")


def leaderboard(data):
    """Rank settings with visible denominators and a common percentage scale."""
    with st.container(border=True, key="ranking"):
        st.subheader("Method rankings")
        label = st.radio("Rank by", list(RANKS), horizontal=True, label_visibility="collapsed")
        metric, note = RANKS[label]
        html(f'<div class="hint">{note}</div>')
        bars = []
        for place, method, value, n in data.ranking(metric):
            bars.append(f'<div class="barrow"><span class="place">{place}</span>'
                        f'<span>{METHODS[method]}</span><div class="track">'
                        f'<div style="width:{value:.4%}"></div></div>'
                        f'<b>{value:.2%}</b><small>n = {n}</small></div>')
        html(f'<div class="chart tone{list(RANKS).index(label)}">' + "".join(bars) + "</div>")
        if label == "Faithfulness":
            st.write("230 of 231 judged answers were supported. Seven methods tie for first. "
                     "Only 235 of 576 attempts produced substantive answers, and four lacked judgments.")
            validation()
        elif label == "Answer quality":
            st.caption("Pilot only · 49 extractive questions out of 72. All 80 yes/no attempts abstained.")
        else:
            st.caption("389 of 438 questions had usable text evidence. Higher is better.")


def overview(data):
    """Link a headline result directly to a question that explains it."""
    heading("Benchmark overview", "QASPER held-out set &nbsp;·&nbsp; 8 methods &nbsp;·&nbsp; Retrieval on 125 papers &nbsp;·&nbsp; Answer pilot on 25 papers")
    highlights(data)
    main, aside = st.columns([2, 1], gap="medium")
    with main:
        leaderboard(data)
    with aside:
        with st.container(border=True, key="spotlight"):
            html('<div class="kicker">QUESTION SPOTLIGHT</div><h3>What fit in the prompt?</h3>')
            st.write("BM25 found the evidence at rank 5. The prompt cut it off. Dense L12 put it first.")
            html(f'<div class="quote">{escape(data.questions[FINANCE])}</div>')
            st.button("Inspect this question", icon=":material/arrow_forward:", type="primary",
                      width="stretch", on_click=inspect_case, args=(FINANCE, "five"))
        with st.container(border=True, key="guide"):
            st.subheader("Choosing a method")
            st.markdown("**BM25 with 5 passages** found the most marked evidence before clipping. "
                        "All 438 prompts were clipped.")
            st.markdown("**Dense L12** kept the most evidence in the prompt. Its lead in pilot answer quality remains uncertain.")
    with st.expander("How often did answers and evidence disagree?"):
        count, missed, matched = data.mismatches()
        st.write(f"Among {count} substantive responses with both scores, {len(missed)} had visible evidence "
                 f"but zero token overlap. Another {len(matched)} matched exactly without a complete marked "
                 "paragraph. Both matches were for the same question.")
        for qid, (method, title, note) in CASES.items():
            st.button(title, on_click=inspect_case, args=(qid, method))
            st.write(note)
    with st.expander("Scoring, missing results and judge agreement"):
        st.write("Retrieval uses the best matching human reference with usable evidence. "
                 "The pilot covers the first 25 papers in manifest order. It contains 327 abstentions, "
                 "14 failed answers and 235 substantive answers. Two refusals labeled Supported are "
                 "excluded from the substantive count. Generator and judge both use Qwen2.5 3B.")
        validation()


def comparison_table(data, left, right):
    """Compare marginal rates and avoid subtracting support on unequal samples."""
    lines = ['<div class="scoreline labels"><span>Metric</span><span>A</span><span>B</span><span>B − A</span></div>']
    for key, label in [("recall", "Evidence found"), ("shown_recall", "Evidence shown"),
                       ("reciprocal_rank", "Reciprocal rank"), ("token_f1", "Token F1"),
                       ("exact_match", "Exact match"), ("yes_no", "Yes/no accuracy"),
                       ("abstention_accuracy", "Correct refusal"), ("answered", "Answer rate"),
                       ("supported_given_answer", "Supported if judged"),
                       ("supported_per_question", "Supported per question")]:
        a, na = data.score(left, key)
        b, nb = data.score(right, key)
        delta = "—" if key == "supported_given_answer" else f"{100*(b-a):+.2f} pp"
        lines.append(f'<div class="scoreline"><span>{label}</span><b>{a:.2%}<small>n = {na}</small></b>'
                     f'<b>{b:.2%}<small>n = {nb}</small></b><span>{delta}</span></div>')
    html('<div class="scores">' + "".join(lines) + "</div>")


def compare(data):
    """Let the reader follow any pair into the same saved question."""
    heading("Compare methods", "Retrieval uses the full held-out set. Answers and judgments use the 25-paper pilot.")
    a, b = st.columns(2)
    left = a.selectbox("Method A", list(METHODS), index=7, format_func=METHODS.get)
    choices = [m for m in METHODS if m != left]
    right = b.selectbox("Method B", choices, index=choices.index("dense12") if "dense12" in choices else 0,
                        format_func=METHODS.get)
    table, examples = st.columns([1.8, 1], gap="medium")
    with table:
        comparison_table(data, left, right)
        st.caption("pp = percentage points. Judged answers can differ between methods. "
                   "Differences are descriptive when several settings change.")
        with st.expander("What do these scores mean?"):
            st.write("Evidence found counts whole marked paragraphs, and evidence shown repeats that check "
                     "after clipping. Reciprocal rank gives 1 for the first hit, ½ for second, 0 for none.")
            st.write("Token F1 measures word overlap. Exact match requires the same normalized extract. "
                     "Correct refusal counts abstentions on unanswerable questions. Answer rate excludes failures "
                     "and refusals. Support uses either judged answers or every pilot question as its denominator.")
    with examples:
        with st.container(border=True, key="differences"):
            st.subheader("Behind the scores")
            changed = data.differences(left, right)
            if changed:
                st.caption(f"{len(changed)} pilot questions differ in evidence found or shown.")
                qid = st.selectbox("Choose a question", changed, format_func=lambda q: data.questions[q]+" · "+q[:6])
                html(f'<b>{escape(data.questions[qid])}</b>')
                for name, method in [("A", left), ("B", right)]:
                    scores = data.retrieval["per_question"][method][qid]
                    st.write(f'{name} · {scores["recall"]:.1%} found · {scores["shown_recall"]:.1%} shown')
                    st.button(f"Inspect method {name}", width="stretch", on_click=inspect_case, args=(qid, method))
            else:
                st.info("No differences in pilot evidence recall for this pair. Try another method.")
        with st.container(border=True, key="agreement"):
            validation()


def response(row, scores):
    """Distinguish missing responses, refusals, judge failures and unscored questions."""
    found = (f'{scores["recall"]:.1%} found &nbsp;·&nbsp; {scores["shown_recall"]:.1%} shown'
             if scores else "No usable text evidence for recall")
    html(f'<div class="kicker">{found}</div>')
    if row is None:
        st.info("Retrieval only. This question was outside the answer pilot. The planned prompt is saved.")
        return
    if row["error"]:
        st.warning(f'{row["error"]["stage"].capitalize()} failed. {row["error"]["message"]}')
    answer = row["answer"]
    if answer:
        label = row["scores"]["faithfulness"] or "Unscored"
        kind = "Abstained" if answer["abstained"] else "Generated answer"
        f1 = row["scores"]["answer_scores"].get("extractive", {}).get("token_f1")
        detail = f" · Token F1 {f1:.1%}" if f1 is not None else " · No extractive reference"
        html(f'<div class="answer"><b>{kind}</b><p>{escape(answer["answer"])}</p>'
             f'<small>Judge · {escape(label)}{detail}</small></div>')
        if answer["abstained"] and label == "Supported":
            st.caption("This refusal is excluded from support rates despite the judge’s label.")


def passages(request, row, refs):
    """Show the exact prompt by default and flag omitted or shortened ranked text."""
    shown = {c["chunk_id"]: c["text"] for c in request["shown"]}
    cited = row["answer"].get("cited_ids", []) if row and row["answer"] else []
    marked = {e["paragraph_id"] for ref in refs for e in ref["evidence"]
              if e["status"] in MAPPED_STATUSES}
    st.subheader("Retrieved passages")
    ranked = st.toggle("Show full ranking before clipping", key="ranked")
    st.caption(f'{len(shown)} of {len(request["ranked"])} passages in prompt · '
               + ("Prompt clipped" if request["truncated"] else "All text fits"))
    for chunk in request["ranked" if ranked else "shown"]:
        cid = chunk["chunk_id"]
        spans = {s["paragraph_id"] for s in chunk["spans"]}
        tags = [f'Rank {chunk["rank"]}', cid.split(":")[-1]]
        if cid in cited:
            tags.append("Cited")
        if spans & marked:
            tags.append("Overlaps marked text")
        if cid not in shown:
            tags.append("Omitted from prompt")
        elif ranked and shown[cid] != chunk["text"]:
            tags.append("Partly shown")
        html(f'<div class="passage"><b>{escape(" · ".join(tags))}</b>'
             f'<p>{escape(chunk["text"])}</p></div>')


def annotations(refs):
    """Display each annotator’s answer and evidence, including unmapped evidence."""
    st.subheader("Human-marked evidence")
    if not refs:
        st.info("No human labels available here. Check data/benchmark/references.jsonl.")
    for index, ref in enumerate(refs, 1):
        with st.container(border=True, key=f"annotation{index}"):
            st.caption(f'Human answer {index} · {ref["answer_type"].replace("_", " ")}')
            html(f'<b>{escape(reference_answer(ref) or "No answer text")}</b>')
            if not ref["evidence"]:
                st.caption("No evidence marked for this answer.")
            for item in ref["evidence"]:
                label = item.get("paragraph_id") or item["status"].replace("_", " ")
                html(f'<div class="annotation"><small>{escape(label)}</small>'
                     f'<p>{escape(item["text"])}</p></div>')


def inspect(data):
    """Select any held-out question, keeping answers local to the completed pilot."""
    heading("Inspect a question", "Search all 438 questions. The first 72 belong to the answer pilot.")
    qids = list(data.pilot["membership"])
    qids.extend(sorted(data.questions.keys() - data.pilot["membership"].keys()))
    a, b = st.columns([2, 1])
    st.session_state.setdefault("question", FINANCE)
    st.session_state.setdefault("method", "hybrid")
    qid = a.selectbox("Question", qids, key="question",
                      format_func=lambda q: data.questions[q] + " · " + q[:7])
    method = b.selectbox("Method", list(METHODS), key="method", format_func=METHODS.get)
    row = data.rows[method].get(qid)
    paper, request = request_for(method, qid, row)
    refs = data.references.get(qid, [])
    with st.container(border=True, key="response"):
        st.caption(f"Paper {paper} · {qid[:10]} · {METHODS[method]}")
        html(f'<h3>{escape(data.questions[qid])}</h3>')
        response(row, data.retrieval["per_question"][method][qid])
        if qid in CASES and method == CASES[qid][0]:
            st.caption(CASES[qid][2])
    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        passages(request, row, refs)
    with right:
        annotations(refs)


def main():
    """Load the named checkpoint, or explain how to restore it without inference."""
    st.set_page_config(page_title="Rio · Scientific QA", page_icon="📖", layout="wide")
    st.html(ROOT / "dashboard.css")
    try:
        import pilot_ui
        if pilot_ui.display(response, passages, annotations):
            return
        data = load_results()
        header()
        views = dict(zip(VIEWS, (overview, compare, inspect)))
        views[st.session_state.view](data)
    except FileNotFoundError as error:
        st.warning(f"Missing saved file. Restore {error.filename} from the local "
                   "Step 7 checkpoint or benchmark folder, then refresh. No model is needed.")
    except (ValueError, KeyError) as error:
        st.error(f"Cannot display this saved result. Check the matching benchmark and pilot files. {error}")


if __name__ == "__main__":
    main()
