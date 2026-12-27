"""Verify Colab packaging, isolated retrieval, recovery and aggregation with no GPU calls.

Model replies in this file are test doubles. They are never used for reporting.
"""
import json
from pathlib import Path
from collections import Counter

import pytest

from benchmark import DATA_DIR
import colab_run as run
from colab_search import paragraph_chunks, SETTINGS, CONTRASTS
from judge import load

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "runs/step7/held-1b8aebae693a"


class ToyTokenizer:
    """Simplify token counts for deterministic boundary checks."""
    def apply_chat_template(self, messages, **kwargs):
        """Count characters to force a partial chunk."""
        return list("".join(m["content"] for m in messages))


@pytest.fixture
def example():
    """Load a development-only row with its actual source offsets."""
    if not (ORIGINAL / "demo.json").exists():
        pytest.skip("Local development plan unavailable.")
    manifest, _, q, papers = run.dataset()
    refs = run.frozen_rows(run.SNAPSHOT, manifest, "references.jsonl", "question_id")
    demo = load(ORIGINAL / "demo.json")
    return q, papers, refs, demo["requests"]["five"]["ranked"]


def test_control_groups():
    """Every named comparison must change exactly one configuration field."""
    assert len(SETTINGS) == 17
    for a, b in CONTRASTS:
        left, right = SETTINGS[a], SETTINGS[b]
        assert sum(left.get(k) != right.get(k) for k in left.keys() | right.keys()) == 1


def test_visible_text_offsets(example):
    """Clip at a word boundary and verify all text, including overlapping paragraphs."""
    q, papers, gold, ranking = example
    p = papers[q["paper_id"]]
    groups = {m: ranking[:cfg["k"]] for m, cfg in SETTINGS.items()}
    groups["overlap"] = paragraph_chunks(p, 40)[:5]
    plan = run.make_plan(q, groups, ToyTokenizer())
    assert plan["requests"]["five"]["truncated"]
    assert plan["requests"]["five"]["tokens"] <= run.TOKEN_CAP
    assert plan["requests"]["legacy5"]["shown"] == run.visible(q["question"], ranking)
    for m in SETTINGS:
        run.score(plan, m, p, gold[q["question_id"]]["references"], {}, None)


def test_resume_and_replay(example, tmp_path, monkeypatch):
    """Interrupt between answer and judging. A resume must never repeat the answers."""
    q, papers, refs, ranking = example
    cfg = {"id": "test-only", "judge": load(ROOT/"runs/step7/protocol.json")["judge"],
           "weights": {run.GENERATOR: "test", run.JUDGE: "test"},
           "bootstrap": {"iterations": 20, "seed": 42}}
    plans = [run.make_plan(q, {n: ranking[:v["k"]] for n,v in SETTINGS.items()}, ToyTokenizer())]
    calls, stop = Counter(), [True]
    def fake(data, digest):
        """Supply explicitly synthetic replies, including the individual verification."""
        calls[data["model"]] += 1
        if data["model"] == run.GENERATOR:
            assert "annotation_id" not in str(data["messages"])
            reply = {"answer": "GloVe", "abstained": False, "cited_ids": [ranking[0]["chunk_id"]]}
        elif stop[0]:
            raise RuntimeError("simulated session interruption")
        elif "claims" in data["format"]["properties"]:
            reply = {"claims": [{"claim": "GloVe", "source": "P1S1", "verdict": "Supported"}]}
        else:
            reply = {"C1": "Supported"}
        return {"done": True, "done_reason": "stop", "text": json.dumps(reply),
                "timings": {"input_tokens": 10}}
    monkeypatch.setattr(run, "chat", fake)
    monkeypatch.setattr(run, "token_count", lambda *args: 200)
    args = (tmp_path,"test",plans,papers,refs,cfg,ToyTokenizer(),2)
    with pytest.raises(RuntimeError, match="simulated"):
        run.run_batch(*args)
    n = calls[run.GENERATOR]
    stop[0] = False
    rows, cache = run.run_batch(*args)
    assert calls[run.GENERATOR] == n < len(SETTINGS)
    assert len(rows) == len(SETTINGS) and all(r["judge"] for r in rows)
    before = calls.copy()
    assert rows == run.run_batch(*args)[0] and before == calls
    run.report(tmp_path, cfg, [q], {r["config"]: [r] for r in rows})
    assert load(tmp_path/"complete.json")["rows"] == len(SETTINGS)
    assert len(load(tmp_path/"summary.json")["paired"]) == len(CONTRASTS)
    with pytest.raises(ValueError):
        run.report(tmp_path, cfg, [q], {r["config"]: [] for r in rows})
    assert list(tmp_path.glob("*.partial")) == []


def test_notebook_contains_only_approved_files():
    """Check source identity and guard against inclusion of private label exports."""
    from build_colab import FILES, NOTEBOOK
    notebook = load(NOTEBOOK)
    included = []
    for cell in notebook["cells"]:
        src = "".join(cell["source"])
        if src.startswith("%%writefile"):
            name, _, content = src.partition("\n")
            filename = name.split()[1]
            included.append(filename)
            if filename.endswith(".py"):
                assert content == (ROOT / filename).read_text()
        elif cell["cell_type"] == "code":
            compile(src, "notebook", "exec")
    assert included == FILES + ["judge_spec.json"]
    assert "/Users/" not in NOTEBOOK.read_text()
