"""Check the read-only dashboard against the real saved Step 7 checkpoint."""

import pytest

from dashboard_data import COST, FINANCE, RUN, SICK, agreement, load_results, request_for


@pytest.fixture(scope="module")
def results():
    """Keep the optional saved-run checks separate from small evaluator tests."""
    if not (RUN / "interim/first-25-papers/summary.json").exists():
        pytest.skip("Step 7 pilot unavailable")
    return load_results()


def test_separate_samples_and_ties(results):
    """Retrieval, extractive F1 and support use different samples."""
    assert len(results.questions) == 438
    assert len(results.pilot["membership"]) == 72
    assert next(results.ranking("recall"))[1::2] == ("five", 389)
    assert next(results.ranking("shown_recall"))[1::2] == ("dense12", 389)
    assert next(results.ranking("token_f1"))[1::2] == ("dense12", 49)
    support = list(results.ranking("supported_given_answer"))
    assert [r[0] for r in support] == [1] * 7 + [8]
    assert sum(n for _, _, _, n in support) == 231


def test_visible_mismatches(results):
    """Verify both directions against the inspected passages."""
    assert results.mismatches() == (
        195, [("dense", COST), ("hybrid", FINANCE)], [("dense", SICK), ("dense12", SICK)]
    )
    assert FINANCE in results.differences("five", "dense12")
    assert "SICK" in request_for("dense", SICK)[1]["shown"][2]["text"]
    request = request_for("five", FINANCE)[1]
    assert "word2vec" in request["ranked"][4]["text"]
    assert len(request["shown"]) == 4


def test_answer_prompt_links(results):
    """Check each saved prompt against the associated answer row."""
    for method, group in results.rows.items():
        for qid, row in group.items():
            paper, request = request_for(method, qid, row)
            assert paper == row["paper_id"]
            assert row["shown_ids"] == [c["chunk_id"] for c in request["shown"]]


def test_missing_labels_and_run(tmp_path):
    """A missing report must never become an invented agreement score."""
    assert agreement(tmp_path) is None
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path)


def test_dashboard_flow(results):
    """Exercise all three views and the before-clipping toggle without a model."""
    app = pytest.importorskip("streamlit.testing.v1").AppTest.from_file("dashboard.py")
    app.session_state["screen"] = "3B archive"
    app.run(timeout=10)
    assert not app.exception
    app.button[1].click().run()
    assert not app.exception
    assert app.selectbox[0].value == "five"
    assert app.selectbox[1].value == "dense12"
    app.button[3].click().run()
    assert not app.exception and app.selectbox[0].value == FINANCE
    assert app.selectbox[1].value == "five"
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert any("Omitted from prompt" in item.value for item in app.markdown)


def test_ranking_controls_and_retrieval_only(results):
    """Check the spotlight shortcut, other rankings and an out-of-pilot item."""
    app = pytest.importorskip("streamlit.testing.v1").AppTest.from_file("dashboard.py")
    app.session_state["screen"] = "3B archive"
    app.run(timeout=10)
    for option in ("Evidence shown", "Answer quality", "Faithfulness"):
        app.radio[1].set_value(option).run()
        assert not app.exception
    app.button[3].click().run()
    assert app.selectbox[0].value == FINANCE and not app.warning
    app.selectbox[1].select("hybrid").run()
    assert not app.exception and app.selectbox[1].value == "hybrid"
    other = next(q for q in results.questions if q not in results.pilot["membership"])
    app.selectbox[0].select(other).run()
    assert not app.exception and "Retrieval only" in app.info[0].value


def test_dashboard_missing_files(results, monkeypatch, tmp_path):
    """Check that missing private labels and a missing run render useful messages."""
    import dashboard_data
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(dashboard_data, "agreement", lambda: None)
    app = app_test.from_file("dashboard.py")
    app.session_state["screen"] = "3B archive"
    app.run(timeout=10)
    assert not app.exception and any("comparison unavailable" in x.value for x in app.info)
    monkeypatch.setattr(dashboard_data, "load_results", lambda: load_results(tmp_path))
    app = app_test.from_file("dashboard.py")
    app.session_state["screen"] = "3B archive"
    app.run(timeout=10)
    assert not app.exception and "Missing saved file" in app.warning[0].value
