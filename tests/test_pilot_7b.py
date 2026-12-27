"""The matched pilot must be reproducible without a GPU, network or model."""
from collections import Counter

import pytest

from pilot_7b import CONTROL, OUT, replay, run

pytestmark = pytest.mark.skipif(not (OUT/"summary.json").is_file(),reason="7B pilot not installed")


def test_local_replay(monkeypatch):
    def no_calls(*args, **kwargs):
        pytest.fail("Offline replay attempted inference")
    monkeypatch.setattr(run,"chat",no_calls)
    spec,index,groups,failures,counts,inputs = replay()
    s=run.load(OUT/"summary.json")
    assert s["inputs"]==inputs and len(inputs)==172
    assert len(index)==72 and len({x["paper"] for x in index.values()})==25
    assert len(groups)==18 and sum(len(g) for m,g in groups.items() if m!=CONTROL)==1224
    assert run.fingerprint(groups)==s["digest"]
    assert run.fingerprint(failures)==s["failure_digest"]
    assert Counter(f["stage"] for f in failures)=={"answer":110,"judge":10}
    assert Counter(f["reason"] for f in failures)==s["errors"]
    assert s["errors"]["Extra brackets around IDs"]==40
    assert counts==s["calls"]


def test_paired_scope():
    s=run.load(OUT/"summary.json")
    assert len(s["paired"])==17
    x=s["paired"]["3B five → legacy5"]["token_f1"]
    assert x["n"]==49 and x["papers"]==22 and x["ci95"][0]>0
    assert x["difference"]==pytest.approx(.1229055,abs=1e-6)
    lo,hi=s["paired"]["overlap → rerank"]["token_f1"]["ci95"]
    assert lo<0<hi
    c=s["configurations"]["rerank"]["metrics"]
    assert c["shown_recall"]["n"]==64
    assert c["supported_given_answer"]["n"]==62
    assert c["supported_per_question"]["n"]==72


def test_new_views():
    app=pytest.importorskip("streamlit.testing.v1").AppTest.from_file("dashboard.py").run(timeout=10)
    def clean():
        assert not app.exception and not app.error and not app.warning
    clean()
    app.selectbox[0].select("supported_given_answer").run()
    clean()
    app.button[0].click().run()
    assert app.selectbox[0].value=="3B five → legacy5"
    app.button[0].click().run()
    assert app.selectbox[1].value==CONTROL
    clean()
    app.radio[0].set_value("Overview").run()
    app.button[2].click().run()
    assert app.selectbox[0].value.startswith("dce27c49")
    clean()
    app.radio[0].set_value("Errors").run()
    app.selectbox[0].select("Extra brackets around IDs").run()
    clean()
    app.button[0].click().run()
    assert app.warning and app.code and not app.error and not app.exception
    app.radio[0].set_value("3B archive").run()
    clean()
