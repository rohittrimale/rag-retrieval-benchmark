import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from api import app
from dataset import normalize
from retrieval import collect, demo, evaluate, metrics, build


def test_raw_direction():
    for name, rows in demo().items():
        assert [r["id"] for r in rows] == [0, 1, 2]
        assert [r["score"] for r in rows] == pytest.approx([1, .6, 0])
        distance = name == "USearch"
        assert [r["raw"] for r in rows] == pytest.approx([0, .4, 1] if distance else [1, .6, 0])
        assert [r["id"] for r in rows if r["raw"] >= .7] == ([2] if distance else [0])
        assert [r["id"] for r in rows if r["score"] >= .7] == [0]


def test_native_order():
    x = normalize([[1, 0], [.6, .8], [0, 1]])
    for name in ["FAISS", "USearch"]:
        assert list(build(name, x)(x[0])[0]) == [0, 1, 2]


def test_offline():
    rankings = collect()
    orders = [[[r["id"] for r in rows] for rows in engine] for engine in rankings.values()]
    assert orders[0] == orders[1] == orders[2]
    summary = evaluate(rankings)["summary"]
    assert [r["recall"] for r in summary[-3:]] == pytest.approx([2/3, 1/6, 1/3])
    assert all(r["precision"] == pytest.approx(1/3) for r in summary if r["mode"] == "aware")


def test_metrics():
    assert metrics([4, 2], {2}, 3)["ndcg"] == pytest.approx(.63092975)
    assert metrics([], {2}, 3)["precision"] == 0
    assert metrics([2], {2}, 3)["precision"] == 1/3
    with pytest.raises(ValueError):
        normalize([[0, 0]])


def test_api():
    client = TestClient(app)
    assert client.get("/evaluate?k=0").status_code == 422
    assert client.get("/evaluate?threshold=2").status_code == 422
    assert len(client.get("/evaluate?k=1").json()["details"]) == 54
    assert client.get("/demo").json() == demo()


def test_dashboard():
    page = AppTest.from_file("dashboard.py", default_timeout=30).run()
    assert not page.exception
    assert page.metric[2].value == "33.3%"
    page.slider[0].set_value(.45).run()
    assert not page.exception
    assert page.metric[2].value != "33.3%"
