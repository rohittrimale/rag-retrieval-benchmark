import os
import numpy as np
import pytest
from search_lab import (Worker, SAMPLE, GOLD, ENCODERS, bm25, ingest, judgments,
                        ranking, search, tune)


def test_chunks():
    rows = ingest([("note.md", b"word " * 76), ("text.txt", b"hello")])
    assert [len(t.split()) for _,t in rows] == [75,16,1]
    for bad in [("bad.csv",b"x"),("empty.md",b""),("big.txt",b"x"*5000001)]:
        with pytest.raises(ValueError):
            ingest([bad])


def test_labels():
    header = b"query,relevant,split\n"
    good = b"first,1 2,validation\nsecond,2,test"
    assert judgments(header+good,2)[0][1] == {0,1}
    for bad in [good.replace(b"second",b"FIRST"),good.replace(b"test",b"validation"),
                good.replace(b"1 2",b"3")]:
        with pytest.raises(ValueError):
            judgments(header+bad,2)


def test_validation_only():
    def vectors(name, texts):
        return np.array([[1,0] if s in ("a","q") else [0,1] for s in texts])
    rows = [("1","a"),("2","b")]
    gold = [("q",{0},"validation"),("other",{0},"test")]
    result = tune(rows,gold,"demo",vectors)
    assert result["best"] == .01 and result["heldout"][2] == 0
    gold[1] = ("other",{1},"test")
    assert tune(rows,gold,"demo",vectors)["best"] == .01


def test_keywords():
    assert ranking(bm25(["cat","dog"],"dog")) == [1,0]
    assert not bm25(["cat"],"dog").any()
    with pytest.raises(ValueError):
        search(SAMPLE," ",ENCODERS[0],None)


@pytest.mark.skipif(not os.getenv("REAL_MODELS"),reason="requires prepared weights")
def test_models():
    worker = Worker()
    scores = search(SAMPLE,"How do I get a refund for a payment?",ENCODERS[0],worker)
    assert not np.allclose(scores["MiniLM L3"],scores["MiniLM L6"])
    assert np.isfinite(scores["TinyBERT"]).sum() == 10
    assert set(ranking(scores["Hybrid"])[:10]) == set(ranking(scores["TinyBERT"])[:10])
    for model in ENCODERS:
        result = tune(SAMPLE,GOLD,model,worker)
        print(model, {k:v for k,v in result.items() if k != "curve"})
        assert result["support"] == [3,3] and result["validation"] > 0

