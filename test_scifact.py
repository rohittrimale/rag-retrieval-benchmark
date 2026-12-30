import pytest
from dataset import normalize
from scifact import compare


def test_public_evaluator_multiple_positives():
    docs = normalize([[1, 0], [.6, .8], [0, 1]])
    result = compare(docs, docs[:1], [{0, 1}], k=3)
    for engine, values in result.items():
        quality = values["quality"]
        assert quality["unfiltered"]["ndcg"] == 1
        assert quality["aware"]["recall"] == .5
        assert quality["aware"]["precision"] == pytest.approx(1/3)
        assert quality["raw"]["recall"] == (0 if engine == "USearch" else .5)
        assert values["mean_top_k_overlap_with_numpy"] == 1
