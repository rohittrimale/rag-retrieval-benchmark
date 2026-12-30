"""Independently recompute the saved metrics from cached embeddings using NumPy."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scifact import ROOT, REV, load_data


def verify(path):
    report = json.loads(Path(path).read_text(encoding="utf8"))
    docs, questions, labels = load_data()
    texts = docs + questions
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = np.empty((len(texts), 384), dtype=np.float32)
    for start in range(0, len(order), 256):
        ids = order[start:start+256]
        batch = [texts[i] for i in ids]
        key = hashlib.sha256((REV + json.dumps(batch)).encode()).hexdigest()
        vectors[ids] = np.load(ROOT / (key + ".npy"), allow_pickle=False)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    matrix = vectors[len(docs):] @ vectors[:len(docs)].T
    discounts = 1 / np.log2(np.arange(2, 12))
    for name, engine in report["engines"].items():
        for mode, scores in engine["quality"].items():
            totals = []
            for row, gold in zip(matrix, labels, strict=True):
                top = np.argsort(-np.round(row.astype(float), 6), kind="stable")[:10]
                if mode != "unfiltered":
                    values = 1 - row if name == "USearch" and mode == "raw" else row
                    top = top[values[top] >= .7]
                mask = np.isin(top, list(gold))
                gain = discounts[:len(mask)] @ mask
                totals.append([mask.sum()/10, mask.sum()/len(gold),
                               gain/discounts[:len(gold)].sum(), len(top)])
            expected = [scores[k] for k in ("precision", "recall", "ndcg", "returned")]
            np.testing.assert_allclose(np.mean(totals, axis=0), expected, atol=1e-6)
    print("All nine metric rows verified against a dense NumPy reference.")


if __name__ == "__main__":
    verify(sys.argv[1] if len(sys.argv) > 1 else "scifact-report.json")
