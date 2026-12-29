"""Exact retrieval for small normalized float32 matrices."""
from math import log2
import faiss
import numpy as np
from usearch.index import Index
from dataset import DOCS, LABELS, QUESTIONS, normalize, vectors

ENGINES = ("NumPy", "FAISS", "USearch")
MODES = ("unfiltered", "raw", "aware")


def build(name, docs):
    n, dim = docs.shape
    if name == "NumPy":
        ids = np.arange(n)
        return lambda q: (ids, docs @ q)
    if name == "FAISS":
        index = faiss.IndexFlatIP(dim)
        index.add(docs)

        def search(q):
            scores, ids = index.search(q[None, :], n)
            return ids[0], scores[0]
        return search
    if name != "USearch":
        raise ValueError(name)
    index = Index(ndim=dim, metric="cos", dtype="f32")
    index.add(np.arange(n, dtype=np.uint64), docs, threads=1)

    def search(q):
        matches = index.search(q, n, exact=True, threads=1)
        return matches.keys, matches.distances
    return search


def rank(name, result):
    ids, values = result
    rows = []
    for key, value in zip(ids, values):
        raw = float(value)
        score = 1 - raw if name == "USearch" else raw
        rows.append(dict(id=int(key), raw=raw, score=score))
    return sorted(rows, key=lambda r: (-round(r["score"], 6), r["id"]))


def demo():
    x = normalize([[1, 0], [.6, .8], [0, 1]])
    return {name: rank(name, build(name, x)(x[0])) for name in ENGINES}


def collect(semantic=False):
    docs, queries = vectors(semantic)
    results = {}
    for name in ENGINES:
        search = build(name, docs)
        results[name] = [rank(name, search(q)) for q in queries]
    return results


def metrics(ids, relevant, k):
    hits = [i in relevant for i in ids[:k]]
    dcg = sum(hit / log2(pos + 2) for pos, hit in enumerate(hits))
    ideal = sum(1 / log2(pos + 2) for pos in range(min(k, len(relevant))))
    return dict(precision=sum(hits) / k, recall=sum(hits) / len(relevant),
                ndcg=dcg / ideal, returned=len(hits))


def evaluate(results, k=3, threshold=.7):
    if not 1 <= k <= len(DOCS) or not -1 <= threshold <= 1:
        raise ValueError("Invalid k or threshold")
    summary, details = [], []
    for name, rankings in results.items():
        for mode in MODES:
            runs = []
            for q, rows in enumerate(rankings):
                kept = []
                for pos, row in enumerate(rows[:k], 1):
                    accept = mode == "unfiltered" or row["raw" if mode == "raw" else "score"] >= threshold
                    if accept:
                        kept.append(row["id"])
                    details.append(dict(engine=name, mode=mode, query=QUESTIONS[q],
                                        rank=pos, passage=DOCS[row["id"]],
                                        relevant=row["id"] in LABELS[q], kept=accept, **row))
                runs.append(metrics(kept, LABELS[q], k))
            means = {key: sum(r[key] for r in runs) / len(runs) for key in runs[0]}
            summary.append(dict(engine=name, mode=mode, **means))
    return dict(summary=summary, details=details)
