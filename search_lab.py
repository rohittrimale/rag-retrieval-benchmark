import csv
import io
import json
import math
import re
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path
import numpy as np
from dataset import DOCS, LABELS, QUESTIONS

ENCODERS = ["MiniLM L6", "MiniLM L3"]
SAMPLE = [(f"Help center · {i+1}", text) for i, text in enumerate(DOCS)]
GOLD = [(q, labels, "validation" if i % 2 == 0 else "test")
        for i, (q, labels) in enumerate(zip(QUESTIONS, LABELS))]


class Worker:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None

    def __call__(self, name, texts):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                root = Path(__file__).parent
                exe = root / ".venv-real/Scripts/python.exe"
                self.proc = subprocess.Popen([str(exe) if exe.exists() else sys.executable,
                                              "-u", str(root / "inference.py")],
                                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             text=True, encoding="ascii", stderr=subprocess.DEVNULL)
            self.proc.stdin.write(json.dumps([name, texts]) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Inference stopped. Check model dependencies and available memory.")
            data = json.loads(line)
            if isinstance(data, dict):
                raise RuntimeError(data["error"])
            return np.asarray(data, dtype=np.float32)


def ingest(files):
    from pypdf import PdfReader
    rows = []
    if len(files) > 5 or sum(len(data) for _, data in files) > 5_000_000:
        raise ValueError("Maximum five files and 5 MB combined.")
    for name, data in files:
        ext = Path(name).suffix.lower()
        if ext == ".pdf":
            pdf = PdfReader(io.BytesIO(data))
            if pdf.is_encrypted or len(pdf.pages) > 40:
                raise ValueError("Use unencrypted PDFs with at most 40 pages.")
            pages = (p.extract_text() or "" for p in pdf.pages)
        elif ext in (".md", ".txt"):
            pages = [data.decode("utf-8-sig")]
        else:
            raise ValueError("Expected TXT, MD or PDF.")
        before = len(rows)
        for page, text in enumerate(pages, 1):
            words = text.split()
            for offset in range(0, len(words), 60):
                source = name + (f" · p{page}" if ext == ".pdf" else "")
                rows.append((source, " ".join(words[offset:offset+75])))
                if len(rows) > 100:
                    raise ValueError("Limit exceeded. Use 100 chunks or fewer.")
                if offset + 75 >= len(words):
                    break
        if len(rows) == before:
            raise ValueError("No readable text. Scanned PDFs need OCR first.")
    return rows


def bm25(texts, query):
    def tokens(s):
        return re.findall(r"\w+", s.casefold())
    docs = [Counter(tokens(t)) for t in texts]
    avg = np.mean([d.total() for d in docs]) or 1
    scores = np.zeros(len(docs))
    for token in sorted(set(tokens(query))):
        df = sum(token in d for d in docs)
        idf = math.log(1 + (len(docs)-df+.5)/(df+.5))
        for i, d in enumerate(docs):
            scores[i] += idf * d[token]*2.5/(d[token]+1.5*(.25+.75*d.total()/avg))
    return scores


def ranking(scores):
    return np.argsort(-np.asarray(scores), kind="stable").tolist()


def search(rows, query, model, worker):
    query = query.strip()
    if not query or len(query) > 500:
        raise ValueError("Enter 1–500 characters.")
    texts = [text for _, text in rows]
    results = {"BM25": bm25(texts, query)}
    for name in ENCODERS:
        vec = worker(name, texts + [query])
        results[name] = vec[:-1] @ vec[-1]
    fused = np.zeros(len(rows))
    for key in ("BM25", model):
        for rank, i in enumerate(ranking(results[key]), 1):
            if key != "BM25" or results[key][i] > 0:
                fused[i] += 1/(60+rank)
    results["Hybrid"] = fused
    pool = ranking(fused)[:10]
    reranked = np.full(len(rows), -np.inf)
    reranked[pool] = worker("TinyBERT", [[query, texts[i]] for i in pool]).reshape(-1)
    results["TinyBERT"] = reranked
    return results


def judgments(data, size):
    gold, seen = [], set()
    for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        q = " ".join(r["query"].split())
        ids = {int(x)-1 for x in r["relevant"].split()}
        if not q or len(q)>500 or q.casefold() in seen or not ids or min(ids)<0 or max(ids)>=size:
            raise ValueError("Use distinct nonempty queries and valid chunk IDs.")
        seen.add(q.casefold())
        gold.append((q, ids, r["split"]))
    if {r[2] for r in gold} != {"validation","test"} or len(gold)>100:
        raise ValueError("Include validation and test queries, at most 100 combined.")
    return gold


def tune(rows, gold, model, worker):
    docs = worker(model, [t for _, t in rows])

    def split(part):
        pairs = [(q, labels) for q, labels, s in gold if s == part]
        vectors = worker(model, [q for q, _ in pairs])
        return [(docs @ v, labels) for v, (_, labels) in zip(vectors, pairs)]

    def score(pairs, cutoff):
        metrics = []
        for values, labels in pairs:
            kept = set(np.flatnonzero(values >= cutoff))
            hits = len(kept & labels)
            metrics.append([hits/max(len(kept),1), hits/len(labels), 2*hits/(len(kept)+len(labels))])
        return np.mean(metrics, axis=0).tolist()

    validation = split("validation")
    curve = [(i/100, score(validation, i/100)[2]) for i in range(-100,101)]
    best, f1 = max(curve, key=lambda x: x[1])
    test = split("test")
    return dict(best=best, validation=f1, support=[len(validation),len(test)], curve=curve,
                baseline=score(test,.7), heldout=score(test,best))
