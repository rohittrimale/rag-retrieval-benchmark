"""Exact CPU retrieval on the BEIR SciFact test split."""
import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
from dataset import MODEL, normalize
from retrieval import build, ENGINES, metrics, rank

ROOT = Path(".cache")
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DIGEST = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = "model.safetensors modules.json config.json config_sentence_transformers.json sentence_bert_config.json 1_Pooling/config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt".split()


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(temp)], check=True)
        temp.replace(path)
    return path


def load_data():
    archive = fetch(URL, ROOT / "scifact.zip")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected archive checksum")
    with zipfile.ZipFile(archive) as z:
        def records(file):
            return [json.loads(line) for line in z.read("scifact/" + file + ".jsonl").splitlines()]
        corpus = records("corpus")
        docs = [(d["title"] + " " + d["text"]).strip() for d in corpus]
        ids = {d["_id"]: i for i, d in enumerate(corpus)}
        questions = {q["_id"]: q["text"] for q in records("queries")}
        labels = {}
        for row in csv.DictReader(io.StringIO(z.read("scifact/qrels/test.tsv").decode()), delimiter="\t"):
            if int(row["score"]) == 1:
                labels.setdefault(row["query-id"], set()).add(ids[row["corpus-id"]])
            else:
                raise ValueError("Expected binary positive judgments")
    assert len(ids) == len(docs) == 5183 and len(labels) == 300
    return docs, [questions[i] for i in labels], list(labels.values())


def encode(texts):
    import torch
    from sentence_transformers import SentenceTransformer

    for file in FILES:
        fetch(f"https://huggingface.co/{MODEL}/resolve/{REV}/{file}", ROOT / "model" / file)
    weights = ROOT / "model" / "model.safetensors"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db":
        raise ValueError("Unexpected model checksum")
    torch.set_num_threads(4)
    model = SentenceTransformer(str((ROOT / "model").resolve()), device="cpu", local_files_only=True)
    assert model.max_seq_length == 256
    print("Loaded", MODEL, model.max_seq_length, flush=True)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    chunks = []
    for start in range(0, len(order), 256):
        batch = [texts[i] for i in order[start:start+256]]
        key = hashlib.sha256((REV + json.dumps(batch)).encode()).hexdigest()
        path = ROOT / (key + ".npy")
        if not path.exists():
            values = model.encode(batch, batch_size=16, show_progress_bar=False, convert_to_numpy=True)
            np.save(path, values)
        chunks.append(np.load(path, allow_pickle=False))
        print("Embedded", start + len(batch), "/", len(texts), flush=True)
    return normalize(np.concatenate(chunks)[np.argsort(order)])


def compare(docs, queries, labels, k=10, threshold=.7):
    import faiss
    faiss.omp_set_num_threads(1)
    modes = ["unfiltered", "raw", "aware"]
    reference = []
    results = {}
    for name in ENGINES:
        search = build(name, docs)
        search(queries[0])
        timings, agreement = [], []
        runs = {m: [] for m in modes}
        for idx, (q, relevant) in enumerate(zip(queries, labels, strict=True)):
            start = time.perf_counter_ns()
            native = search(q)
            timings.append((time.perf_counter_ns() - start) / 1e6)
            rows = rank(name, native)[:k]
            ids = [r["id"] for r in rows]
            if name == "NumPy":
                reference.append(ids)
            agreement.append(len(set(ids) & set(reference[idx])) / k)
            for mode in modes:
                kept = [r["id"] for r in rows if mode == "unfiltered"
                        or r["raw" if mode == "raw" else "score"] >= threshold]
                runs[mode].append(metrics(kept, relevant, k))
        results[name] = dict(median_ms=float(np.median(timings)), p95_ms=float(np.percentile(timings, 95)),
                             mean_top_k_overlap_with_numpy=float(np.mean(agreement)),
                             quality={m: {key: float(np.mean([r[key] for r in rows]))
                                          for key in rows[0]} for m, rows in runs.items()})
        print(name, results[name], flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("scifact-local.json"))
    args = parser.parse_args()
    docs, queries, labels = load_data()
    print(len(docs), len(queries), sum(map(len, labels)), flush=True)
    vectors = encode(docs + queries)
    report = dict(dataset=URL, sha256=DIGEST, split="test", documents=len(docs),
                  questions=len(queries), positives=sum(map(len, labels)), model=MODEL,
                  revision=REV, max_tokens=256, dimensions=vectors.shape[1], k=10, threshold=.7,
                  python=platform.python_version(), platform=platform.platform(),
                  versions={p: version(p) for p in ["torch", "sentence-transformers", "transformers",
                                                    "faiss-cpu", "usearch", "numpy"]},
                  matrix_bytes=vectors[:len(docs)].nbytes,
                  timing="Warm full search per question excluding encoding and shared sort/filter",
                  engines=compare(vectors[:len(docs)], vectors[len(docs):], labels))
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")

