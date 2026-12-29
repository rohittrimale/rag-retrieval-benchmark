import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import psutil
from dataset import vectors, MODEL, DOCS
from retrieval import build, demo, ENGINES, evaluate, rank


def run(k=3, threshold=.7, repeats=100, semantic=False):
    docs, queries = vectors(semantic)
    process = psutil.Process()
    results, measurements = {}, []
    for engine in ENGINES:
        before = process.memory_info().rss
        search = build(engine, docs)
        results[engine] = [rank(engine, search(q)) for q in queries]
        after = process.memory_info().rss
        timings = []
        for _ in range(repeats):
            for q in queries:
                start = perf_counter_ns()
                search(q)
                timings.append((perf_counter_ns() - start) / 1000)
        measurements.append(dict(engine=engine, calls=len(timings),
                                 median_us=float(np.median(timings)),
                                 p95_us=float(np.percentile(timings, 95)),
                                 rss_before=before, rss_after_warmup=after))
        del search
    return dict(utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                cpu=platform.processor(), python=platform.python_version(),
                packages={p: version(p) for p in ("numpy", "usearch", "faiss-cpu", "psutil")},
                embedding=MODEL if semantic else "word counts", k=k, threshold=threshold,
                document_shape=list(docs.shape), matrix_bytes=docs.nbytes,
                caveat="Warm full retrieval only, excluding shared sorting and filtering. RSS is whole process bytes, not index size.",
                measurements=measurements, demo=demo(), **evaluate(results, k, threshold))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the retrieval lab")
    parser.add_argument("--k", type=int, choices=range(1, len(DOCS)+1), default=3)
    parser.add_argument("--threshold", type=float, default=.7)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("report.json"))
    args = parser.parse_args()
    if args.repeats < 1 or not -1 <= args.threshold <= 1:
        parser.error("Use positive repeats and a threshold in [-1, 1]")
    report = run(args.k, args.threshold, args.repeats, args.semantic)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")
    for row in report["summary"] + report["measurements"]:
        print(row)
    print(report["caveat"], args.out)
