# Why score direction changes retrieval

Vectorlab is an independent retrieval experiment inspired by [Sentence Transformers issue 4377](https://github.com/huggingface/sentence-transformers/issues/4377). It does not claim an upstream defect or fix.

## Start with three vectors

For a normalized query [1, 0], the unit vectors [1, 0], [0.6, 0.8] and [0, 1] have cosine similarities 1, 0.6 and 0. Their cosine distances are 0, 0.4 and 1. Both orderings rank the same candidates when similarity is sorted descending and distance ascending.

A raw distance filter of d ≥ 0.70 keeps the most distant candidate. A similarity filter of 1 − d ≥ 0.70 keeps the closest one. This conversion applies to cosine distance. Check the backend contract before applying it to other metrics.

## What happened on SciFact

The saved [report](../scifact-report.json) uses all-MiniLM-L6-v2 on 5,183 documents and 300 test queries with 339 positive judgments. NumPy, FAISS IndexFlatIP and USearch cosine search agreed on top-ten document sets for every query.

| Rule | Recall@10 | Precision@10 | nDCG@10 |
| --- | ---: | ---: | ---: |
| No cutoff | 78.33% | 8.83% | 64.51% |
| Incorrect USearch distance ≥ 0.70 | 0.33% | 0.03% | 0.17% |
| Similarity ≥ 0.70 | 17.86% | 2.00% | 17.36% |

Filtering happens after selecting the top ten, without backfilling. Unjudged documents count as nonrelevant. The corrected direction restores agreement across engines, while the fixed cutoff still removes relevant results. The reported test set was not used to tune the threshold.

## Try it

Open the [live demo](https://vectorlab-rohittrimale.streamlit.app/) and switch the Benchmark metric. The Search lab separately compares two encoders, BM25, reciprocal rank fusion and cross-encoder reranking on a small sample corpus.

For local reproduction, follow the [README](../README.md). The SciFact run needs its own environment and model download. The public demo does not run the full benchmark on demand.

## Limits

This is evidence retrieval. One dataset, one encoder and one fixed cutoff cannot establish a universal threshold. Select thresholds using representative validation judgments and report held-out results separately. Timing results depend on hardware, load and wrapper overhead.
