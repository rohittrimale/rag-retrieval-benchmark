# Same ranking, opposite scores

A retrieval-only RAG lab by Rohit Trimalle. Inspired by [Sentence Transformers issue 4377](https://github.com/huggingface/sentence-transformers/issues/4377). This independent demonstration makes no claim about upstream behavior or fixes.

![USearch recall at three under three filtering rules](retrieval.png)

## Run on Windows

1. Install 64-bit Python 3.13 with the Windows launcher. Open PowerShell in this repository. Check that `py -0p` lists 3.13. The tested machine used 3.13.15.
2. Create a private environment. Using its executable directly avoids changing execution policy. Installation needs internet. The default benchmark then runs offline.

```powershell
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r windows-lock.txt
& $python -m pip check
```

3. Verify the engines and save a new report. Use requirements.txt for direct dependency pins on other platforms.

```powershell
& $python -m pytest -q
& $python benchmark.py --k 3 --threshold 0.70 --repeats 100 --out local.json
& $python -m streamlit run dashboard.py --server.address=127.0.0.1
```

4. Visit [Streamlit](http://127.0.0.1:8501). Start with Score explorer. In Retrieval quality choose a question and lower the cutoff to 0.45. Compare which relevant passages return. Change k to 2 and inspect the denominators below. The performance tab always reads the saved report.
5. In a second PowerShell in the same folder start the offline API. Visit [interactive docs](http://127.0.0.1:8000/docs) to run GET /demo, /health or [/evaluate](http://127.0.0.1:8000/evaluate?k=3&threshold=0.7). Ctrl+C stops each foreground server.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

## Follow one query through the code

1. **Normalize.** In dataset.py each nonzero vector is divided by its length. For unit vectors the dot product is cosine similarity. With query [1, 0] the dot product simply reads the first coordinate.
2. **Retrieve.** In retrieval.py NumPy multiplies a matrix by the query, FAISS uses IndexFlatIP and USearch uses cos with exact search. Run `& $python -c "from retrieval import demo; print(demo())"`.

| Candidate | NumPy and FAISS similarity | USearch distance | Raw distance ≥ 0.70 | Similarity ≥ 0.70 |
|---|---:|---:|---|---|
| A [1, 0] | 1 | 0 | drop | keep |
| B [0.6, 0.8] | 0.6 | 0.4 | drop | drop |
| C [0, 1] | 0 | 1 | keep | drop |

3. **Check direction.** All rank A, B, C when sorted by closeness. For cosine distance d, similarity = 1 − d. A similarity cutoff of 0.70 means d ≤ 0.30. This conversion is specific to this metric. Inspect the backend contract before reusing it.
4. **Evaluate text.** Read CASES in dataset.py. The three passages under each question are its only positives. These are authored labels, with deliberately difficult paraphrases. The default encoder counts lowercase alphabetic tokens in a sorted joint vocabulary. It has no learned semantics. All engines retrieve all 18 candidates. Shared sorting breaks ties at six decimal places by ascending document ID. Zero-overlap ties can favor earlier documents. Thresholds use unrounded float32 outputs, so borderline decisions can vary.
5. **Filter.** Take the nearest k first. Unfiltered keeps them all, raw applies ≥ to native values, aware applies ≥ to similarity. Survivors retain their order and close gaps without backfilling. See report.json details for every candidate and decision.
6. **Measure.** Per question precision@k = hits / k, counting empty slots as misses. Recall@k = hits / 3. Binary DCG sums 1 / log2(rank + 1) over surviving relevant items starting at rank 1. Divide by ideal DCG for min(k, 3) hits to get nDCG. Average each metric equally across questions. Precision and recall coincide here because k equals the positive count.

## Saved Windows run

| Rule at k = 3 | Precision | Recall | nDCG | Mean kept |
|---|---:|---:|---:|---:|
| All engines, no cutoff | .667 | .667 | .745 | 3 |
| USearch raw ≥ .70 | .167 | .167 | .177 | 1.5 |
| All engines, aware ≥ .70 | .333 | .333 | .469 | 1 |

NumPy and FAISS raw match aware. Correcting direction restores agreement. Choosing a useful cutoff still needs representative validation data. This tiny corpus measures neither general retrieval quality nor generated answer quality.

| Engine | Median µs | p95 µs | Process RSS before → after warmup (bytes) |
|---|---:|---:|---:|
| NumPy | 4.6 | 6.6 | 56,705,024 → 56,778,752 |
| FAISS | 15.1 | 17.2 | 58,118,144 → 58,245,120 |
| USearch | 34.9 | 50.5 | 58,261,504 → 58,593,280 |

benchmark.py warms each engine with six queries then times 100 passes, 600 single calls per engine. Timings include wrapper overhead and full result retrieval. NumPy returns unsorted scores while the indexes also order matches. Encoding, build, shared sorting and filtering are excluded. Sequential whole-process RSS includes libraries, retained results and allocator effects. The 18 × 69 float32 document matrix alone uses 4,968 bytes. These numbers cannot establish index memory, peak usage or production speed. Hardware and load affect timings.

## Further experiments

- Run `& $python benchmark.py` to replace report.json with another default run, then `& $python chart.py` to regenerate the PNG. Update any quoted measurements before sharing.
- Optional CPU embeddings require an additional installation and first-run model download. Use `& $python -m pip install sentence-transformers` then `& $python benchmark.py --semantic --out semantic.json`. Compare all-MiniLM-L6-v2 with the word counts using identical labels. This optional path is outside the tested lock. The dashboard and API use word counts.
- Docker with Linux containers from the repo root

```powershell
docker build -t retrieval-lab .
docker run --rm -p 127.0.0.1:8501:8501 retrieval-lab
docker run --rm -p 127.0.0.1:8000:8000 retrieval-lab python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

The GitHub Actions workflow runs pytest and a short CLI pass on Windows and Ubuntu after push or pull request. No keys are required. Review staged files and author metadata before publishing.
