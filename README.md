# Vectorlab · RAG retrieval lab

Explore hybrid search, pretrained embeddings, cross-encoder reranking and retrieval evaluation in an interactive lab.

[**Open the live demo**](https://vectorlab-rohittrimale.streamlit.app/) · [35-second walkthrough](docs/vectorlab-walkthrough.mp4) · [Technical write-up](docs/score-direction.md)

[![MIT License](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Tests](https://github.com/rohittrimale/rag-retrieval-benchmark/actions/workflows/test.yml/badge.svg)](https://github.com/rohittrimale/rag-retrieval-benchmark/actions/workflows/test.yml)

[![Vectorlab benchmark dashboard](previews/desktop.png)](https://vectorlab-rohittrimale.streamlit.app/)

**Measured on SciFact:** Recall@10 was **78.33%** without a cutoff, **0.33%** with an intentionally incorrect USearch distance filter, and **17.86%** with the corrected similarity filter at 0.70. These results cover 300 test queries. The fixed cutoff was not tuned on test labels.

The public demo is sample-only. Model downloads on first search can take time. Run locally for document uploads and threshold tuning.

[Model comparison](previews/compare.png) · [Uploaded documents](previews/query.png) · [Reranking](previews/reranked.png) · [Threshold tuning](previews/tuning.png)

The Search lab tab runs local neural retrieval. Benchmark shows saved SciFact measurements. Playground and the FastAPI endpoints remain the deterministic teaching demo.

## Start the complete app on Windows

Use Python 3.13 x64, PowerShell and curl.exe in the project directory. The UI and inference worker have separate environments. Skip environment creation if already installed.

```powershell
py -3.13 -m venv .venv
py -3.13 -m venv .venv-real
.\.venv\Scripts\python.exe -m pip install -r windows-lock.txt
.\.venv-real\Scripts\python.exe -m pip install -r scifact-windows-lock.txt
.\.venv\Scripts\python.exe models.py
$env:REAL_MODELS = "1"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address=127.0.0.1
```

Open [Search lab in Vectorlab](http://127.0.0.1:8501/) using the Search lab tab. The first model load can take minutes. models.py fetches pinned safetensors and configuration files into ignored .cache. No hosted inference service is used. On Linux use the Docker image below. Its single Python environment includes both sets of dependencies.

## Walk through a retrieval experiment

1. **Build the corpus.** Try the 18 help-center passages, or replace them with up to five UTF-8 TXT/MD or text PDFs totaling 5 MB. Each PDF has a 40-page limit. Scans need external OCR. Text splits into 75-word chunks with 15 words of overlap within each page, up to 100 chunks. Expand the source table to inspect IDs. Very long tokens can be truncated by the models.
2. **Search.** Ask “How do I get a refund for a payment?” BM25 uses case-folded word tokens, k1 = 1.5 and b = 0.75. Zero means no keyword match. Both [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2) encode query and chunks independently. Dot products of normalized vectors give cosine similarities. The comparison shows up to five results per column.
3. **Fuse rankings.** Each positive BM25 match and each dense result from the selected encoder contributes 1/(60 + one-based rank). Scores add per chunk. Stable ties follow input order. Selecting another hybrid encoder requires pressing Search passages again.
4. **Rerank.** [TinyBERT](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L-2-v2) reads query and passage together for the best ten fused candidates. Logits may be negative and are not probabilities. Compare rank changes within the same candidate pool. No improvement is assumed.
5. **Label before tuning.** Inspect the built-in positives or upload a UTF-8 CSV for your exact chunk order. Use distinct questions, complete positive sets and one-based IDs separated by spaces. Up to 100 questions and 100 KB. The following example assumes that chunks 1 and 2 discuss refunds and 3 discusses delivery.

```csv
query,relevant,split
How do refunds work?,1 2,validation
Where is my parcel?,3,test
```

6. **Optimize threshold.** This is dense-only retrieval across all chunks. The script searches cosine cutoffs from −1 to 1 by 0.01 using validation macro F1. Per query F1 = twice the number of relevant hits divided by the sum of returned and relevant counts. Empty results score zero. The lowest maximizing cutoff wins. Only then does the script encode test questions and report test precision, recall and F1 at 0.70 and the chosen cutoff. Unlisted chunks count as negatives. Exact duplicate queries are rejected. Keep paraphrases and related topics in one split yourself. Do not select models or revise labels based on test scores.

| Built-in corpus · 3 validation and 3 test queries | Cutoff | Validation F1 | Test F1 at 0.70 | Tuned test F1 |
|---|---:|---:|---:|---:|
| MiniLM L6 | 0.40 | 0.889 | 0.600 | 0.775 |
| MiniLM L3 | 0.59 | 0.700 | 0.600 | 0.700 |

The six authored queries alternate between validation and test in dataset.py order. Each has three positives. These CPU results illustrate calibration on tiny samples. They are separate from SciFact and do not establish model superiority.

7. **Clear workspace.** Uploads, labels and results stay in Streamlit session memory. The shared local worker processes text in memory through serialized pipes. No document index is saved. Clearing resets application state without guaranteeing secure memory erasure. On a hosted instance the server receives files. Only use trusted, nonsensitive documents. This prototype has no authentication, per-user quotas or sandboxed PDF parser. Use a sample-only or access-controlled environment before exposing uploads to strangers.

## Deployment status

The CPU Dockerfile is configured for a non-root user on port 8501. Docker defaults to sample-only mode. For trusted local uploads use docker run --rm -e VECTORLAB_SAMPLE_ONLY=0 -p 127.0.0.1:8501:8501 retrieval-lab. The CI Docker job builds the image, exercises real models and probes the UI and API. The [public demo](https://vectorlab-rohittrimale.streamlit.app/) runs on Streamlit Community Cloud. Local Docker verification is documented below.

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

4. Visit [Streamlit](http://127.0.0.1:8501). Start with Benchmark, then open Playground. Choose a question and lower the cutoff to 0.45. Compare which relevant passages return. Change k to 2 and inspect the denominators below. Engines shows measured latency and the offline timing table.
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
- Optional CPU embeddings require an additional installation and first-run model download. Use `& $python -m pip install sentence-transformers` then `& $python benchmark.py --semantic --out semantic.json`. Compare all-MiniLM-L6-v2 with the word counts using identical labels. This optional path is outside the tested lock. The Playground and API use word counts.
- Docker with Linux containers from the repo root

```powershell
docker build -t retrieval-lab .
docker run --rm -p 127.0.0.1:8501:8501 retrieval-lab
docker run --rm -p 127.0.0.1:8000:8000 retrieval-lab python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

The GitHub Actions workflow runs pytest and a short CLI pass on Windows and Ubuntu after push or pull request. No keys are required. Review staged files and author metadata before publishing.

## Public test set · real sentence embeddings

This separate experiment uses the [BEIR SciFact archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip), [SciFact project](https://github.com/allenai/scifact), [BEIR evaluation project](https://github.com/beir-cellar/beir) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). See [scifact-report.json](scifact-report.json) for the compact results. Benchmark displays this file. Its radio buttons switch metrics. The API and Playground use the small offline corpus.

### Reproduce on Windows

Install Python 3.13 x64 and check that curl.exe is on PATH. Keep this environment separate from the dashboard. The first run downloads public files without a token and can take several minutes on CPU.

```powershell
py -3.13 -m venv .venv-real
$real = ".\.venv-real\Scripts\python.exe"
& $real -m pip install -r scifact-windows-lock.txt
& $real -m pip check
$env:OPENBLAS_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
& $real scifact.py
Get-Content scifact-local.json
```

1. **Read judgments.** The script checks the archive SHA-256, maps corpus IDs to array positions and takes only questions in qrels/test.tsv. Each of the 300 claims has one or more positive judgments, 339 in total. Unjudged documents count as nonrelevant. This tests retrieval of evidence, regardless of whether it supports or contradicts a claim.
2. **Encode once.** curl downloads files from a fixed revision. The model loader only reads local files. Each document combines title and abstract. The same encoder processes claims separately, truncating inputs to 256 tokens. Sorting by length reduces padding. The script restores original ordering and normalizes the float32 vectors. Cached batches under .cache allow a restart. For a cold rerun rename .cache before starting.
3. **Hold inputs fixed.** NumPy, FAISS IndexFlatIP and USearch cos exact each score all 5,183 documents for each question. The shared ranking and tie rule above selects ten. Mean overlap counts common document IDs divided by ten. It ignores order within the top ten.
4. **Apply the original 0.70 cutoff.** No threshold tuning on test labels. Raw deliberately repeats the higher-is-better mistake on cosine distance. Aware converts cosine distance first. No backfill. Precision divides by ten and recall by the actual number of positives for each claim. nDCG uses binary gains and the ideal ordering of that claim’s positives.
5. **Read timings cautiously.** One warmup then one timed full retrieval per question per engine. The fixed engine order, CPU load, numerical libraries and different wrapper work affect timings. These measurements exclude shared ranking, encoding and filtering. The matrix byte count covers only stored document floats. No index footprint or end-to-end serving claims.

### Container checks

The Docker image serves the teaching demo and both saved reports. The large model, archive and embedding environment stay outside the image. The Docker job builds the image, runs pytest including Streamlit AppTest, then starts separate dashboard and API containers and checks health and evaluation responses. To exercise locally, run the Docker commands above in separate terminals, then:

```powershell
docker run --rm retrieval-lab python -m pytest -q
Invoke-RestMethod http://127.0.0.1:8501/_stcore/health
(Invoke-RestMethod http://127.0.0.1:8000/evaluate).summary
```

### Measured SciFact results

| Filter | Precision@10 | Recall@10 | nDCG@10 | Mean kept |
|---|---:|---:|---:|---:|
| All engines without cutoff | 0.08833 | 0.78333 | 0.64508 | 10 |
| USearch raw distance ≥ 0.70 | 0.00033 | 0.00333 | 0.00167 | 0.297 |
| All engines similarity ≥ 0.70 | 0.02000 | 0.17861 | 0.17356 | 0.377 |

All three engines returned the same top-ten sets on every question. NumPy and FAISS raw equal their aware results. Converting distance restored agreement, but the preset cutoff discarded most relevant evidence. With only 339 known positives across 300 queries, even perfect retrieval can fill at most 339 of 3,000 precision slots. Choose future thresholds on separate validation data.

Median / p95 milliseconds for warm full retrieval on a Ryzen 5 3500U were 1.98 / 3.61 for NumPy, 2.61 / 4.52 for FAISS and 7.89 / 11.97 for USearch. The document matrix occupied 7,961,088 bytes before index overhead.

After running the encoder, use `& $real verify_scifact.py scifact-local.json` to check norms and independently recompute the nine rows with dense matrix multiplication. The saved report passed this check. Docker build and runtime checks were completed on Windows as documented below.





## Windows Docker verification

Built locally with Docker Desktop 4.103.0 and Linux Engine 29.10.2.
The initial image export caused severe memory pressure on this PC. A retry
reused the cached build layers and succeeded with an uncompressed image export.

~~~powershell
$docker = "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin\docker.exe"
& $docker --host npipe:////./pipe/dockerDesktopLinuxEngine buildx build --progress plain --output 'type=image,name=vectorlab:local,store=true,unpack=true,compression=uncompressed' .
& $docker --host npipe:////./pipe/dockerDesktopLinuxEngine run --rm -e REAL_MODELS=1 vectorlab:local python -m pytest -q -p no:cacheprovider
~~~

The full suite passed 12 tests. The dashboard at http://127.0.0.1:8502/
returned HTTP 200 and its health endpoint returned ok. A browser search
verified sample-only mode and TinyBERT reranking. The API at
http://127.0.0.1:8001/docs returned HTTP 200, and /evaluate returned nine
summary rows. Both containers are bound to loopback. The image defaults to
sample-only mode. The original app may be started separately on port 8501.

To stop the two containers when finished

~~~powershell
& $docker --host npipe:////./pipe/dockerDesktopLinuxEngine stop vectorlab-ui vectorlab-api
~~~

## Streamlit Community Cloud

Deploy from the public repository using branch `main` and entry point
`cloud/streamlit_app.py`. Select Python 3.13 in Advanced settings. The
entry point forces sample-only mode and uses CPU-only PyTorch. No secrets
are required. The first search downloads pinned model weights from
Hugging Face and may take time. Cloud resources are shared and model
loads can be slow. The cloud worker retains one model at a time to reduce
memory usage. The local and Docker entry points remain available.
