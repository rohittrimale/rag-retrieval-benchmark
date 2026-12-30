import os
import hashlib
from html import escape
import numpy as np
import streamlit as st
from search_lab import SAMPLE, GOLD, ENCODERS, Worker, ingest, judgments, search, ranking, tune


@st.cache_resource
def engine():
    return Worker()


def studio():
    st.html('<div class="tag">Local inference · Session workspace</div><div class="title">Search your documents</div>')
    if os.getenv("VECTORLAB_SAMPLE_ONLY") == "1":
        st.caption("Public sample · 18 help-center passages. Document upload is available in the local edition.")
    else:
        st.caption("Try the 18 help-center passages or replace them with your own files. Nothing is written to the project. Clear the workspace when finished.")
    state = st.session_state
    rev = state.get("generation", 0)
    if st.button("Clear workspace", key="clear"):
        for key in list(state):
            if key.startswith("lab_"):
                del state[key]
        state.generation = rev + 1
        st.rerun()
    files = [] if os.getenv("VECTORLAB_SAMPLE_ONLY") == "1" else st.file_uploader("TXT, Markdown or text PDF · 5 MB total", type=["txt","md","pdf"],
                             accept_multiple_files=True, key=f"lab_files{rev}")
    payload = [(f.name, f.getvalue()) for f in files]
    digest = hashlib.sha256(repr(payload).encode()).hexdigest()
    if state.get("lab_id") != digest:
        for key in ("lab_results","lab_tuned","lab_rows"):
            state.pop(key, None)
        try:
            state.lab_rows = ingest(payload) if files else SAMPLE
        except Exception:
            st.error("Could not read these files. Use UTF-8 text or unencrypted text PDFs, up to 5 files, 40 pages each and 100 chunks total.")
            return
        state.lab_id = digest
    rows = state.get("lab_rows")
    if not rows:
        state.pop("lab_id", None)
        st.rerun()
    with st.expander(f"{len(rows)} passages · Inspect sources and chunk IDs"):
        st.dataframe([dict(ID=i, source=s, text=t) for i,(s,t) in enumerate(rows,1)], hide_index=True)
    model = st.radio("Dense encoder for hybrid search and tuning", ENCODERS, horizontal=True)
    st.caption("Both encoders run on every search. Hybrid combines BM25 and the selected encoder. TinyBERT reranks the best 10 hybrid hits.")
    with st.form(f"query{rev}"):
        q = st.text_input("Ask a question", "How can I get my money back?", max_chars=500, key=f"lab_q{rev}")
        go = st.form_submit_button("Search passages", type="primary")
    if go:
        state.pop("lab_results", None)
        try:
            with st.spinner("Encoding and reranking on CPU. First load may take several minutes."):
                state.lab_results = (q, model, search(rows, q, model, engine()))
        except (RuntimeError, ValueError, OSError) as exc:
            st.error(str(exc))
    if "lab_results" in state:
        question, used, scores = state.lab_results
        st.subheader("Compare rankings")
        st.text(f"{question}  ·  Hybrid encoder: {used}")
        pair = st.radio("Comparison", ["Keyword vs hybrid", "Encoder comparison", "Before vs after reranking"],
                        horizontal=True)
        keys = {"Keyword vs hybrid":["BM25","Hybrid"], "Encoder comparison":ENCODERS,
                "Before vs after reranking":["Hybrid","TinyBERT"]}[pair]
        units = {"BM25":"BM25", "Hybrid":"RRF", "TinyBERT":"logit"}
        st.caption("Higher ranks first. Compare scores only within the same column. Zero BM25 scores indicate no matching tokens.")
        for col, name in zip(st.columns(2), keys):
            with col:
                st.markdown(f"**{name}**")
                for pos,i in enumerate(ranking(scores[name])[:5],1):
                    source, text = rows[i]
                    value = scores[name][i]
                    st.html(f"""<div class="box" style="overflow-wrap:anywhere"><div class="line"><b class="mint">#{pos} · ID {i+1}</b>
                    <span class="sub">{units.get(name,'cosine')} {value:.5f}</span></div>
                    <div style="margin:10px 0">{escape(text)}</div><div class="sub">{escape(source)}</div></div>""")
    st.divider()
    st.html('<div class="tag">Evaluation · Dense cosine</div><div class="title">Tune the cutoff</div>')
    st.write("Maximize macro F1 over validation queries, then compare with 0.70 on separate test queries. Every unlisted chunk counts as irrelevant.")
    if files:
        st.caption("Upload labels for this exact chunk order. Use space-separated relevant IDs. Keep related questions in the same split.")
        st.code("query,relevant,split\nHow do I sign in?,1 2,validation\nCan I cancel?,3,test", language="csv")
        labels = st.file_uploader("Judgments CSV", type=["csv"], key=f"lab_labels{digest}{rev}")
        if not labels:
            return
        try:
            if labels.size > 100000:
                raise ValueError()
            gold = judgments(labels.getvalue(), len(rows))
        except Exception:
            st.error("Check the CSV header, split names, unique queries and relevant chunk IDs. Maximum 100 queries and 100 KB.")
            return
    else:
        gold = GOLD
    with st.expander("Review relevance judgments"):
        st.dataframe([dict(query=q, positives=sorted(i+1 for i in ids), split=s) for q,ids,s in gold], hide_index=True)
    signature = (digest, model, repr(gold))
    if st.button("Optimize threshold", type="primary"):
        try:
            with st.spinner("Fitting on validation queries, then scoring held-out queries…"):
                state.lab_tuned = signature, tune(rows, gold, model, engine())
        except (RuntimeError, OSError) as exc:
            st.error(str(exc))
    if state.get("lab_tuned", (None,))[0] == signature:
        r = state.lab_tuned[1]
        st.caption(f"{model} · {len(rows)} chunks · {r['support'][0]} validation queries · {r['support'][1]} test queries · small samples are illustrative")
        cards = zip(["Chosen cutoff","Validation F1","Held-out F1"], [r["best"],r["validation"],r["heldout"][2]])
        st.html('<div class="grid">' + ''.join(f'<div class="box card" style="--c:#54e3c4">{label}<div class="big">{v:.3f}</div></div>' for label,v in cards) + '</div>')
        st.dataframe([dict(rule=name, cutoff=c, precision=p, recall=rec, F1=f)
                      for name,c,(p,rec,f) in [("Test · fixed",.7,r["baseline"]),("Test · tuned",r["best"],r["heldout"])]], hide_index=True)
        st.line_chart([{"threshold":x,"Validation F1":y} for x,y in r["curve"]],x="threshold",y="Validation F1",color="#54e3c4",height=215)
        st.caption("All chunks · −1 through 1 in 0.01 steps · lowest cutoff wins ties. Repeated tuning against test feedback invalidates a held-out estimate.")


