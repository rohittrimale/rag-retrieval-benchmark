import json
from pathlib import Path
import streamlit as st
from dataset import DOCS, QUESTIONS
from retrieval import collect, demo, evaluate

st.set_page_config(page_title="Retrieval Lab · Rohit Trimalle", layout="wide")
st.caption("ROHIT TRIMALLE   /   AI ENGINEERING   /   RETRIEVAL LAB")
st.title("Same ranking, opposite scores")
st.write("A high cosine similarity means close. A high cosine distance means far away.")
with st.sidebar:
    st.header("Experiment")
    threshold = st.slider("Minimum similarity", -1., 1., .7, .05)
    k = st.slider("Candidate count · k", 1, len(DOCS), 3)
    st.caption("Try 0.45 to admit more partial matches. Reset to 0.70 to reproduce the report.")
    st.markdown("**Offline corpus**  \n6 questions · 18 passages  \nNormalized word counts  \nExact search · float32")

example, quality, timing = st.tabs(["01   Score explorer", "02   Retrieval quality", "03   Saved performance"])
with example:
    st.subheader("Which vectors survive the cutoff?")
    st.caption("Query [1, 0] · sorted nearest first · the k slider applies only to retrieval quality")
    trial = demo()
    rows = trial["USearch"]
    for col, title, key in zip(st.columns(3), ["NumPy / FAISS", "USearch · raw ≥ cutoff", "USearch · 1 − distance"],
                               ["similarity", "raw", "score"]):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            for i, label in enumerate(["A   [1, 0]", "B   [0.6, 0.8]", "C   [0, 1]"]):
                value = trial["NumPy"][i]["raw"] if key == "similarity" else rows[i][key]
                status = ":green[KEEP]" if value >= threshold else ":red[DROP]"
                st.write(f"`{label}`  ·  {value:.3f}  ·  {status}")
                st.progress(min(1., max(0., value)))
    st.info("At 0.70 the raw distance rule keeps only C, the perpendicular vector. Converting distance to similarity keeps only A.")
    with st.expander("Inspect all engine outputs"):
        st.json(trial)
with quality:
    result = evaluate(collect(), k, threshold)
    summary = result["summary"]
    st.subheader(f"USearch recall@{k}")
    for col, row in zip(st.columns(3), summary[-3:]):
        col.metric(row["mode"].title(), f"{row['recall']:.1%}")
    st.caption("Macro averages · precision uses k slots even after drops · returned is the mean number kept per question.")
    st.dataframe(summary, hide_index=True, width="stretch")
    q = st.selectbox("Trace a question", QUESTIONS)
    st.dataframe([r for r in result["details"] if r["query"] == q and r["engine"] == "USearch"
                  and r["mode"] != "unfiltered"], hide_index=True, width="stretch")
    st.download_button("Download current evaluation", json.dumps(dict(k=k, threshold=threshold, **result)),
                       "evaluation.json", "application/json")
with timing:
    report = json.loads(Path(__file__).with_name("report.json").read_text(encoding="utf8"))
    st.subheader("Recorded CLI run · independent of sliders")
    st.write(report["platform"], report["utc"], report["embedding"])
    st.dataframe(report["measurements"], hide_index=True, width="stretch")
    st.caption(report["caveat"] + " Times in microseconds. Tiny inputs emphasize wrapper overhead.")
