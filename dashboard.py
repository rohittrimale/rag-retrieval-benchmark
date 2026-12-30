import json
from pathlib import Path
import streamlit as st
from dataset import DOCS, QUESTIONS
from retrieval import collect, demo, evaluate, ENGINES, MODES

st.set_page_config(page_title="Vectorlab · Rohit Trimalle", layout="wide",
                   initial_sidebar_state="collapsed")
root = Path(__file__).parent
public = json.loads((root / "scifact-report.json").read_text())
offline = json.loads((root / "report.json").read_text())
engines = public["engines"]
html = st.html
html("""<style>
:root{color-scheme:dark}
.stApp,[data-testid=stHeader]{background:#090e17;color:#eef4ff}
[data-testid=stHeader]{height:2rem}
[data-testid=stAppDeployButton],.stAppDeployButton,[data-testid=stMainMenu]{display:none}
[data-testid=stSidebar]{background:#111a29}
.stMainBlockContainer{max-width:1220px;padding:4.2rem 4.6% 5rem}
.stApp [data-testid=stMarkdownContainer] p,.stApp label,.stApp h3,.stApp h2{color:#dbe6f5}
.stApp [data-testid=stCaptionContainer] p{color:#9aaec7}
.stApp [role=tablist]{gap:26px;border-bottom:1px solid #243043;overflow-x:auto}
.stApp [role=tab] p{font-weight:600;color:#9aaec7;white-space:nowrap}
.stApp [role=tab][aria-selected=true] p,.mint{color:#54e3c4}
.stApp [data-baseweb=tab-highlight]{background:#54e3c4}
.stApp [data-baseweb=select]>div,.stApp button[kind=secondary],.stApp [data-testid=stMetric]{background:#111b2b;color:white;border-color:#2a394d}
.stApp [data-testid=stMetric]{border-radius:12px;padding:14px}
.top,.line,.legend{display:flex;align-items:center;justify-content:space-between;gap:12px}
.top{padding-bottom:15px;border-bottom:1px solid #243043}
.brand{display:flex;align-items:center;font-size:21px;font-weight:750;letter-spacing:-.7px;gap:10px}
.logo{display:flex;align-items:end;gap:3px;transform:skew(-19deg);margin:0 5px}
.logo i{width:6px;height:14px;background:#54e3c4;border-radius:2px}
.logo i:nth-child(2){height:24px}.logo i:last-child{height:19px}
.top a{color:#c3d2e8;text-decoration:none;font-size:14px}
.by,.sub,.axis{color:#9dadc5;font-size:14px;font-weight:400;letter-spacing:0}
.by{border-left:1px solid #354054;padding-left:16px;margin-left:6px}
.title{font-size:clamp(29px,3.5vw,43px);letter-spacing:-1.5px;line-height:1.16;font-weight:700;margin:8px 0}
.tag{font:600 11px monospace;letter-spacing:1.3px;text-transform:uppercase;color:#54e3c4}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.box{background:#101927;border:1px solid #253449;border-radius:15px;padding:20px 23px;color:#eef4ff}
.card{background:linear-gradient(115deg,color-mix(in srgb,var(--c) 9%,#101927),#101927);position:relative}
.name{font-size:16px;font-weight:630}
.big{font-size:clamp(32px,4vw,49px);font-weight:700;letter-spacing:-1.6px;line-height:1.3;color:var(--c);font-variant-numeric:tabular-nums}
.dot{background:var(--c);display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:9px}
.plot{display:grid;grid-template-columns:165px 1fr 80px;align-items:center;gap:0 18px;font-size:15px}
.track{padding:13px 0;background:repeating-linear-gradient(90deg,#2a374b 0 1px,transparent 1px 25%);border-right:1px solid #2a374b}
.bar{height:16px;border-radius:0 5px 5px 0;background:var(--c)}
.axis{display:flex;justify-content:space-between;font-size:12px}
.num{text-align:right;font-variant-numeric:tabular-nums;font-weight:650}
.note{margin-top:15px;padding-top:14px;border-top:1px solid #263448;color:#b6c6dc;font-size:15px}
.flow{display:flex;gap:12px;align-items:center}.flow .box{flex:1;padding:15px}
@media(max-width:760px){
.stMainBlockContainer{padding:4rem 16px 4rem}.by{display:none}
.grid{grid-template-columns:1fr;gap:9px}.box{padding:14px}
.card{display:grid;grid-template-columns:1fr auto;align-items:center;column-gap:4px}
.big{grid-column:2;grid-row:1/3;font-size:30px}.sub,.name{font-size:13px}
.plot{grid-template-columns:94px 1fr 53px;gap:0 7px;font-size:12px}
.axis{font-size:10px}.stApp [role=tablist]{gap:13px}
.stApp [role=tab] p{font-size:13px}.flow{display:grid}.flow>span{transform:rotate(90deg);justify-self:center}
}
button[kind*="primary" i] p,button[kind*="primary" i]{color:#081e20!important;font-weight:650!important}
.stApp [data-testid=stCaptionContainer] p{color:#a6b7ce!important}
</style>""")
html("""<div class="top"><div class="brand"><span class="logo"><i></i><i></i><i></i></span>Vectorlab
<span class="by">Rohit Trimalle</span></div><a href="https://github.com/rohittrimale" target="_blank">GitHub profile ↗</a></div>""")
with st.sidebar:
    st.subheader("Vectorlab")
    st.write("Rohit Trimalle · Retrieval research")
    st.page_link("https://github.com/rohittrimale", label="GitHub profile")
    st.download_button("SciFact results", json.dumps(public, indent=2), "scifact-report.json")
    st.download_button("Offline results", json.dumps(offline, indent=2), "report.json")

colors = ["#89acff", "#ff8e89", "#54e3c4"]
names = ["No filter", "Wrong filter", "Corrected score"]
rules = ["All top 10 candidates", "Distance ≥ 0.70", "1 − distance ≥ 0.70"]
quality = engines["USearch"]["quality"]


def chart(labels, values, maximum, fmt, palette=colors):
    rows = ""
    for label, value, color in zip(labels, values, palette):
        rows += f"""<div>{label}</div><div class="track"><div class="bar" style="--c:{color};width:{100*value/maximum}%"></div></div>
        <div class="num" style="color:{color}">{fmt(value)}</div>"""
    ticks = "".join(f"<span>{fmt(maximum*i/4).replace('.00%', '%')}</span>" for i in range(5))
    return f'<div class="plot">{rows}<div></div><div class="axis">{ticks}</div></div>'


overview, workspace, performance, play, method = st.tabs(["Benchmark", "Search lab", "Engines", "Playground", "Method"])
with workspace:
    from studio import studio
    studio()
with overview:
    html("""<div class="tag">SciFact &nbsp; / &nbsp; Measured CPU run</div>
    <div class="title">Same ranking, opposite scores</div>
    <div class="sub">MiniLM-L6-v2 &nbsp; · &nbsp; 5,183 documents &nbsp; · &nbsp; 300 queries &nbsp; · &nbsp; Exact search</div>""")
    cards = ""
    for mode, label, rule, color in zip(MODES, names, rules, colors):
        cards += f"""<div class="box card" style="--c:{color}"><div class="name"><span class="dot"></span>{label}</div>
        <div class="big">{quality[mode]['recall']:.2%}</div><div class="sub">Recall@10 · {rule}</div></div>"""
    html(f'<div class="grid">{cards}</div>')
    metric = st.radio("Compare USearch filters", ["Recall@10", "Precision@10", "nDCG@10", "Mean kept"],
                      horizontal=True, label_visibility="collapsed")
    key = {"Recall@10":"recall", "Precision@10":"precision", "nDCG@10":"ndcg", "Mean kept":"returned"}[metric]
    values = [quality[m][key] for m in MODES]
    scale = {"precision":.1, "returned":10}.get(key, 1)
    fmt = (lambda x: f"{x:.2f}") if key in ["ndcg","returned"] else (lambda x: f"{x:.2%}")
    html(f"""<div class="box"><div class="line"><b>USearch · {metric}</b><span class="sub">Cutoff 0.70</span></div>
    {chart(names, values, scale, fmt)}
    <div class="note"><b class="mint">Why it matters</b> &nbsp; The raw filter favors distant matches. Correcting it restores agreement with FAISS and NumPy, but the cutoff still costs 60.47 percentage points of recall.</div></div>""")
    with st.expander("All measured scores · 3 engines × 3 filters"):
        st.dataframe([dict(engine=n, mode=m, **v["quality"][m]) for n,v in engines.items() for m in MODES], hide_index=True)
        st.download_button("Download SciFact results", json.dumps(public, indent=2), "scifact-report.json", key="public")


with performance:
    html('<div class="title">Engine performance</div><div class="sub">SciFact · 300 warm searches per engine · Lower is faster</div>')
    stat = st.radio("Latency", ["Median", "p95"], horizontal=True)
    times = [v["median_ms" if stat == "Median" else "p95_ms"] for v in engines.values()]
    html('<div class="box"><b>Full retrieval · milliseconds</b>' +
         chart(ENGINES, times, 12, lambda x: f"{x:.2f}", ["#89acff"]*3) +
         '<div class="note">100% top-10 set overlap with NumPy across all 300 queries. Overlap ignores ordering.</div></div>')
    st.write("NumPy returns unsorted scores. The indexes also order results. Timings exclude embedding, shared sorting and filtering. CPU load and wrapper overhead affect this small run.")
    st.caption("AMD Ryzen 5 3500U · 7,961,088 bytes for document vectors alone. Index memory was not measured.")
    with st.expander("Offline teaching run · 18 passages"):
        st.dataframe(offline["measurements"], hide_index=True)
        st.caption(offline["caveat"] + " Latency in microseconds. RSS in bytes.")

with play:
    html('<div class="tag">Interactive demo · Separate from SciFact</div><div class="title">Retrieval playground</div>')
    left, right = st.columns(2)
    threshold = left.slider("Minimum similarity", -1., 1., .7, .05)
    k = right.slider("Top k · text search only", 1, len(DOCS), 3)
    st.caption("Query [1, 0] · A is identical, B is a partial match and C is perpendicular. Higher distance means farther away.")
    trial = demo()
    boxes = ""
    for idx, (engine, title, field) in enumerate([("NumPy", "NumPy / FAISS", "raw"),
                                                  ("USearch", "USearch · raw", "raw"),
                                                  ("USearch", "USearch · corrected", "score")]):
        body = f'<div class="box"><b>{title}</b>'
        for row, label in zip(trial[engine], ["A [1, 0]", "B [0.6, 0.8]", "C [0, 1]"]):
            x = row[field]
            status, color = ("KEEP",colors[2]) if x >= threshold else ("DROP",colors[1])
            body += f'<div class="line note"><span>{label}</span><span>{x:.2f} &nbsp; <b style="color:{color}">{status}</b></span></div>'
        boxes += body + "</div>"
    html('<div class="grid">' + boxes + '</div>')
    st.write(f"At {threshold:.2f}, the raw rule keeps distances ≥ {threshold:.2f}. The corrected rule keeps distances ≤ {1-threshold:.2f}.")
    with st.expander("Inspect all engine outputs"):
        st.json(trial)
    st.subheader("Text retrieval · USearch recall")
    st.caption("6 questions · 18 passages · normalized word counts. Try 0.45 to admit more partial matches.")
    result = evaluate(collect(), k, threshold)
    for col, row, label in zip(st.columns(3), result["summary"][-3:], names):
        col.metric(label, f"{row['recall']:.1%}")
    q = st.selectbox("Trace a question", QUESTIONS)
    view = st.radio("Filter", MODES, horizontal=True, index=2)
    for r in result["details"]:
        if r["query"] == q and r["engine"] == "USearch" and r["mode"] == view:
            status = ":green[KEEP]" if r["kept"] else ":red[DROP]"
            st.write(f"{status}  **{r['passage']}**")
            st.caption(f"Rank {r['rank']} · distance {r['raw']:.4f} · similarity {r['score']:.4f} · relevant: {r['relevant']}")
    with st.expander("All engine scores and candidate decisions"):
        st.dataframe(result["summary"], hide_index=True)
        st.dataframe([r for r in result["details"] if r["query"] == q], hide_index=True)
    st.download_button("Download current evaluation", json.dumps(dict(k=k, threshold=threshold, **result)),
                       "evaluation.json", "application/json")

with method:
    html('<div class="title">How the benchmark works</div>')
    steps = [("SciFact", "5,183 abstracts"), ("MiniLM", "384 dimensions"), ("Exact search", "3 engines"), ("Filter", "Top 10 first"), ("Evaluate", "339 positives")]
    html('<div class="flow">' + '<span class="mint">→</span>'.join(
        f'<div class="box"><b>{title}</b><div class="sub">{desc}</div></div>' for title,desc in steps) + '</div>')
    st.subheader("One set of vectors")
    st.write("The encoder reads each title and abstract together, truncating at 256 tokens. It encodes 300 test claims separately. All engines use the same unit-length float32 vectors.")
    st.write("NumPy and FAISS IndexFlatIP return similarity. USearch cos returns distance. Convert with similarity = 1 − distance before applying the same minimum score.")
    st.subheader("How to read the scores")
    st.write("Rank all documents by similarity, breaking ties at six decimals by document ID position. Filter the first ten without backfilling. The 0.70 cutoff was fixed before testing.")
    st.write("Precision divides hits by ten. Recall divides by known positives for each claim. Binary nDCG rewards relevant passages near the top. All three are averaged across queries. Unjudged documents count as nonrelevant.")
    st.caption("This evaluates retrieval only. The playground uses separate offline examples and never changes the saved public measurements.")
    st.markdown("[SciFact dataset](https://github.com/allenai/scifact) · [BEIR](https://github.com/beir-cellar/beir) · [MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)")
    st.json(public, expanded=False)





