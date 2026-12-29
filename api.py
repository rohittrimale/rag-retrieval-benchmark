from fastapi import FastAPI, Query
from dataset import DOCS
from retrieval import collect, demo, evaluate

app = FastAPI(title="Retrieval Lab")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/demo")
def example():
    return demo()


@app.get("/evaluate")
def evaluation(k: int = Query(3, ge=1, le=len(DOCS)),
               threshold: float = Query(.7, ge=-1, le=1)):
    return dict(k=k, threshold=threshold, **evaluate(collect(), k, threshold))
