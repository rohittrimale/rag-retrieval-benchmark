"""Each question's three associated passages are its binary relevance labels."""
import re
import numpy as np

CASES = [
    ("reset account password", [
        "Reset account password by email",
        "Change password in account settings",
        "Use the recovery link to regain access"]),
    ("download monthly invoice", [
        "Download monthly invoice from billing",
        "Select invoice then download PDF",
        "Find past receipts in payment history"]),
    ("cancel subscription renewal", [
        "Cancel subscription renewal in settings",
        "Disable automatic subscription payments",
        "End your plan before the next billing cycle"]),
    ("track package delivery", [
        "Track package delivery online",
        "Check delivery status with your tracking number",
        "Follow the shipment link in your dispatch email"]),
    ("update delivery address", [
        "Update delivery address before dispatch",
        "Edit address in account settings",
        "Change shipping destination at checkout"]),
    ("request payment refund", [
        "Request payment refund online",
        "Select a payment and choose refund",
        "Contact support for a charge reversal"]),
]
QUESTIONS = [q for q, _ in CASES]
DOCS = [doc for _, docs in CASES for doc in docs]
LABELS = [set(range(i * 3, i * 3 + 3)) for i in range(len(CASES))]
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def normalize(values):
    x = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("Expected finite, nonzero vectors")
    return np.ascontiguousarray(x / norms)


def vectors(semantic=False):
    texts = DOCS + QUESTIONS
    if semantic:
        from sentence_transformers import SentenceTransformer
        raw = SentenceTransformer(MODEL, device="cpu").encode(texts)
    else:
        tokens = [re.findall(r"[a-z]+", text.lower()) for text in texts]
        vocab = sorted(set().union(*tokens))
        raw = [[row.count(word) for word in vocab] for row in tokens]
    x = normalize(raw)
    return x[:len(DOCS)], x[len(DOCS):]
