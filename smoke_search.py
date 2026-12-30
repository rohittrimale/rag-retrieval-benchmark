"""Run the sample-only Streamlit search path with the real worker."""
import os
from streamlit.testing.v1 import AppTest

os.environ["VECTORLAB_SAMPLE_ONLY"] = "1"
page = AppTest.from_file("dashboard.py", default_timeout=300).run()
assert not page.exception and not page.get("file_uploader")
next(x for x in page.text_input if x.label == "Ask a question").set_value("How do I request a refund?")
next(x for x in page.button if x.label == "Search passages").click().run()
assert not page.exception and not page.error
query, model, scores = page.session_state["lab_results"]
assert len(scores) == 5 and scores["MiniLM L6"].argmax() in (15, 16, 17)
print("Sample-only search passed", model, list(scores))
