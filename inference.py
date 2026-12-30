"""Local inference only. JSON lines across a private subprocess pipe."""
import json
import os
import sys
from models import prepare


def serve():
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from sentence_transformers import SentenceTransformer, CrossEncoder
    torch.set_num_threads(3)
    models = {}
    for line in sys.stdin:
        try:
            name, inputs = json.loads(line)
            cross = name == "TinyBERT"
            if os.environ.get("VECTORLAB_CLOUD") == "1" and name not in models:
                models.clear()
            if name not in models:
                cls = CrossEncoder if cross else SentenceTransformer
                models[name] = cls(prepare(name), device="cpu", local_files_only=True)
            model = models[name]
            if cross:
                result = model.predict([tuple(x) for x in inputs], batch_size=8,
                                       activation_fn=torch.nn.Identity(), show_progress_bar=False)
            else:
                result = model.encode(inputs, normalize_embeddings=True, batch_size=8, show_progress_bar=False)
            print(json.dumps(result.tolist()), flush=True)
        except Exception as exc:
            print(json.dumps({"error": type(exc).__name__ + ": " + str(exc)[:200]}), flush=True)
        finally:
            line = inputs = result = None


if __name__ == "__main__":
    serve()

