from pathlib import Path
import subprocess

MODELS = {
    "MiniLM L6": ("model", "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "MiniLM L3": ("l3", "sentence-transformers/paraphrase-MiniLM-L3-v2", "4ca70771034acceecb2e72475f72050fcdde4ddc"),
    "TinyBERT": ("cross", "cross-encoder/ms-marco-TinyBERT-L-2-v2", "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"),
}


def prepare(name):
    folder, repo, rev = MODELS[name]
    files = "model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt"
    if folder != "cross":
        files += " modules.json config_sentence_transformers.json sentence_bert_config.json 1_Pooling/config.json"
    root = Path(__file__).parent / ".cache" / folder
    for f in files.split():
        path = root / f
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            subprocess.run(["curl", "-fsSL", "--retry", "3", f"https://huggingface.co/{repo}/resolve/{rev}/{f}", "-o", str(tmp)], check=True)
            tmp.replace(path)
    return str(root)


if __name__ == "__main__":
    for key in MODELS:
        print(prepare(key), flush=True)
