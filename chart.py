"""Generate a share card from the saved offline run."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

report = json.loads(Path("report.json").read_text(encoding="utf8"))
rows = {r["mode"]: r for r in report["summary"] if r["engine"] == "USearch"}
assert report["embedding"] == "word counts" and report["k"] == 3 and report["threshold"] == .7
card = Image.new("RGB", (1440, 900), "#101c32")
draw = ImageDraw.Draw(card)
mint, pale, white = "#5de2bf", "#bacbe5", "#f6f9ff"


def label(x, y, text, size, color=white, bold=False):
    font = "arialbd.ttf" if bold else "arial.ttf"
    try:
        face = ImageFont.truetype(font, size)
    except OSError:
        face = ImageFont.load_default(size=size)
    draw.text((x, y), text, font=face, fill=color)


label(80, 58, "ROHIT TRIMALLE    /    RETRIEVAL LAB                                       01    /    COSINE", 28, mint, True)
label(76, 137, "Same ranking, opposite scores", 76, white, True)
label(80, 248, "USearch recall@3   /   6 questions   /   18 passages   /   normalized word counts", 33, pale)
for i, (mode, title, color) in enumerate([
        ("unfiltered", "No cutoff", "#91afff"),
        ("raw", "Distance ≥ 0.70", "#ffa58d"),
        ("aware", "1 − distance ≥ 0.70", mint)]):
    y = 365 + i * 112
    value = rows[mode]["recall"]
    label(80, y, title, 34, white, True)
    draw.rounded_rectangle((455, y, 1175, y+45), 10, "#233651")
    draw.rounded_rectangle((455, y, 455+720*value, y+45), 10, color)
    label(1210, y-4, f"{value:.1%}", 40, color, True)
draw.line((80, 709, 1360, 709), fill="#465675", width=2)
label(80, 753, "Cosine distance is smallest for the closest match.", 39, white, True)
label(80, 819, "Converting the score helped. The cutoff still cost recall on this small example.", 30, pale)
card.save("retrieval.png")
