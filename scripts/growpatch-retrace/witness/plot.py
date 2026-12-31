"""Render an accessible, standalone comparison using the published count tables."""
import argparse
from html import escape
from pathlib import Path
from . import audit as a

DARK = "#132f3c"
SUB = "#405b69"
ACCENT = "#006f69"
GOLD = "#955021"
BLUE = "#43658d"
PALE = "#e4ecec"
NAMES = {
    "return": "Return paths", "matched": "Matched", "warning": "Disagreement",
    "quality": "Quality", "gradient": "CT gradient", "outer": "Outer radius",
    "ct": "Ordinary", "order": "Bounded", "band": "Band alone",
}
INK = {"return": ACCENT, "matched": BLUE, "warning": GOLD}


def generate():
    panels = [v for v in a.old.read(a.EVIDENCE / "inspection.csv")
              if v["group"] == "all" and v["budget"] == "panel"]
    charts = [v for v in a.old.read(a.EVIDENCE / "growth.csv") if v["group"] == "all"]
    a.require([v["method"] for v in panels] == list(a.METHODS), "inspection order")
    a.require([v["method"] for v in charts] == list(a.GROWTH), "chart order")
    first = panels[0]
    affected = int(first["affected"])
    available = int(first["available"])
    max_view = max(int(v["other"]) for v in panels)
    desc = ["All values count repeated probes on P.Herc. Paris 4."]
    for v in panels:
        desc.append(f'{NAMES[v["method"]]} brought {v["other"]} wrong positions into '
                    f'view across {v["hits"]} starts.')
    for v in charts:
        desc.append(f'{NAMES[v["method"]]} left {v["other"]} wrong positions and '
                    f'{v["strict"]} connected to the correct sheet.')
    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="918" '
               'viewBox="0 0 1080 918" role="img" aria-labelledby="title description">',
               '<title id="title">One inspection window and whole-chart selection</title>',
               '<desc id="description">'+escape(" ".join(desc))+'</desc>',
               '<rect width="1080" height="918" fill="#ffffff"/>',
               '<g font-family="DejaVu Sans, Arial, sans-serif">']

    def text(x, y, s, size=17, color=DARK, weight=400, anchor="start"):
        content.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                       f'fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def rect(x, y, w, h, color):
        content.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def bar(x, y, val, den, width, ink):
        rect(x, y-12, width, 12, PALE)
        rect(x, y-12, round(width * val / den, 2), 12, ink)
        text(x+width+14, y, f"{val:,}", 18, ink, 700)

    rect(0, 0, 1080, 7, ACCENT)
    text(40, 44, "GROWPATCH   /   P.HERC. PARIS 4   /   58 CT CUBES", 16, ACCENT, 700)
    text(40, 88, "Which errors come into view on the first screen?", 32, DARK, 700)
    text(40, 124, f'One 9 × 9 window per assigned start. {affected} of {first["starts"]} starts '
         f'contained at least one wrong-sheet position.', 17, SUB)
    text(40, 152, f'{available:,} wrong positions in total. More errors in view and more affected starts reached are better.', 17, SUB)
    text(40, 197, "Window rule", 16, SUB, 700)
    text(245, 197, "Wrong in view", 16, SUB, 700)
    text(565, 197, "Starts reached", 16, SUB, 700)
    text(1035, 197, "Sites reviewed", 16, SUB, 700, "end")
    rect(40, 209, 1000, 1, "#adc0c6")
    for i, v in enumerate(panels):
        name, y = v["method"], 245 + 42*i
        c = INK.get(name, SUB)
        text(40, y, NAMES[name], 18, c, 700 if name in INK else 400)
        bar(245, y, int(v["other"]), max_view, 185, c)
        bar(565, y, int(v["hits"]), affected, 188, c)
        text(1035, y, f'{int(v["seen"]):,}', 18, DARK, 400, "end")
    text(40, 495, f'Bar limits are 0 to {max_view:,} positions and 0 to {affected} starts. Each window can include gaps.', 16, SUB)
    rect(0, 526, 1080, 392, "#f2f6f6")
    text(40, 577, "Would choosing a different chart help?", 29, DARK, 700)
    text(40, 609, "A separate test on the same starts. Fewer wrong returns and more connected correct returns are better.", 17, SUB)
    for x, s in ((40, "Chart rule"), (408, "Wrong"), (608, "Connected"), (828, "Missing"), (1035, "Unknown ID")):
        text(x, 652, s, 16, SUB, 700, "start" if x == 40 else "end")
    rect(40, 665, 1000, 1, "#adc0c6")
    for i, v in enumerate(charts):
        name, y = v["method"], 698 + 35*i
        text(40, y, NAMES[name], 18, INK.get(name, DARK), 700 if name in INK else 400)
        for x, k in ((408, "other"), (608, "strict"), (828, "missing"), (1035, "unknown")):
            text(x, y, f'{int(v[k]):,}', 18, DARK, 400, "end")
    text(40, 886, "Detached returns are listed separately in growth.csv. Two attempts had no seed. No chart was edited.", 16, SUB)
    content.append("</g></svg>")
    return ("\n".join(content)+"\n").encode("utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    with args.file.open("xb") as f:
        f.write(generate())
