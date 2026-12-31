"""Add top-32 navigation to a verified local Witness 0.1.0 inspection. No model call."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile

from .growpatch_witness.page import TEMPLATE

METHODS = ("return", "matched", "warning", "quality", "gradient", "outer")
CSS = """
#walk{display:flex;flex-wrap:wrap;align-items:center;gap:9px 14px;margin:15px 0;
  padding:13px 15px;border-radius:10px;background:#182824;border:1px solid #385146}
#walk .rail{display:flex;align-items:center;gap:8px}
#walk button{font-size:14px;font-weight:600}
#walk button:disabled{color:#a8b7af;border-color:#45534b;cursor:default}
#walk #start{background:#86ecd2;color:#09251e;border-color:#86ecd2}
#walk #now{font-size:14px;color:#d4e1db;min-width:120px;margin-left:auto}
#walk progress{width:100%;height:6px;accent-color:#86ecd2}
@media(max-width:780px){#walk #now{margin-left:0}#walk{padding:11px}}
@media print{#walk{display:none}}
"""
TOOLBAR = """
<div id="walk" role="group" aria-label="Individual positions in priority order">
<button type="button" id="start">Go to first site</button>
<div class="rail"><button type="button" id="prev" disabled>Previous</button>
<button type="button" id="next">Next</button></div>
<span role="status" id="now" aria-live="polite"></span>
<progress id="track" aria-label="Position in selected ranking" value="0" max="32"></progress>
</div>
"""
JS = """
const paths = __PATHS__;
const nSites = paths.return.length;
function displayStep(){
  const list=paths[state.method], k=list.indexOf(slot());
  el("now").textContent=k<0 ? "Outside top "+nSites : "Site "+(k+1)+" of "+nSites;
  el("track").max=nSites;el("track").value=k+1;
  el("prev").disabled=k<=0;el("next").disabled=k<0||k>=nSites-1;
}
function visit(offset){
  const list=paths[state.method], k=list.indexOf(slot());
  const ix=list[offset===0 ? 0 : clamp(k+offset,0,nSites-1)];
  shift(8+Math.floor(ix/65),8+(ix%65));
}
el("start").addEventListener("click",()=>visit(0));
el("next").addEventListener("click",()=>visit(1));
el("prev").addEventListener("click",()=>visit(-1));
for(const c of canvas){
  c.addEventListener("keydown",e=>{
    if(e.key==="PageDown"||e.key==="PageUp"){
      e.preventDefault();visit(e.key==="PageDown"?1:-1);
    }
  });
}
"""


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def select(maps, n):
    check(type(n) is int and 1 <= n <= 3096 and set(maps) == set(METHODS), "rank layout")
    result = {}
    valid = None
    for method in METHODS:
        ranks = maps[method]
        check(isinstance(ranks, list) and len(ranks) == 65**2 and
              all(type(x) is int and 0 <= x <= n for x in ranks), "bad value")
        ix = [j for j, r in enumerate(ranks) if r]
        check(len(ix) == n and {ranks[j] for j in ix} == set(range(1, n+1)), "rank permutation")
        check(valid is None or valid == ix, "support disagreement")
        valid = ix
        result[method] = sorted(ix, key=ranks.__getitem__, reverse=True)[:32]
    return result


def render(page, meta):
    before, after = TEMPLATE.split("__PAYLOAD__")
    s = page.decode("utf8")
    check(s.startswith(before) and s.endswith(after), "unsupported viewer")
    payload = s[len(before):-len(after)]
    check("<" not in payload, "unexpected markup")
    data = json.loads(payload)
    check(data["record"] == meta and meta["version"] == "0.1.0", "unmatched review")
    paths = select(data["rank"], meta["eligible"])
    flags = data["flags"]
    check(len(flags) == 65**2 and all(type(x) is int and x in (0, 1) for x in flags)
          and sum(flags) == meta["flagged"], "warning map")
    out = io.StringIO()
    c = csv.writer(out, lineterminator="\n")
    c.writerow(("method", "rank", "row", "column", "warning"))
    for method, indexes in paths.items():
        for i, j in enumerate(indexes, 1):
            c.writerow((method, i, 32 + j//65, 32 + j%65, flags[j]))
    html = TEMPLATE
    changes = (
        ("</style>", CSS+"\n</style>"),
        ('<div class="grid">', TOOLBAR+'<div class="grid">'),
        ('<label>Window <select', '<label>Ranking <select'),
        ('Choose a window ranking', 'Choose the ranking for the window and individual sites'),
        ('Start at the outlined 9 × 9 window. Follow both traces through the same CT sections.',
         'Inspect the outlined window or step through up to 32 sites. '
         'Use Page Down and Page Up on a plot. Both CT sections follow the cursor.'),
        ("function render(){", JS.replace("__PATHS__", json.dumps(paths))+
         "\nfunction render(){\n  displayStep();"),
    )
    for anchor, replacement in changes:
        check(html.count(anchor) == 1, "template changed")
        html = html.replace(anchor, replacement)
    return html.replace("__PAYLOAD__", payload).encode("utf8"), out.getvalue().encode("utf8")


def create(folder, output, expected):
    check(re.fullmatch(r"[0-9a-f]{64}", expected or ""), "saved review SHA-256 required")
    check(not output.is_symlink() and not output.exists() and not folder.is_symlink() and
          not output.resolve().is_relative_to(folder.resolve()), "use a new sibling output")
    def read(name):
        f = folder / name
        check(not f.is_symlink() and f.is_file(), name)
        return f.read_bytes()

    receipt = read("review.json")
    check(digest(receipt) == expected, "review changed")
    meta = json.loads(receipt)
    hashes = meta.pop("files")
    check(set(hashes) == {"return.tif", "matched.tif", "review.html"}, "inventory")
    files = {k: read(k) for k in hashes}
    check(all(digest(v) == hashes[k] for k, v in files.items()), "file changed")
    html, rows = render(files["review.html"], meta)
    content = {"walk.html": html, "sites.csv": rows}
    report = {"source_review_sha256": expected, "sites_per_method": min(meta["eligible"], 32),
              "simulation": meta["simulation"], "files": {k: digest(v) for k, v in content.items()}}
    content["walk.json"] = (json.dumps(report, sort_keys=True, indent=2)+"\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sites-") as d:
        stage = Path(d) / "walk"
        stage.mkdir(mode=0o700)
        for k, b in content.items():
            (stage / k).write_bytes(b)
        check(not output.is_symlink() and not output.exists(), "destination exists")
        stage.rename(output)
    return digest(content["walk.json"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expected", required=True, help="Saved SHA-256 of review.json")
    args = p.parse_args()
    print(create(args.review, args.output, args.expected))
