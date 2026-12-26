"""Guided review of a regional CT trace. Replay every decision against the same scan.

python -m scrollphase.guided create TRACE CT review.html
python -m scrollphase.guided verify TRACE CT review.json --rules corrections.json
"""

from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .browser_cut import SOLVER
from .correct import load_inputs, load_json, resolve, template
from .impact import Review, locate
from .inspector import BODY, UI
from .repairs import audit, repair
from .review_volume import build_packet, graph_document
from .volume import write_json

SCHEMA = "scrollphase/guidance/1"
HISTORY = "scrollphase/history/1"


def dumps(obj):
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, ensure_ascii=True, separators=(",", ":")
    )


def section(a, b, m, n):
    """XYZ frame of an oblique section through the two CT measurements.

    Positive horizontal axis goes from A to B. The vertical reference is the
    average sign-aligned normal projected off the chord. In the axial case
    we select the most perpendicular coordinate direction deterministically.
    Rows are orthonormal. Every tilt keeps both measured positions fixed.
    """

    def unit(x):
        r = np.linalg.norm(x)
        if not r > 1.0e-7 or not np.isfinite(r):
            raise ValueError("degenerate section")
        return x / r

    a, b, m, n = (np.asarray(x, dtype="d") for x in (a, b, m, n))
    if any(x.shape != (3,) for x in (a, b, m, n)):
        raise ValueError("section geometry")
    e = unit(b - a)
    m, n = unit(m), unit(n)
    c = unit(m + n if m @ n >= 0 else m - n)
    y = c - e * (c @ e)
    fallback = np.linalg.norm(y) < 0.08
    if fallback:
        t = np.eye(3)[np.argmin(abs(e))]
        y = t - e * (t @ e)
    y = unit(y)
    z = unit(np.cross(e, y))
    return dict(
        center=((a + b) / 2).tolist(),
        axes=[e.tolist(), y.tolist(), z.tolist()],
        span=float(np.linalg.norm(b - a)),
        fallback=bool(fallback),
    )


def prepare(src):
    record, data, labels, vol, nearest, w = src
    if "group" not in data or graph_document(data, w) is None:
        raise ValueError("use a local regional trace with --refine-paris4")
    plan = locate(data, labels, nearest, w, limit=48)
    frames = []
    # Match the actual precision of the preview, including its point markers.
    p = data["frame"].points[:, ::-1].astype("<f4")
    normals = data["frame"].normal[:, ::-1]
    used = set()
    for item in plan:
        views = []
        for x in item["checks"]:
            a, b = x["a"], x["b"]
            if data["extrapolated"][a] or data["extrapolated"][b]:
                raise ValueError("unmeasured guidance check")
            if tuple(data["group"][[a, b]]) != (item["u"], item["v"]):
                raise ValueError("mismatched region pair")
            views.append(section(p[a], p[b], normals[a], normals[b]))
            used.update([a, b])
        frames.append(views)
    base = template(data)
    # Use discrete choices + CT geometry, independent of reporting precision.
    steps = [
        dict(
            number=q["number"],
            u=q["u"],
            v=q["v"],
            delta=q["delta"],
            checks=[[c["a"], c["b"]] for c in q["checks"]],
        )
        for q in plan
    ]
    stepsig = hashlib.sha256(
        dumps([SCHEMA, base, steps, record["settings"]["voxel_um"]]).encode("ascii")
    )
    stepsig.update(np.ascontiguousarray(normals[sorted(used)], "<f8").tobytes())
    return dict(
        schema=SCHEMA,
        identity=stepsig.hexdigest(),
        template=base,
        plan=plan,
        frames=frames,
    )


def receipt(review, g):
    """Include automatic skips up to (but excluding) the next eligible query."""
    review.question()
    return dict(
        format=HISTORY,
        identity=g["identity"],
        basis=g["template"]["basis"],
        asked=[
            {k: v for k, v in row.items() if k != "distance"} for row in review.asked
        ],
        skipped=review.skipped.copy(),
        equations=review.points(),
    )


def replay(src, g, obj):
    if (
        not isinstance(obj, dict)
        or obj.get("format") != HISTORY
        or g["identity"] != obj.get("identity")
    ):
        raise ValueError("different review or trace")
    answers = obj.get("asked")
    if not isinstance(answers, list) or len(answers) > sum(
        len(r["checks"]) for r in g["plan"]
    ):
        raise ValueError("review length")
    data = src[1]
    review = Review(data["problem"], data["rank"], src[-1], g["plan"])
    for answer in answers:
        if not isinstance(answer, dict) or "same" not in answer:
            raise ValueError("answer format")
        review.respond(answer["same"])
    if dumps(receipt(review, g)) != dumps(obj):
        raise ValueError("replayed decisions disagree with the log")
    rules = dict(g["template"], equations=review.points())
    changed = 0
    if review.points():
        eq, _ = resolve(data, rules)
        if eq != review.equations():
            raise ValueError("wrong rule points")
        result = repair(review.p, review.initial, eq, review.w)
        audit(review.p, review.initial, eq, review.w, result)
        if not np.array_equal(result.rank, review.rank):
            raise ValueError("replay disagrees with accepted edits")
        changed = int(result.stats["weight"])
    return review, rules, changed


def verify(trace, source, history, destination=None):
    obj = load_json(history)
    src = load_inputs(trace, source)
    g = prepare(src)
    review, rules, changed = replay(src, g, obj)
    if destination is not None and review.points():
        write_json(Path(destination), rules)
    return dict(
        verified=True,
        identity=g["identity"],
        answers=len(review.asked),
        ignored=len(review.skipped),
        unsure=sum(r["same"] is None for r in review.asked),
        vetoes=sum(r["action"] == "veto" for r in review.asked),
        equations=len(review.accepted),
        changed_voxels=changed,
        ended=review.question() is None,
        rules=str(destination) if destination is not None and review.points() else None,
    )


def packet(src):
    g = prepare(src)
    p = build_packet(src, suggest=0)
    p["guide"] = {k: v for k, v in g.items() if k != "template"}
    return p


def html(p):
    # The inspector owns the shared CT slice renderer. Fail loudly if its
    # initialization or markup changes instead of embedding a partial viewer.
    def split(text, anchor):
        if text.count(anchor) != 1:
            raise RuntimeError("CT viewer template changed")
        return text.split(anchor)

    shell = (
        split(BODY, "<main>")[0]
        .replace("Follow a sheet", "Trace the contact")
        .replace("Review a sheet", "Trace the contact")
    )
    shell = shell.replace("</style>", STYLE + "</style>").replace(
        "CT review", "Guided review"
    )
    shell = shell.replace(
        'id="zoom"', 'id="zoom" aria-label="Orthogonal zoom"'
    ).replace(">Zoom <select", ">Slices <select")
    shell = shell.replace(">Preview</button>", ">Updated</button>")
    common = split(UI, "function message(")[0]
    common = common.replace(
        'if(e.key==="a" || e.key==="b"){e.preventDefault();pick(e.key);}', ""
    )
    common = common.replace("function paint(){", "function paintSlices(){")
    startup = split(split(UI, "async function start(){")[1], "bind();refreshForm();")[0]
    js = common + CLIENT + "\nasync function openReview(){" + startup + START
    text = (
        dumps(p).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    )
    return (
        shell
        + FORM
        + '\n<script id="data" type="application/json">'
        + text
        + "</script>\n<script>\n"
        + SOLVER
        + "\n"
        + js
        + "\n</script></body></html>"
    )


def create(trace, source, dest):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    p = packet(load_inputs(trace, source))
    doc = html(p).encode("utf8")
    with dest.open("xb") as f:
        f.write(doc)
    return dict(
        identity=p["guide"]["identity"],
        ct=p["template"]["ct"],
        basis=p["template"]["basis"],
        proposals=len(p["guide"]["plan"]),
        output=str(dest),
        bytes=len(doc),
    )


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    for key in ("create", "verify"):
        p = sub.add_parser(key)
        p.add_argument("trace", type=Path)
        p.add_argument("ct", type=Path)
        if key == "create":
            p.add_argument("html", type=Path)
        else:
            p.add_argument("history", type=Path)
            p.add_argument(
                "--rules",
                type=Path,
                help="new corrections JSON if at least one equation was accepted",
            )
    args = parser.parse_args(argv)
    try:
        result = (
            create(args.trace, args.ct, args.html)
            if args.task == "create"
            else verify(args.trace, args.ct, args.history, args.rules)
        )
    except (KeyError, ValueError, RuntimeError, OSError) as e:
        parser.error(str(e))
    print(dumps(result))


STYLE = r"""
/* The long section and answer stay together at every viewport. */
:root{--dim:#243238}
body{max-width:1610px}
header{padding:17px 0 14px}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(292px,346px);gap:16px}
article{min-width:0}
h1{font-size:clamp(23px,2.2vw,32px)}
.toolbar{padding:12px 0}
#sectionFrame{border-color:#53646b;position:relative}
#through{aspect-ratio:2.5/1;max-width:none;width:100%;image-rendering:auto;touch-action:pan-y}
.fighead{display:flex;gap:8px;align-items:center}
.fighead .unit{font-weight:400}
.unit{color:#b6cbd2;font:12px var(--mono)}
#degrees{color:var(--sea);min-width:39px;text-align:right}
#rotor{padding:6px 12px 10px}
#rotor label{flex:1;display:flex}
#angle{width:100%;min-width:48px}
#span{font:12px var(--mono)}
#pitch{min-width:0}
#marks{min-height:20px;accent-color:var(--sea);cursor:pointer}
#sectionFrame .caption{align-items:center;font-size:12px;padding:5px 13px 1px}
#side{display:block;width:100%;min-width:0}
#side h2{margin:12px 0 5px;font-size:clamp(19px,1.56vw,24px);font-weight:560;line-height:1.24;letter-spacing:-.02em}
#decision{padding:17px}
#counter{color:var(--sea);font:600 11px var(--mono);letter-spacing:.09em;text-transform:uppercase}
#stage{color:var(--gray);font:12px var(--mono)}
#choices{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:13px 0 8px}
#choices button{padding:10px 5px;font-size:14px;min-height:44px}
#same,#different{background:var(--sea);color:#092621;border-color:var(--sea);font-weight:650}
#same:hover,#different:hover{background:#b4f8de}
#choices #unsure{grid-column:1/-1;background:#202e34}
#side .sub{font-size:12px}
#decision .msg{margin-top:10px;line-height:1.4;font-size:13px}
#undo{font-size:13px}
#impact{margin-top:8px}
#readout{display:flex;justify-content:space-between;gap:10px;align-items:center;margin:8px 0 6px;flex-wrap:wrap;color:var(--gray)}
#toggle{font-size:13px}
#history{max-height:175px;overflow:auto;overflow-wrap:anywhere}
#history li{font:12px/1.7 var(--mono);color:var(--gray)}
#side .card+.card{margin-top:12px}
#save,#download,#load{min-height:38px}
#basisNote{font-size:12px}
#scene{font-size:13px}
#cutTitle{margin-top:12px;margin-bottom:9px}
#cutTitle h2{font-size:15px}
#which{font-weight:600}
#cutTitle span{color:var(--gray);font-size:12px}
#outcome{font-size:12px;color:var(--gold);line-height:1.5}
#contactHint{min-height:20px}
#missing{min-height:120px;padding:25px}
#what{font-size:13px}
#side .point{grid-template-columns:46px minmax(0,1fr)}
#side .point button{min-width:38px}
#side #undo{padding-inline:9px}
#side .detailsline{margin-top:5px;line-height:1.55}
#side #resume{min-width:0}
#displayState{color:var(--gray);font-size:12px}
#displayState.warn{color:var(--gold)}
#app[data-view=proposal] #sectionFrame{border-color:var(--gold)}
#app[data-view=proposal] #counter{color:var(--gold)}
#cutTitle,#planes,#readout{grid-column:1;min-width:0}
#side{grid-column:2;grid-row:1/3}
#context{grid-column:1;grid-row:2}
main{align-items:start;grid-template-rows:auto 1fr;row-gap:2px}
#manual,footer{font-size:13px}
#manual li{margin-bottom:7px}
#manual{margin-top:20px}
@media(max-width:1120px){main{display:grid;grid-template-columns:minmax(0,1fr) 303px}#decision{padding:13px}.grid{gap:6px}#planes figcaption{font-size:13px}.caption{gap:3px}header{padding-block:10px}}
@media(max-width:910px){main{display:flex;gap:12px}#side{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px;align-items:start}#side .card+.card{margin-top:0}#context{width:100%}#choices{margin-top:9px}}
@media(max-width:760px){#sectionFrame #through{max-width:none}#span{font-size:11px}#sectionFrame .caption{padding-inline:9px}#rotor{padding-inline:8px}.switch{gap:3px}#side{display:block}#side .card+.card{margin-top:10px}#side h2{margin:8px 0 4px}#decision{padding:12px}#rotor{flex-wrap:wrap}#rotor .small{display:none}#through{aspect-ratio:2/1}.toolbar .space,.meta #source{display:none}#side .detailsline{line-height:1.45}#readout{font-size:11px}}
@media(max-width:520px){.toolbar{padding-block:9px}.toolbar label{font-size:12px}header{gap:7px}header .meta div{margin:0}#shape{font-size:11px}.meta #shape{font-size:11px}#sectionFrame .caption{font-size:11px}#rotor{padding-bottom:6px}#rotor label{gap:4px}#rotor button,#rotor select{font-size:12px}#contrast{width:69px}#decision p{margin:4px 0}#sectionFrame .small{font-size:11px}#choices{gap:7px}.unit{font-size:11px}#span{font-size:11px}#decision #scene{font-size:13px}#basisNote{font-size:11px}#side #undo{font-size:12px}#choices button{padding:8px 4px}#decision #choices{margin:10px 0}.toolbar .switch button{min-height:35px;font-size:12px}#pitch{padding-inline:5px}}
@media(max-width:370px){#span{max-width:140px}#rotor label{flex-basis:100%}#rotor select{flex:auto}.toolbar .switch button{padding-inline:5px}.toolbar #resetView{padding-inline:6px}.toolbar{gap:5px}#side h2{font-size:18px}#sectionFrame figcaption{gap:4px}}
"""

FORM = r"""
<main>
<article>
<figure id="sectionFrame">
<figcaption><div class="fighead"><span>Through <span class="sea">A</span> and <span class="gold">B</span></span> <span class="unit" id="span"></span></div><span id="displayState">CT only</span></figcaption>
<canvas id="through" tabindex="0" role="img" aria-label="Oblique CT slice through both points. Use left and right arrow keys to rotate around their common axis."></canvas>
<div id="missing" hidden></div>
<div class="caption"><span id="cutDimensions"></span><label><input id="marks" type="checkbox" checked> Markers</label></div>
<div class="slice" id="rotor">
<label>Rotate <input id="angle" type="range" min="-90" max="90" step="1" value="0"><output id="degrees" for="angle">0°</output></label>
<button id="align">Reset</button>
<select id="pitch" aria-label="Oblique slice width"><option value="1">Standard</option><option value=".65">Close</option><option value="1.8">Wide</option></select>
</div></figure>
</article>
<aside id="side">
<section class="card" id="decision">
<div class="row"><span id="counter"></span><span id="stage"></span></div>
<h2 id="prompt" tabindex="-1">Do A and B lie on the same sheet?</h2>
<p id="scene">Follow the material between the markers. Rotate the slice if the layers touch or fold.</p>
<div id="choices" role="group" aria-labelledby="prompt">
<button id="same">Same sheet</button><button id="different">Different sheets</button>
<button id="unsure">Unsure</button></div>
<div class="row"><button id="undo">Undo answer</button><button id="toggle" aria-pressed="false">Inspect proposal</button></div>
<div id="impact" hidden><span id="outcome"></span></div>
<div id="notice" role="status" aria-live="polite" class="msg"></div>
<details id="where"><summary>Locate the two points</summary>
<p class="sub">Jump to A or B in the three linked views. Coordinates are in the source volume, ordered X, Y, Z.</p>
<div class="point"><button class="sea" id="focusA">A</button><span id="aInfo" class="readout"></span></div>
<div class="point"><button class="gold" id="focusB">B</button><span id="bInfo" class="readout"></span></div>
<p class="sub" id="orientation"></p>
</details>
</section>
<section class="card" id="export">
<div class="row"><strong>Review log</strong><span class="unit" id="state"></span></div>
<p id="tally" class="detailsline"></p>
<div id="what"></div>
<div class="buttons"><button class="primary" id="save">Save log</button><button id="load">Open log</button>
<input id="resume" type="file" accept=".json" hidden>
<button id="download">Save corrections</button></div>
<p class="sub">Save the log to resume later. Closing this page discards unsaved answers.</p>
<details><summary>Decisions and skips</summary><ol id="history"></ol><div id="skips" class="small"></div></details>
</section></aside>
<section id="context">
<div class="row" id="cutTitle"><h2>Linked slices</h2><span id="which">Dashed markers are outside the slice.</span></div>
<div id="planes" class="grid"></div>
<div id="readout"><span id="xyz"></span><span id="current"></span></div>
<p class="small" id="basisNote">Click in any view to move the cursor. Use arrow keys to move one voxel and Page Up or Page Down to step through a slice. Hold Shift for larger steps.</p>
</section>
</main>
<details id="manual"><summary>What the review changes and how to verify it</summary>
<p>The top section is an oblique slice through two measured points in the original CT. A is on the left. The vertical axis starts close to the projected mean sheet normal. If the normal is nearly parallel to AB, a coordinate axis supplies the initial orientation. Rotate around AB to keep both positions fixed. Brightness uses trilinear interpolation. Overlays use the nearest voxel. Dark blue beyond the scan contains no data.</p>
<p>Questions come from alternative partitions. A high position in this list means a large potential change to which voxels share a sheet for a given cost. It gives no indication that an edit is correct. You can leave a contact unresolved. A proposal needs two matching answers at separated positions within the same two regions. A single contradiction stops that proposal and protects the current relation. One reviewer can answer both questions. Each answer uses a question, including Unsure.</p>
<p>A same-sheet response supports equality. Different sheets supports the specific signed separation in the proposed solution only when the current ranks are equal. The direction and distance come from the graph, so inspect the proposal if they matter. Contradictions block changes that would reverse the protected relation. A region can itself contain several physical sheets. A rank is a local index and can change even if some neighbors remain together.</p>
<p>CT only hides the labels. Original shows the initial ranks. Updated shows accepted changes, or the potential next result while inspecting a proposal. Changes marks all rank changes from Original in pink. The viewer returns to CT only for the next check. A preview is never included in an export. The trace stays unchanged.</p>
<p id="solverNote"></p>
<p>Save the log and verify it alongside the original trace and input scan. The verifier rebuilds the order of all checks, vetoes and skips. With at least one accepted correction it can also write a new correction file. Use a fresh path for each output.</p>
<code>python -m scrollphase.guided verify TRACE CT review.json --rules checked.json
python -m scrollphase.correct apply TRACE CT checked.json OUTPUT
python -m scrollphase.correct check TRACE CT OUTPUT</code>
<p>Use the verified labels and inspect the exported surfaces before further analysis. The proof checks the stated optimization and transcription. It cannot validate a physical interpretation of the scan.</p>
</details>
<footer><span id="finger"></span><span>Scrollphase 0.5 &nbsp; · &nbsp; Offline review</span></footer></div>"""

CLIENT = r"""
const guide=cfg.guide, plan=guide.plan;
let run, current=null, showNext=false, sliceFrame=null;
const oblique={cv:by("through"),image:document.createElement("canvas"),sample:null};
function interp(x,y,z){
  if(!(x>=0&&y>=0&&z>=0&&x<=dims[0]-1&&y<=dims[1]-1&&z<=dims[2]-1))return -1;
  const a=Math.min(Math.floor(x),dims[0]-2),b=Math.min(Math.floor(y),dims[1]-2),c=Math.min(Math.floor(z),dims[2]-2);
  const s=dims[0], t=stride[2], q=a+b*s+c*t;
  x-=a;y-=b;z-=c;
  return (1-z)*((1-y)*(raw[q]*(1-x)+raw[q+1]*x)+y*(raw[q+s]*(1-x)+raw[q+s+1]*x))+
    z*((1-y)*(raw[q+t]*(1-x)+raw[q+t+1]*x)+y*(raw[q+s+t]*(1-x)+raw[q+s+t+1]*x));
}
function plane(){
  if(!sliceFrame)return null;
  const ang=Number(by("angle").value)*Math.PI/180;
  const {center:C,axes:[u,v,w],span}=sliceFrame;
  const V=v.map((t,i)=>t*Math.cos(ang)+w[i]*Math.sin(ang));
  const width=Math.max(1.42*span+8,Math.max(82,2.6*span)*Number(by("pitch").value));
  const ratio=matchMedia("(max-width:760px)").matches?2:2.5;
  const height=width/ratio;
  const W=clamp(Math.round(width*3/10)*10,250,790),H=Math.round(W/ratio);
  const dx=width/W,dy=height/H,du=u.map(t=>dx*t),dv=V.map(t=>dy*t);
  const start=C.map((c,i)=>c+du[i]*(.5-W*.5)+dv[i]*(.5-H*.5));
  return {C,span,u,V,width,height,W,H,start,du,dv};
}
function sectionView(){
  const m=plane();oblique.sample=m;
  if(!m)return;
  const {width,height,W,H,start,du,dv,span}=m;
  const {cv,image:im}=oblique;im.width=W;im.height=H;
  const ctx=im.getContext("2d"),pix=ctx.createImageData(W,H),p=pix.data;
  const op=Number(by("opacity").value)*.01,center=(cfg.range[0]+cfg.range[1])*.5;
  const scale=Number(by("contrast").value)*2.55/Math.max(cfg.range[1]-cfg.range[0],1);
  const rank=state.result?.rank||initial,palette=new Map(),kind=state.mode;
  for(let j=0,o=0;j<H;j++){
    const ex=start[0]+dv[0]*j,ey=start[1]+dv[1]*j,ez=start[2]+dv[2]*j;
    for(let i=0;i<W;i++,o+=4){
      const x=ex+du[0]*i,y=ey+du[1]*i,z=ez+du[2]*i;
      const ct=interp(x,y,z);p[o+3]=255;
      if(ct<0){p[o]=10;p[o+1]=26;p[o+2]=38;continue;}
      const val=clamp(127.5+(ct-center)*scale,0,255);
      const region=nodes[Math.round(z)*stride[2]+Math.round(y)*stride[1]+Math.round(x)]-1;
      if(kind==="ct"||region<0||(kind==="changes"&&initial[region]===rank[region])){
        p[o]=p[o+1]=p[o+2]=val;
      }else{
        const r=kind==="original"?initial[region]:rank[region];
        if(!palette.has(r))palette.set(r,color(r));
        const tint=kind==="changes"?[255,80,132]:palette.get(r);
        const k=kind==="changes"?Math.max(.65,op):op;
        p[o]=val*(1-k)+k*tint[0];p[o+1]=val*(1-k)+k*tint[1];p[o+2]=val*(1-k)+k*tint[2];
      }
    }
  }
  ctx.putImageData(pix,0,0);
  const L=Math.max(490,Math.round(cv.clientWidth*2)),D=Math.round(L*height/width);
  cv.width=L;cv.height=D;
  const cx=cv.getContext("2d");
  cx.imageSmoothingEnabled=true;cx.imageSmoothingQuality="high";cx.drawImage(im,0,0,L,D);
  function line(points,col,px){
    cx.beginPath();for(const [x,y]of points)cx.lineTo(x,y);
    cx.lineWidth=px+4;cx.strokeStyle="#0a1015";cx.stroke();
    cx.lineWidth=px;cx.strokeStyle=col;cx.stroke();
  }
  function text(t,x,y,col,n=24){
    cx.font="600 "+n+"px system-ui";cx.textAlign="center";
    cx.lineWidth=6;cx.strokeStyle="#081116";cx.strokeText(t,x,y);cx.fillStyle=col;cx.fillText(t,x,y);
  }
  const x0=L*.5,y0=D*.5,dx=span*L/(2*width);
  if(by("marks").checked){
    for(const [u,col,t]of [[-1,"#83e7cb","A"],[1,"#ffcd7f","B"]]){
      const x=x0+u*dx;
      const size=clamp(dx*.32,5,13);
      const off=clamp(y0*.35,37,59);
      // Outlined marker leaves the material around each point visible.
      const y=y0+u*off;
      line([[x,y0+u*(size+7)],[x,y]],col,3.5);
      line([[x-size,y0-size],[x+size,y0-size],[x+size,y0+size],[x-size,y0+size],[x-size,y0-size]],col,3);
      text(t,x,y+u*19+8,col,27);
    }
  }
  const um=width*cfg.voxel_um, choices=[.01,.02,.05,.1,.2,.5,1,2,5,10,20,50,100,200,500,1000,2000,5000];
  const v=choices.filter(u=>u<=.22*um).at(-1)||um*.2;
  const len=L*v/um;
  line([[23,D-31],[23,D-22],[23+len,D-22],[23+len,D-31]],"#fbfbfb",4);
  text(Number(v.toPrecision(3))+" µm",Math.max(65,23+len/2),D-42,"#fbfbfb",21);
  by("degrees").textContent=signed(Number(by("angle").value))+"°";
  by("angle").setAttribute("aria-valuetext",by("degrees").textContent);
  by("span").textContent=(span*cfg.voxel_um).toFixed(0)+" µm apart";
  by("cutDimensions").textContent=(width*cfg.voxel_um/1000).toFixed(2)+" × "+(height*cfg.voxel_um/1000).toFixed(2)+" mm";
}
function paint(){
  if(!raw)return;
  paintSlices();sectionView();
  const pending=showNext&&current;
  by("displayState").textContent=({ct:"CT only",original:"Initial ranks",preview:pending?"Proposed ranks":"Accepted ranks",changes:pending?"Proposed changes":"Accepted changes"})[state.mode];
  by("displayState").classList.toggle("warn",!!pending);
}
function focus(i){
  if(i!==null)move(at(i),true);
}
function locateViewport(){
  if(state.a===null||state.b===null){paint();return;}
  move(at(state.a).map((x,i)=>(x+pt(state.b,i))/2),true);
}

function newSession(){
  return {cursor:0,at:0,agree:0,asked:[],skipped:[],held:[],accepted:[],solved:null,preview:null};
}
function advance(r){r.cursor++;r.at=0;r.agree=0;r.preview=null;}
function question(r){
  while(r.cursor<plan.length){
    const q=plan[r.cursor],{u,v,delta}=q;
    if(!r.preview){
      const rank=r.solved?.rank||initial;
      let reason=null, trial=null;
      if((rank[u]===rank[v])===(delta===0))reason="already satisfied";
      else{
        try{
          trial=previewCut(cfg.graph,[...r.accepted.map(rule),[u,v,delta]]);
        }catch(error){
          if(!/equations conflict|requested difference is outside/i.test(error.message))throw error;
          reason="infeasible";
        }
        if(!reason&&r.held.some(([i,j,same])=>(trial.rank[i]===trial.rank[j])!==same))reason="would reverse a decision";
      }
      if(reason){r.skipped.push({number:q.number,reason});advance(r);continue;}
      r.preview=trial;
    }
    const {a,b}=q.checks[r.at];
    if(bit(a)!==u||bit(b)!==v||outside[a]||outside[b])throw Error("Review points are not bound to these two regions.");
    return {a,b,u,v,delta,agree:r.agree,number:q.number,index:r.at};
  }
  return null;
}
function respond(r,same){
  if(same!==null&&typeof same!=="boolean")throw Error("Answer must be same, different or unsure.");
  const x=question(r);
  if(!x)throw Error("This review has finished.");
  const q=plan[r.cursor];
  let action=same===null?"unsure":"verify";
  r.at++;
  if(same!==null){
    if(same===(x.delta===0))r.agree++;
    else{r.held.push([x.u,x.v,same]);action="veto";}
  }
  if(r.agree>=2){
    r.solved=r.preview;r.accepted.push({a:x.a,b:x.b,delta:x.delta});
    r.held.push([x.u,x.v,x.delta===0]);action="commit";
  }
  if(["veto","commit"].includes(action)||r.at===q.checks.length){
    if(!["veto","commit"].includes(action))action="defer";
    advance(r);
  }
  const item={...x,same,action};
  r.asked.push(item);return item;
}
function documentLog(r){
  question(r);
  return {format:"scrollphase/history/1",identity:guide.identity,basis:cfg.template.basis,asked:r.asked.slice(),skipped:r.skipped.slice(),equations:r.accepted.slice()};
}
function canonical(t,depth=0){
  if(depth>12)throw Error("Unexpected nested data.");
  if(typeof t!=="object"||t===null)return JSON.stringify(t);
  if(Array.isArray(t))return "["+t.map(x=>canonical(x,depth+1)).join(",")+"]";
  return "{"+Object.keys(t).sort().map(k=>JSON.stringify(k)+":"+canonical(t[k],depth+1)).join(",")+"}";
}
function reconstruct(asked){
  if(!Array.isArray(asked)||asked.length>3*plan.length)throw Error("Invalid log length.");
  const r=newSession();
  for(const v of asked)respond(r,v.same);
  question(r);return r;
}
function validateLog(doc){
  if(!doc||doc.identity!==guide.identity||doc.basis!==cfg.template.basis||doc.format!=="scrollphase/history/1")throw Error("Choose a review log for this CT trace.");
  const r=reconstruct(doc.asked);
  if(canonical(documentLog(r))!==canonical(doc))throw Error("The log does not match the reconstructed decisions.");
  return r;
}
function saveJSON(obj,file){
  const b=new Blob([JSON.stringify(obj,null,2)+"\n"],{type:"application/json"});
  const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=file;
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),4000);
}
function baselineImpact(){
  const before=run.solved?.rank||initial, after=run.preview.rank;
  let changed=0;
  const groups0=new Map(),groups1=new Map(),both=new Map();
  function add(pool,key,w){pool.set(key,(pool.get(key)||0)+w);}
  for(let i=0;i<initial.length;i++){
    const w=cfg.graph.weight[i];
    if(before[i]!==after[i])changed+=w;
    add(groups0,before[i],w);add(groups1,after[i],w);add(both,before[i]+"|"+after[i],w);
  }
  const pairs=pool=>Array.from(pool.values()).reduce((s,n)=>s+n*(n-1)/2,0);
  const inside=pairs(both);
  return {changed,lost:pairs(groups0)-inside,gained:pairs(groups1)-inside};
}
function summary(){
  const r=run.asked,ne=run.accepted.length;
  by("state").textContent=fmt(r.length)+" answered";
  const veto=r.filter(t=>t.action==="veto").length, abstain=r.filter(t=>t.same===null).length;
  by("tally").textContent=ne+" accepted   ·   "+veto+" vetoed   ·   "+abstain+" unsure";
  by("what").textContent=ne?fmt(run.solved.moved)+" material voxels changed rank since the original trace.":"The original ranks are unchanged.";
  by("undo").disabled=!r.length;
  by("save").disabled=!r.length;
  by("download").disabled=!ne;
  by("toggle").disabled=!current;
  by("history").replaceChildren();
  const names={commit:"applied",veto:"veto",defer:"deferred",verify:"first match",unsure:"unsure"};
  for(const q of r){
    by("history").append(make("li","Pair "+(q.number+1)+"."+ (q.index+1)+" · "+(q.same===null?"?":q.same?"same":"different")+" · "+names[q.action]));
  }
  const skips=run.skipped.map(q=>"#"+(q.number+1)+" "+q.reason);
  by("skips").textContent=skips.length?"Skipped "+skips.join(", "):"No automatic skips.";
}
function showPreview(active){
  showNext=!!(current&&active);
  by("app").dataset.view=showNext?"proposal":"accepted";
  by("toggle").setAttribute("aria-pressed",String(showNext));
  by("toggle").textContent=showNext?"Close proposal":"Inspect proposal";
  by("impact").hidden=!showNext;
  if(showNext){
    const {changed,lost,gained}=baselineImpact();
    const diff=current.delta===0?"A and B become equal.":"A minus B becomes "+signed(current.delta)+" ranks.";
    const cost=run.preview.energy-(run.solved?.energy??cfg.cost);
    by("outcome").textContent=diff+" Compared with accepted edits, "+fmt(changed)+" voxel ranks change. "+fmt(lost)+" voxel pairs separate and "+fmt(gained)+" join. Cost increases by "+fmt(cost)+". This preview is excluded from exports.";
  }
  state.result=showNext?run.preview:run.solved;
  mode(showNext?"preview":"ct");
}
function alignUI(){
  current=question(run);
  by("choices").hidden=!current;
  by("where").open=false;
  by("counter").textContent=current?"Check "+(run.asked.length+1):"Review complete";
  by("stage").textContent=current?"Pair "+(current.number+1)+" · View "+(current.index+1):"";
  by("prompt").textContent=current?"Do A and B lie on the same sheet?":"No further comparisons";
  by("scene").textContent=current?"Follow the material between the markers. Rotate the slice if the layers touch or fold.":(plan.length?"All remaining proposals are resolved or blocked. Save the log or undo your last answer.":"No contacts passed the two-position check. Inspect the original scan below.");
  if(current){
    sliceFrame=guide.frames[current.number][current.index];
    state.a=current.a;state.b=current.b;
    by("orientation").textContent=sliceFrame.fallback?"The starting orientation uses a coordinate axis.":"The starting orientation uses the projected sheet normal.";
  }else if(!run.asked.length){
    sliceFrame=null;state.a=state.b=null;
  }
  by("missing").hidden=!!sliceFrame;
  by("missing").textContent="No eligible contact was found in this trace.";
  by("through").hidden=by("rotor").hidden=by("marks").parentNode.hidden=!sliceFrame;
  by("angle").value="0";
  by("marks").checked=true;
  state.anchor=state.cursor.slice();
  state.edits=run.accepted;
  summary();showPreview(false);locateViewport();
}
function answer(same){
  if(!current)return;
  const item=respond(run,same);
  alignUI();
  const info={unsure:"Marked unsure. Check another position.",verify:"Recorded. Compare the second position.",veto:"Proposal blocked. Your answer is protected.",commit:"Two matching checks. The edit is included in Updated.",defer:"Insufficient agreement. No edit applied."};
  notice(info[item.action]);
}
"""

START = r"""
  if(!cfg.graph||guide.schema!=="scrollphase/guidance/1"||plan.length!==guide.frames.length)throw Error("Missing regional plan.");
  run=newSession();
  for(const b of by("views").children)b.onclick=()=>mode(b.dataset.mode);
  for(const el of ["contrast","opacity"])by(el).oninput=paint;
  by("zoom").onchange=()=>zoom(by("zoom").value);
  by("resetView").onclick=()=>{by("contrast").value=100;by("opacity").value=48;by("pitch").value=1;by("angle").value=0;zoom(1);locateViewport();};
  by("angle").oninput=sectionView;
  by("marks").onchange=sectionView;
  by("pitch").onchange=sectionView;
  by("align").onclick=()=>{by("angle").value=0;sectionView();};
  by("focusA").onclick=()=>focus(state.a);
  by("focusB").onclick=()=>focus(state.b);
  by("through").onkeydown=e=>{
    if(e.key!=="ArrowLeft"&&e.key!=="ArrowRight")return;
    e.preventDefault();
    by("angle").value=Number(by("angle").value)+(e.key==="ArrowRight"?1:-1)*(e.shiftKey?15:2);
    sectionView();
  };
  by("through").onclick=e=>{
    const m=oblique.sample;if(!m)return;
    const b=by("through").getBoundingClientRect();
    const dx=((e.clientX-b.left)/b.width-.5)*m.width,dy=((e.clientY-b.top)/b.height-.5)*m.height;
    const p=m.C.map((c,i)=>c+dx*m.u[i]+dy*m.V[i]);
    if(interp(...p)>=0)move(p,true);else notice("This part of the section is outside the scan.",true);
  };
  by("same").onclick=()=>answer(true);
  by("different").onclick=()=>answer(false);
  by("unsure").onclick=()=>answer(null);
  by("toggle").onclick=()=>showPreview(!showNext);
  by("undo").onclick=()=>{
    if(!run.asked.length)return;
    run=reconstruct(run.asked.slice(0,-1));alignUI();notice("Last answer removed. All earlier decisions replayed.");
  };
  by("save").onclick=()=>saveJSON(documentLog(run),"review.json");
  by("download").onclick=()=>{
    if(run.accepted.length)saveJSON({...cfg.template,equations:run.accepted},"corrections.json");
  };
  by("load").onclick=()=>by("resume").click();
  by("resume").onchange=async()=>{
    const f=by("resume").files[0];by("resume").value="";
    if(!f)return;
    try{
      if(f.size>250000)throw Error("Review log exceeds the supported size.");
      const candidate=validateLog(JSON.parse(await f.text()));
      if(run.asked.length&&!window.confirm("Replace the answers on this page with the saved log? Unsaved answers will be lost."))return;
      run=candidate;alignUI();notice(fmt(run.asked.length)+" saved answers replayed. Verify the exported log against the source trace.");
    }catch(e){notice("Could not load this log. "+e.message,true);}
  };
  let repaint;
  window.addEventListener("resize",()=>{cancelAnimationFrame(repaint);repaint=requestAnimationFrame(paint);});
  alignUI();notice(current?"Start with the raw scan. Each new edit needs two checks.":"Review the original ranks using the linked slices.");
  document.body.dataset.ready="true";
}
openReview().catch(e=>{by("loading").hidden=false;by("loading").textContent=e.message;by("loading").className="error";document.body.dataset.failed="true";console.error(e);});
"""

if __name__ == "__main__":
    main()
