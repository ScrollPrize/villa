"""Build an offline three-plane sheet inspector and correction editor.

python -m scrollphase.inspector TRACE CT local.html
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

from .browser_cut import SOLVER
from .correct import load_inputs
from .review_volume import build_packet


def html(packet):
    text = json.dumps(packet, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    text = text.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return (
        BODY.replace("__SOLVER__", SOLVER)
        .replace("__UI__", UI)
        .replace("__PAYLOAD__", text)
    )


def create(trace, source, dest, questions=12):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    packet = build_packet(load_inputs(trace, source), suggest=questions)
    data = html(packet).encode("utf-8")
    with dest.open("xb") as f:
        f.write(data)
    return dict(
        output=str(dest),
        bytes=len(data),
        ct=packet["template"]["ct"],
        basis=packet["template"]["basis"],
        observations=packet["count"],
        interactive_preview=packet["graph"] is not None,
        proposals=len(packet["proposals"]),
    )


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path, help="scrollphase-volume trace directory")
    p.add_argument("input", type=Path, help="same volume as for the original trace")
    p.add_argument("out", type=Path, help="new self-contained HTML file")
    p.add_argument(
        "--questions",
        type=int,
        default=12,
        choices=range(65),
        metavar="N",
        help="up to N contact proposals, from 0 to 64",
    )
    a = p.parse_args(argv)
    try:
        s = create(a.trace, a.input, a.out, a.questions)
    except (ValueError, RuntimeError, KeyError, OSError) as e:
        p.error(str(e))
    print(json.dumps(s, sort_keys=True))


BODY = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; connect-src 'none'; object-src 'none'; base-uri 'none'">
<title>Review a sheet · Scrollphase</title>
<style>
:root{color-scheme:dark;--paper:#101518;--box:#172025;--rule:#354148;--gray:#b2c0c7;--ink:#f4f5f1;--sea:#83e7cb;--gold:#ffcd7f;--pink:#ff99af;--mono:ui-monospace,Consolas,monospace}
*{box-sizing:border-box}
body{background:var(--paper);color:var(--ink);font:14px/1.45 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0 auto;max-width:1900px;padding:0 clamp(12px,2.3vw,40px) 34px;font-variant-numeric:tabular-nums}
h1,h2,p,figure{margin:0}h1{font-size:clamp(21px,2vw,32px);font-weight:550;letter-spacing:-.03em}h2{font-size:17px;font-weight:560}
header,footer,.row,.toolbar,.slice,.buttons,figcaption{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header,footer,figcaption{justify-content:space-between}
header{padding:20px 0 16px;border-bottom:1px solid var(--rule)}
.brand{display:flex;align-items:center;gap:13px}.mark{display:flex;flex-direction:column;gap:5px;transform:skewY(-17deg)}.mark i{width:26px;height:4px;background:var(--sea);border-radius:1px}.mark i:nth-of-type(2){width:32px}.mark i:nth-of-type(3){width:20px}
.eyebrow{color:var(--sea);font:600 11px var(--mono);letter-spacing:.12em;text-transform:uppercase}.meta,.small,small,footer{font-size:12px;color:var(--gray)}#shape,#xyz,#current,.coord,.mono,.readout,output,code{font-family:var(--mono);font-size:12px}.meta{text-align:right}.meta div{margin:2px 0}
button,select,input{font:inherit;color:inherit;background:#1e2a30;border:1px solid #46565d;border-radius:5px;min-height:34px;max-width:100%;padding:5px 10px}
button{cursor:pointer;font-weight:500}button:hover:not(:disabled),select:hover{border-color:var(--sea);color:white}button.active,button[aria-pressed=true],.primary{color:#061a17;background:var(--sea);border-color:var(--sea);font-weight:620}button.primary:hover:not(:disabled),button.active:hover:not(:disabled){background:#b1f7df;color:#041c17}button:disabled{opacity:.44;cursor:default}button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible,canvas:focus-visible{outline:3px solid var(--gold);outline-offset:3px}
input[type=range]{padding:0;accent-color:var(--sea);height:26px;min-height:24px;min-width:48px;cursor:pointer}input[type=number]{width:76px}label{color:var(--gray);display:flex;align-items:center;gap:7px;font-size:13px}label select,label input{color:var(--ink)}
.toolbar{padding:14px 0;gap:12px}.toolbar button{font-size:13px}.toolbar .switch{display:flex;gap:4px;flex-wrap:wrap}.toolbar .space{flex:1}#opacity{max-width:98px}#contrast{width:88px}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(286px,320px);gap:18px;align-items:start}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
figure,.card{border:1px solid var(--rule);background:var(--box);overflow:hidden;border-radius:8px;min-width:0}
figcaption{padding:11px 12px;font-weight:590}.slice{padding:4px 10px 8px;flex-wrap:nowrap;gap:6px}.slice input{width:100%;flex:1}.slice button{min-height:30px;padding:0 9px}
canvas{width:100%;aspect-ratio:1/1;display:block;background:#070a0c;image-rendering:pixelated;cursor:crosshair;touch-action:manipulation}
.caption{padding:7px 9px;color:var(--gray);display:flex;justify-content:space-between;flex-wrap:wrap;font:11px var(--mono)}
.card{padding:15px}.card+.card{margin-top:12px}.card h2{margin-bottom:7px}.card p{color:var(--gray);margin:6px 0 10px;font-size:13px}.row{justify-content:space-between}.readout{color:var(--gray)}
#locator{background:#11191c;margin-top:12px}.labels{display:flex;align-items:center;gap:16px;flex-wrap:wrap;color:var(--gray);font-size:12px}.tag{display:inline-block;width:9px;height:9px;background:currentColor;margin-right:5px}
.sea{color:var(--sea)}.gold{color:var(--gold)}.pink{color:var(--pink)}
#questions{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px}#questions button{display:flex;align-items:start;flex-direction:column;gap:4px;font-size:13px;text-align:left;min-height:60px}#questions button[aria-pressed=true]{background:#143934;color:var(--sea)}#questions strong{font:600 11px var(--mono);letter-spacing:.03em;color:var(--sea)}
#questions span{font-size:12px;color:var(--gray)}.full{grid-column:1/-1}
.point{display:grid;grid-template-columns:auto 1fr;gap:10px;align-items:center;margin:10px 0} .point button{min-width:65px}.point span{white-space:normal;overflow-wrap:anywhere;line-height:1.65}.buttons{margin-top:10px;gap:7px}.buttons button{flex:1 1 auto;white-space:normal}.divider{border-top:1px solid var(--rule);margin:15px 0}
#editbox{padding:10px 12px;background:#10181b;border:1px solid #31434a;border-radius:5px;margin-top:14px}#result{font-size:24px;letter-spacing:-.02em;font-weight:550;color:var(--gold)}#cost{font-family:var(--mono);font-size:12px}.msg{color:var(--gray);font-size:13px;overflow-wrap:anywhere}.msg.warn{color:var(--pink)}.error{border:1px solid var(--pink);color:var(--pink);padding:10px}ol{padding-left:22px;margin:9px 0}#edits{max-height:189px;overflow:auto}#edits li{margin-bottom:7px;color:var(--gray);font:12px/1.5 var(--mono)}#edits button{min-height:26px;padding:3px 6px;margin-left:6px;font-size:12px}
details{border-top:1px solid var(--rule);margin:14px 0 4px;padding-top:11px}summary{cursor:pointer;color:var(--sea);font-weight:560}details p{max-width:86ch;margin-top:8px;color:var(--gray)}code{display:block;overflow-wrap:anywhere;background:#0b1114;padding:9px 10px;margin:8px 0;white-space:pre-wrap}
footer{padding:15px 0 0;margin-top:15px;border-top:1px solid var(--rule);overflow-wrap:anywhere}
#loading{padding:26px 0;color:var(--sea)}[hidden]{display:none!important}
@media(min-width:1580px){#questions{grid-template-columns:repeat(6,minmax(0,1fr))}}
@media(max-width:1120px){main{display:flex;flex-direction:column}main>*{width:100%}aside{display:grid;grid-template-columns:1.1fr 1fr;gap:12px}aside .card+.card{margin-top:0}.toolbar .space{display:none}}
@media(max-width:760px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}figure:first-child{grid-column:1/-1}figure:first-child canvas{max-width:480px;margin:auto}.meta{text-align:left}.toolbar{gap:8px}.toolbar .switch{width:100%}#questions{grid-template-columns:repeat(3,minmax(0,1fr))}main{gap:10px}aside{display:block}aside .card+.card{margin-top:12px}.card{padding:12px}.toolbar #opacity{width:64px}}
@media(max-width:520px){#questions{grid-template-columns:repeat(2,minmax(0,1fr))}body{padding-inline:10px}.toolbar button,.toolbar label{font-size:12px}.toolbar .switch button{flex:auto;min-height:38px}.slice{padding-inline:4px;gap:2px}.caption{font-size:10px}button,select,input{font-size:14px}figcaption{padding:7px;gap:4px}.coord{font-size:11px}#site-note{margin-bottom:6px}#questions{max-height:204px;overflow:auto}}
</style></head>
<body>
<header><div class="brand"><span class="mark" aria-hidden="true"><i></i><i></i><i></i></span>
<div><div class="eyebrow">Scrollphase &nbsp; / &nbsp; CT review</div><h1>Follow a sheet</h1></div></div>
<div class="meta"><div id="shape">Opening local volume</div><div id="source">All data stay on this device</div></div></header>
<div id="loading" role="status">Checking the embedded X-ray data and sheet assignments…</div>
<noscript>This local CT inspector requires JavaScript.</noscript>
<div id="app" hidden>
<div class="toolbar">
<div role="group" class="switch" id="views" aria-label="Display">
<button data-mode="ct">CT only</button><button data-mode="original">Original</button><button data-mode="preview" aria-pressed="true">Preview</button><button data-mode="changes">Changes</button></div>
<label>Overlay <input id="opacity" type="range" min="0" max="90" value="48"></label>
<label>Contrast <input id="contrast" type="range" min="50" max="260" step="5" value="100"></label>
<div class="space"></div>
<label>Zoom <select id="zoom"><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option><option value="8">8×</option></select></label>
<button id="resetView">Fit volume</button>
</div>
<main><section>
<div class="grid" id="planes" aria-label="Linked X-ray sections"></div>
<div class="card" id="locator">
<div class="row"><span class="mono" id="xyz"></span><span class="mono" id="current"></span></div>
<div class="labels" style="margin-top:8px"><span><i class="tag sea"></i>Point A</span><span><i class="tag gold"></i>Point B</span><span><i class="tag pink"></i>Changed material</span><span>Overlay colors follow the assigned ranks.</span></div>
<p id="site-note">Click a section to move all three views. Dashed markers are outside the displayed slice. Use the arrows to move one voxel, or Page Up and Page Down to change slices. Hold Shift to move eight.</p>
<div class="buttons"><button id="atA">Set A at cursor</button><button id="atB">Set B at cursor</button><button id="jump">Go to XYZ</button></div>
<div hidden id="goto"><div class="buttons"><label>X <input id="gx" type="number"></label><label>Y <input id="gy" type="number"></label><label>Z <input id="gz" type="number"></label><button id="go">Move</button></div></div>
</div>
<section class="card" id="review" aria-label="Contacts for review">
<div class="row"><h2>Contacts to inspect</h2><span class="small" id="qCount"></span></div>
<p>Each card tests one change to a pair of measurements. The count is the material affected by that change alone. Check the CT before keeping a change.</p>
<div id="questions"></div>
</section>
</section>
<aside>
<div class="card">
<div class="row"><h2>Test a correction</h2><span class="eyebrow" id="state"></span></div>
<div class="point"><button id="focusA" class="sea">View A</button><span class="coord" id="aInfo"></span></div>
<div class="point"><button id="focusB" class="gold">View B</button><span class="coord" id="bInfo"></span></div>
<div class="divider"></div>
<label>Relation <select id="kind"><option value="pair">A minus B</option><option value="pin">Pin A to a rank</option></select></label>
<div class="buttons"><label id="numberLabel">Difference <input id="delta" type="number" step="1" value="0" min="-5000000" max="5000000" required></label></div>
<div class="buttons" id="quick"><button id="minus">−1</button><button id="same">Same sheet</button><button id="plus">+1</button></div>
<p id="why">Use zero for the same sheet. A difference of +1 places A one rank above B in the fitted order.</p>
<div class="buttons"><button class="primary" id="test">Preview</button><button id="cancel">Clear preview</button></div>
<div id="editbox"><div class="small" id="summary">Unchanged</div><div id="result">0</div><div id="cost"></div></div>
<div class="buttons"><button id="keep">Keep correction</button></div>
<div class="msg" role="status" aria-live="polite" id="notice"></div>
</div>
<div class="card">
<div class="row"><h2>Kept corrections</h2><span id="saved" class="eyebrow">0</span></div>
<ol id="edits"></ol>
<div class="buttons"><button id="undo">Undo</button><button class="primary" id="download">Save JSON</button></div>
<p>Saving includes only kept corrections and the identifiers needed for replay. Your original reconstruction stays intact.</p>
</div>
</aside>
</main>
<details id="help"><summary>How to verify a correction</summary>
<p>The crosshair shows a voxel in the original scan. Set A or B to select a measured center near that voxel. Colored square markers are projected onto each slice. Their center coordinates may be out of the displayed plane. Use View A or View B to find the exact location.</p>
<p>Ranks describe local order. They can be negative. Sheet labels are rank offsets and can change between runs. A change in color shows a change in assignment, and cannot establish physical connectivity. The CT mask stays fixed.</p>
<p id="solverNote"></p>
<p>The preview is temporary until you keep it. Save the JSON file, then run the following commands in the installed environment. Replace TRACE, CT and OUTPUT with local paths. Use a new folder for the output.</p>
<code>python -m scrollphase.correct apply TRACE CT corrections.json OUTPUT
python -m scrollphase.correct check TRACE CT OUTPUT</code>
<p>Review changed.nrrd and the exported meshes in a CT viewer. Geometry outside supported intervals remains absent. The preview shows assignments only. The native build produces updated surfaces.</p>
</details>
<footer><span id="finger"></span><span>Scrollphase 0.5 &nbsp; · &nbsp; Offline review</span></footer>
</div>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
__SOLVER__
__UI__
</script>
</body></html>"""
UI = r"""const by=id=>document.getElementById(id);
const cfg=JSON.parse(by("data").textContent);
by("data").remove();
const initial=cfg.graph?cfg.graph.rank:cfg.rank, dims=cfg.shape, origin=cfg.origin;
const axis=["X","Y","Z"], stride=[1,dims[0],dims[0]*dims[1]], voxels=dims[2]*stride[2];
const state={cursor:dims.map(n=>Math.floor(n/2)),a:null,b:null,mode:"preview",view:null,
  q:-1,pending:null,edits:[],result:null,zoom:1,anchor:null};
const planes=[],fmt=n=>n.toLocaleString("en-US"),signed=n=>n>0?"+"+n:String(n),clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
let raw, nodes, groups, xyz, outside;
function bit(i){return groups[i];}
function pt(i,d){return xyz[3*i+d];}
function at(i){return [pt(i,0),pt(i,1),pt(i,2)];}
function world(i){return at(i).map((v,d)=>(v+origin[d]).toFixed(1));}
function index(a){return (a[2]*dims[1]+a[1])*dims[0]+a[0];}
async function array(name,Type,n){
  const v=atob(cfg.arrays[name]);delete cfg.arrays[name];
  const u=new Uint8Array(v.length);for(let i=0;i<v.length;i++)u[i]=v.charCodeAt(i);
  const stream=new Blob([u]).stream().pipeThrough(new DecompressionStream("gzip"));
  const data=new Type(await new Response(stream).arrayBuffer());
  if(data.length!==n)throw Error("Unexpected embedded data length for "+name);
  return data;
}
function notice(msg,warn=false){by("notice").textContent=msg;by("notice").classList.toggle("warn",warn);}
function color(t){
  const hue=((t*.38196601125+.44)%1+1)%1;
  const ch=x=>Math.round(164+82*Math.cos((hue+x)*2*Math.PI));
  return [ch(0),ch(-1/3),ch(1/3)];
}
function make(tag,text,klass){
  const e=document.createElement(tag);e.textContent=text;if(klass)e.className=klass;return e;
}
function mode(key){
  state.mode=key;
  for(const e of by("views").children)e.setAttribute("aria-pressed",String(e.dataset.mode===key));
  paint();
}
function move(p,recenter=false){
  if(!p.every(Number.isFinite))return;
  state.cursor=p.map((v,d)=>clamp(Math.round(v),0,dims[d]-1));
  if(recenter)state.anchor=state.cursor.slice();
  else for(let i=0;i<3;i++)if(Math.abs(state.cursor[i]-state.anchor[i])>dims[i]/state.zoom*.42)state.anchor[i]=state.cursor[i];
  paint();
}
function zoom(scale){
  state.zoom=Number(scale);state.anchor=state.cursor.slice();by("zoom").value=String(state.zoom);
  paint();
}
function panel(a,b,c){
  const view=axis[a]+axis[b],fig=make("figure",""),title=make("figcaption","");
  const pos=make("span","","coord");
  title.append(make("span",view+" slice"),pos);
  const cv=make("canvas","");
  cv.id="ct"+view;cv.tabIndex=0;
  cv.setAttribute("aria-label",view+" scan. Click to locate. Arrow keys move one voxel. Page Up or Page Down changes "+axis[c]+".");
  const bar=make("div","","caption"),address=make("span",""),scale=make("span","");
  bar.append(address,scale);
  const line=make("div","","slice");
  const left=make("button","−"),right=make("button","+");
  left.setAttribute("aria-label","Previous "+axis[c]+" slice");right.setAttribute("aria-label","Next "+axis[c]+" slice");
  const slider=make("input","");slider.type="range";slider.min=0;slider.step=1;slider.max=dims[c]-1;
  slider.setAttribute("aria-label",axis[c]+" coordinate");slider.id="slice"+axis[c];
  line.append(left,slider,right);
  fig.append(title,cv,bar,line);
  by("planes").append(fig);
  const f={a,b,c,cv,pos,bar,slider,address,scale,cam:null,img:document.createElement("canvas")};
  planes.push(f);
  function pan(d,v){const p=state.cursor.slice();p[d]+=v;move(p);}
  left.onclick=()=>pan(c,-1);right.onclick=()=>pan(c,1);
  slider.oninput=()=>pan(c,Number(slider.value)-state.cursor[c]);
  cv.onkeydown=e=>{
    const v=e.shiftKey?8:1;
    const k={ArrowUp:[b,-v],ArrowDown:[b,v],ArrowLeft:[a,-v],ArrowRight:[a,v],PageUp:[c,-v],PageDown:[c,v]}[e.key];
    if(k){e.preventDefault();pan(...k);}
    if(e.key==="a" || e.key==="b"){e.preventDefault();pick(e.key);}
  };
  cv.onclick=e=>{
    const r=cv.getBoundingClientRect(),p=state.cursor.slice(),m=f.cam;
    const x=Math.floor((e.clientX-r.left)/r.width*m.size-m.dx);
    const y=Math.floor((e.clientY-r.top)/r.height*m.size-m.dy);
    if(x<0||x>=m.w||y<0||y>=m.h)return;
    p[a]=m.x+x;p[b]=m.y+y;move(p);
  };
}
function camera(a,b){
  const w=Math.max(1,Math.round(dims[a]/state.zoom)),h=Math.max(1,Math.round(dims[b]/state.zoom));
  const size=Math.max(w,h),dx=Math.floor((size-w)/2),dy=Math.floor((size-h)/2);
  const x=clamp(state.anchor[a]-Math.floor(w/2),0,dims[a]-w),y=clamp(state.anchor[b]-Math.floor(h/2),0,dims[b]-h);
  return {x,y,w,h,size,dx,dy};
}
function slice(f,rank){
  const {a,b,c,cv,pos,slider,address,scale,img}=f;
  const m=camera(a,b);f.cam=m;
  const {x,y,w,h,size,dx,dy}=m,p=state.cursor;
  pos.textContent=axis[c]+" "+(origin[c]+p[c]);slider.value=p[c];
  slider.setAttribute("aria-valuetext",String(origin[c]+p[c]));
  address.textContent=axis[a]+" →    "+axis[b]+" ↓";
  scale.textContent=(size*cfg.voxel_um/1000).toFixed(2)+" mm wide";
  const buf=img.getContext("2d");img.width=w;img.height=h;
  const pix=buf.createImageData(w,h),px=pix.data;
  const opacity=Number(by("opacity").value)/100,contrast=Number(by("contrast").value)/100;
  const center=(cfg.range[0]+cfg.range[1])*.5, slope=255*contrast/Math.max(1,cfg.range[1]-cfg.range[0]);
  const palette=new Map(),s=state.mode;
  for(let j=0,o=0;j<h;j++){
    let q=(j+y)*stride[b]+x*stride[a]+p[c]*stride[c];
    for(let i=0;i<w;i++,q+=stride[a],o+=4){
      const gray=clamp((raw[q]-center)*slope+127.5,0,255),node=nodes[q]-1;
      const changed=node>=0&&initial[node]!==rank[node];
      if(node<0 || s==="ct" || (s==="changes"&&!changed)){
        px[o]=px[o+1]=px[o+2]=gray;
      }else{
        const r=s==="original"?initial[node]:rank[node];
        if(!palette.has(r))palette.set(r,color(r));
        const tint=s==="changes"?[255,80,132]:palette.get(r);
        const k=s==="changes"?Math.max(.65,opacity):opacity;
        px[o]=gray*(1-k)+k*tint[0];px[o+1]=gray*(1-k)+k*tint[1];px[o+2]=gray*(1-k)+k*tint[2];
      }
      px[o+3]=255;
    }
  }
  buf.putImageData(pix,0,0);
  const L=2*Math.max(160,Math.round(cv.clientWidth||320));
  if(cv.width!==L){cv.width=cv.height=L;}
  const ctx=cv.getContext("2d");ctx.imageSmoothingEnabled=false;
  ctx.fillStyle="#06090b";ctx.fillRect(0,0,L,L);
  const u=L/size;
  ctx.drawImage(img,dx*u,dy*u,w*u,h*u);
  const xx=v=>(v-x+dx+.5)*u, yy=v=>(v-y+dy+.5)*u;
  const cx=xx(p[a]),cy=yy(p[b]);
  function cross(){
    ctx.beginPath();ctx.moveTo(0,cy);ctx.lineTo(cx-11,cy);ctx.moveTo(cx+11,cy);ctx.lineTo(L,cy);
    ctx.moveTo(cx,0);ctx.lineTo(cx,cy-11);ctx.moveTo(cx,cy+11);ctx.lineTo(cx,L);
    ctx.strokeStyle="rgba(0,0,0,.65)";ctx.lineWidth=4;ctx.stroke();
    ctx.strokeStyle="rgba(250,255,255,.88)";ctx.lineWidth=1.6;ctx.stroke();
  }
  cross();
  for(const [i,col,d] of [[state.a,"#83e7cb",0],[state.b,"#ffcd7f",1]]){
    if(i===null)continue;
    const X=xx(pt(i,a)),Y=yy(pt(i,b)),radius=d?14:10;
    if(Math.abs(pt(i,c)-p[c])>.6)ctx.setLineDash([6,4]);
    ctx.strokeStyle="#101518";ctx.lineWidth=7;ctx.strokeRect(X-radius,Y-radius,2*radius,2*radius);
    ctx.strokeStyle=col;ctx.lineWidth=4;ctx.strokeRect(X-radius,Y-radius,2*radius,2*radius);ctx.setLineDash([]);
    const label=d?"B":"A";
    ctx.font="bold 23px sans-serif";ctx.lineWidth=4;ctx.strokeStyle="black";ctx.fillStyle=col;
    const x0=clamp(X+(d?17:-32),4,L-21),y0=clamp(Y+(d?29:-16),24,L-3);
    ctx.strokeText(label,x0,y0);ctx.fillText(label,x0,y0);
  }
}
function paint(){
  if(!raw)return;
  const rank=state.result?.rank||initial;
  for(const f of planes)slice(f,rank);
  const p=state.cursor,q=index(p),u=nodes[q]-1;
  by("xyz").textContent=axis.map((name,i)=>name+" "+(p[i]+origin[i])).join("   ·   ");
  const tag=u<0?"unassigned":"rank "+initial[u]+(rank[u]!==initial[u]?" → "+rank[u]:"");
  by("current").textContent="CT "+raw[q]+"   ·   "+tag;
  for(const k of ["a","b"]){
    const i=state[k],info=by(k+"Info");by("focus"+k.toUpperCase()).disabled=i===null;
    info.textContent=i===null?"Choose a measured point":"#"+i+"   ·   rank "+initial[bit(i)]+(rank[bit(i)]===initial[bit(i)]?"":" → "+rank[bit(i)])+"\n"+world(i).join(", ");
    info.style.whiteSpace="pre-line";
  }
}
function rule(d){
  if(d.a===null||outside[d.a]||(d.b!==null&&outside[d.b]))throw Error("Choose measured points inside the volume.");
  return [bit(d.a),d.b===null?null:bit(d.b),d.delta];
}
function solveBatch(edits){
  if(!edits.length)return null;
  const rules=edits.map(rule);
  if(!cfg.graph)return null;
  return previewCut(cfg.graph,rules);
}
function message(pending=false){
  by("keep").disabled=!state.pending;
  by("cancel").disabled=!state.pending;
  by("saved").textContent=String(state.edits.length);
  by("download").disabled=!state.edits.length;
  by("undo").disabled=!state.edits.length;
  by("state").textContent=pending?"PREVIEW":(state.edits.length?"KEPT":"ORIGINAL");
  const r=state.result;
  by("summary").textContent=pending?"With this preview":state.edits.length?"With kept corrections":"Unchanged";
  by("result").textContent=!cfg.graph&&(pending||state.edits.length)?"Solve in CLI":fmt(r?.moved||0)+" voxels";
  by("cost").textContent=!cfg.graph?"Preview unavailable for large graphs":fmt(r?.nodes||0)+" "+cfg.kind+" moved  ·  cost "+fmt(r?.energy??cfg.cost);
  by("edits").replaceChildren();
  state.edits.forEach((e,i)=>{
    const label=e.b===null?"Pin #"+e.a+" at "+e.delta:"#"+e.a+" − #"+e.b+" = "+signed(e.delta);
    const row=make("li",label+" ");const btn=make("button","Remove");
    btn.setAttribute("aria-label","Remove correction "+(i+1));btn.onclick=()=>discard(i);
    row.append(btn);by("edits").append(row);
  });
  for(const [k,btn] of Array.from(by("questions").children).entries())btn.setAttribute("aria-pressed",String(state.q===k));
  paint();
}
function clear(){
  state.pending=null;state.q=-1;
  state.result=solveBatch(state.edits);
  notice("Only kept corrections are shown.");message();
}
function discard(i){
  const keep=state.edits.filter((_,j)=>i!==j);
  const next=solveBatch(keep);
  state.edits=keep;state.pending=null;state.result=next;state.q=-1;
  notice("Correction removed.");message();
}
function pendingRule(){
  const pin=by("kind").value==="pin";
  const a=state.a,b=pin?null:state.b;
  if(a===null||(!pin&&b===null))throw Error("Set the required point or points at the cursor.");
  const d=by("delta").valueAsNumber;
  if(!by("delta").checkValidity()||!Number.isInteger(d))throw Error("Use a whole number for this relation.");
  if(b!==null&&bit(a)===bit(b))throw Error("These points already share a graph node. Choose another contact or pin A.");
  return {a,b,delta:d};
}
function preview(){
  try{
    const e=pendingRule();
    if(state.edits.length>=10000)throw Error("Review limit reached.");
    if(state.edits.some(d=>d.a===e.a&&d.b===e.b&&d.delta===e.delta))throw Error("This correction has already been kept.");
    const next=solveBatch([...state.edits,e]);
    state.pending=e;state.result=next;
    notice(cfg.graph?"Preview only. Check the CT and the changed material before keeping this correction.":"The full solver will check these equations during replay.");
    mode(cfg.graph?"preview":"original");message(true);
  }catch(err){
    clear();notice(err.message,true);
  }
}
function refreshForm(){
  const pin=by("kind").value==="pin";
  by("numberLabel").firstChild.textContent=pin?"Rank ":"Difference ";
  by("quick").hidden=pin;
  by("why").textContent=pin?"An absolute pin fixes A to the specified integer rank in the current graph.":"Use zero for the same sheet. A difference of +1 places A one rank above B in the fitted order.";
  by("test").textContent=cfg.graph?"Preview":"Stage";
}
function choose(i){
  const e=cfg.proposals[i];
  state.a=e.a;state.b=e.b;state.q=i;
  by("delta").value=e.delta;by("kind").value="pair";refreshForm();
  move(at(e.a).map((x,d)=>(x+pt(e.b,d))/2),true);
  preview();
}
function pick(which){
  const v=state.cursor,g=nodes[index(v)]-1;
  let best=12**2+1e-9,chosen=null;
  for(let i=0;i<groups.length;i++){
    if(outside[i]||(g>=0&&bit(i)!==g))continue;
    const d=(pt(i,0)-v[0])**2+(pt(i,1)-v[1])**2+(pt(i,2)-v[2])**2;
    if(d<best){chosen=i;best=d;}
  }
  if(chosen===null){notice("No eligible measured center within 12 voxels. Select a nearby point on the sheet.",true);return;}
  clear();state[which]=chosen;
  const a=state.a,b=state.b;
  if(a!==null){
    if(by("kind").value==="pin")by("delta").value=initial[bit(a)];
    else if(b!==null)by("delta").value=initial[bit(a)]-initial[bit(b)];
  }
  notice("Point "+which.toUpperCase()+" is "+Math.sqrt(best).toFixed(2)+" voxels from the cursor.");
  message();
}
function exportDoc(){
  if(!state.edits.length)return;
  const doc={...cfg.template,equations:state.edits};
  const url=URL.createObjectURL(new Blob([JSON.stringify(doc,null,2)+"\n"],{type:"application/json"}));
  const link=document.createElement("a");link.href=url;link.download="corrections.json";
  document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),3000);
  notice("Kept corrections exported. See the verification commands below.");
}
function bind(){
  for(const e of by("views").children)e.onclick=()=>mode(e.dataset.mode);
  by("opacity").oninput=by("contrast").oninput=paint;
  by("zoom").onchange=()=>zoom(by("zoom").value);
  by("resetView").onclick=()=>{by("contrast").value=100;by("opacity").value=48;zoom(1);};
  for(const k of ["A","B"]){
    by("at"+k).onclick=()=>pick(k.toLowerCase());
    by("focus"+k).onclick=()=>move(at(state[k.toLowerCase()]),true);
  }
  by("jump").onclick=()=>{
    by("goto").hidden=!by("goto").hidden;
    for(let i=0;i<3;i++){const e=by("g"+"xyz"[i]);e.min=origin[i];e.max=origin[i]+dims[i]-1;e.value=state.cursor[i]+origin[i];}
  };
  by("go").onclick=()=>{
    const xyz=axis.map((_,i)=>by("g"+"xyz"[i]).valueAsNumber-origin[i]);
    if(!xyz.every((v,i)=>Number.isInteger(v)&&v>=0&&v<dims[i])){notice("Enter integer scan coordinates inside this crop.",true);return;}
    move(xyz,true);notice("Cursor moved.");
  };
  by("kind").onchange=()=>{clear();refreshForm();if(by("kind").value==="pin"&&state.a!==null)by("delta").value=initial[bit(state.a)];else by("delta").value=0;};
  by("delta").oninput=()=>{if(state.pending)clear();};
  for(const [id,d]of [["minus",-1],["same",0],["plus",1]]){
    by(id).onclick=()=>{by("delta").value=d;state.q=-1;preview();};
  }
  by("test").onclick=preview;by("cancel").onclick=clear;
  by("keep").onclick=()=>{
    if(!state.pending)return;
    state.edits.push(state.pending);state.pending=null;state.q=-1;message();
    notice("Kept locally. Save JSON to use this correction outside the page.");
  };
  by("undo").onclick=()=>discard(state.edits.length-1);by("download").onclick=exportDoc;
  by("qCount").textContent=cfg.proposals.length+" candidates";
  by("review").hidden=!cfg.proposals.length;
  cfg.proposals.forEach((q,j)=>{
    const btn=make("button","");
    btn.append(make("strong",String(j+1).padStart(2,"0")+"   "+(q.delta===0?"JOIN":"SEPARATE "+signed(q.delta))),
          make("span",fmt(q.moved)+" voxels"));
    btn.onclick=()=>choose(j);by("questions").append(btn);
  });
  let raf=false;
  window.addEventListener("resize",()=>{if(!raf){raf=true;requestAnimationFrame(()=>{paint();raf=false;});}});
}
async function start(){
  if(!("DecompressionStream"in window))throw Error("Use a current browser with gzip decompression to open the local CT.");
  if(new Uint8Array(new Uint16Array([1]).buffer)[0]!==1)throw Error("This preview needs a little-endian machine.");
  if(cfg.format!=="scrollphase/inspector/1"||dims.length!==3||voxels>320**3)throw Error("Unsupported packet.");
  const NodeType=cfg.unit===2?Uint16Array:Uint32Array;
  raw=await array("ct",cfg.bytes===1?Uint8Array:Uint16Array,voxels);
  nodes=await array("nodes",NodeType,voxels);
  groups=await array("groups",NodeType,cfg.count);
  xyz=await array("xyz",Float32Array,cfg.count*3);
  outside=await array("outside",Uint8Array,cfg.count);
  const w=new Uint32Array(initial.length);
  let mass=0;
  for(const i of nodes){if(i>initial.length)throw Error("Region outside the graph.");if(i){w[i-1]++;mass++;}}
  if(mass!==cfg.material||cfg.graph&&!w.every((v,i)=>v===cfg.graph.weight[i]))throw Error("Material count disagrees with the graph.");
  if(!groups.every(v=>v<initial.length))throw Error("Measured point has no region.");
  if(cfg.graph){
    const base=previewCut(cfg.graph,[]);
    if(base.moved||base.energy!==cfg.cost)throw Error("The saved assignment is inconsistent with the preview.");
  }
  by("shape").textContent=dims.join(" × ")+" voxels   ·   "+cfg.voxel_um.toFixed(3)+" µm";
  by("source").textContent=fmt(cfg.count)+" observations   ·   "+fmt(initial.length)+" "+cfg.kind;
  by("finger").textContent="Run "+cfg.template.basis.slice(0,16)+"   ·   CT "+cfg.template.ct.slice(0,12);
  by("solverNote").textContent=cfg.graph?"The browser finds a minimum-cost assignment satisfying every kept equation, then minimizes the number of assigned voxels that change rank. A dashed marker lies outside the displayed slice. The command-line replay checks the result against the original graph.":"This large graph supports point selection and export. The command-line solver is needed for verification and new assignments.";
  if(!cfg.graph){
    for(const tag of by("views").children)if(["changes","preview"].includes(tag.dataset.mode))tag.disabled=true;
    state.mode="original";by("state").textContent="SELECT";
  }
  by("app").hidden=false;by("loading").hidden=true;
  state.anchor=state.cursor.slice();
  panel(0,1,2);panel(0,2,1);panel(1,2,0);bind();refreshForm();
  if(cfg.proposals.length){
    const q=cfg.proposals[0];state.a=q.a;state.b=q.b;by("delta").value=q.delta;
    move(at(q.a).map((x,d)=>(x+pt(q.b,d))/2),true);
    notice("First contact located. Preview to inspect a possible change.");
  }else notice("Select two points at the cursor.");
  mode("original");message();document.body.dataset.ready="true";
}
start().catch(e=>{by("loading").hidden=false;by("loading").textContent=e.message;by("loading").className="error";document.body.dataset.failed="true";console.error(e);});"""

if __name__ == "__main__":
    main()
