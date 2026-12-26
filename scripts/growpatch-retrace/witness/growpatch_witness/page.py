"""Self-contained presentation shell. No remote code, fonts or requests."""

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>GrowPatch · Inspect the winding</title>
<style>
:root{color-scheme:dark;--paper:#111716;--ink:#f4f2e8;--dim:#b5c1bb;--border:#384640;--panel:#18201e;--mint:#81f3d8;--gold:#ffb464;--mono:ui-monospace,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.5 system-ui,sans-serif}
main{max-width:1290px;margin:auto;padding:12px clamp(14px,3vw,48px) 42px}
header,.row,.controls,.legend,.switches,.meta{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;justify-content:space-between}
header{border-bottom:1px solid var(--border);padding:7px 0 14px}header b{display:flex;align-items:center;gap:10px;letter-spacing:.05em;font-size:15px}
.kicker,.tag,.value,.unit{font-family:var(--mono);font-size:12px;letter-spacing:.06em}.kicker{text-transform:uppercase;color:var(--mint)}
.tag{color:var(--dim)}h1{font:normal clamp(32px,3.3vw,48px)/1.1 Georgia,serif;margin:24px 0 10px;letter-spacing:-.025em}
h2,p,figure{margin:0}h2{font-size:16px;font-weight:580}.intro,.note,figcaption{color:var(--dim)}
.intro{max-width:82ch}.controls{padding:18px 0 14px;align-items:flex-end}
select,button{background:#202c28;color:var(--ink);border:1px solid #617369;border-radius:6px;min-height:44px;padding:8px 13px;font:inherit;cursor:pointer}
select{max-width:100%}button:hover,select:hover{border-color:var(--mint)}button:active{background:#304e44}
:focus-visible{outline:3px solid var(--mint);outline-offset:4px}
label{display:inline-flex;align-items:center;gap:8px;min-height:44px}input[type=checkbox]{width:18px;height:18px;accent-color:var(--mint)}
input[type=range]{width:100%;min-width:40px;min-height:42px;accent-color:var(--mint);margin:0;cursor:pointer}
.switches,.legend{justify-content:flex-start}.switches{gap:5px 16px}
.grid{display:grid;grid-template-columns:1fr 1.09fr;gap:18px;align-items:start}
.card{border:1px solid var(--border);border-radius:10px;padding:clamp(11px,1.5vw,20px);background:var(--panel);min-width:0}
.mapwrap{margin:13px 0 10px;position:relative;background:#0b100f}
canvas{display:block;width:100%;background:#0b100f;touch-action:manipulation;cursor:crosshair}
#map{aspect-ratio:1}.slice{aspect-ratio:2;margin-top:8px}
.legend,figcaption,.note{font-size:13px}.legend{gap:7px 13px;color:var(--dim)}
.bar{height:9px;background:linear-gradient(to right,#263941,#226965,#60b890,#ffd178,#ff815a);flex:1;max-width:160px;min-width:45px}
.badge{font:13px var(--mono);color:var(--mint)}.line{display:inline-block;width:20px;margin:0 6px 3px 0;border-bottom:3px solid var(--mint)}.bound{border-bottom:3px dashed var(--gold)}
.foot{border-top:1px solid var(--border);margin-top:15px;padding-top:13px;color:var(--dim)}
.sliceRow{padding:12px 0 0}.readout{display:grid;grid-template-columns:1fr 1fr 1fr;gap:9px;margin:14px 0 2px}
.readout div{padding:11px 0;border-top:1px solid var(--border)}.readout strong{font:20px/1.4 var(--mono);display:block}
.readout span{font-size:12px;color:var(--dim)}.scrub{display:grid;grid-template-columns:minmax(65px,auto) minmax(80px,1fr) 45px;gap:9px;align-items:center}.scrub output{text-align:right;font:14px var(--mono)}
#where{font:13px/1.7 var(--mono);margin-top:7px;overflow-wrap:anywhere}.note{margin-top:10px}
details{margin-top:18px;border-top:1px solid var(--border);padding:16px 0;color:var(--dim);max-width:100%}summary{cursor:pointer;color:var(--ink)}
code{font-family:var(--mono);font-size:12px;overflow-wrap:anywhere}details p{max-width:89ch;margin:10px 0}
@media(max-width:850px){main{max-width:650px}.grid{grid-template-columns:1fr}.controls{gap:5px}.readout strong{font-size:17px}}
@media(max-width:470px){body{font-size:14px}.switches{gap:4px 10px}.controls{align-items:flex-start}.controls>label{width:100%;display:grid;grid-template-columns:auto minmax(0,1fr)}.kicker,.tag{font-size:11px}header{gap:6px}.meta button{flex:1;font-size:13px}h1{margin-top:18px}h2{font-size:15px}}
@media print{.controls,.meta,.scrub{display:none}body{print-color-adjust:exact}.grid{grid-template-columns:1fr 1.1fr}}
</style></head><body><main>
<header><b><svg aria-hidden="true" width="29" height="28" viewBox="0 0 30 28" fill="none" stroke="#81f3d8" stroke-width="2"><path d="M1 12Q7 1 15 6T29 4M1 18Q7 7 15 12T29 10M1 24Q7 13 15 18T29 16"/></svg>GrowPatch <span class="tag">RETRACE</span></b><span class="kicker">Local CT review</span></header>
<h1>Inspect the winding</h1>
<p class="intro">Start at the outlined 9 × 9 window. Follow both traces through the same CT sections. A high review priority tells you where to look. It does not establish a sheet change.</p>
<noscript>This local file needs JavaScript to render the volume. The scores and selected windows are available beside it in review.json.</noscript>
<div class="controls">
<label>Window <select id="method" aria-label="Choose a window ranking">
<option value="return">Return paths</option><option value="matched">Matched model</option><option value="warning">Trace disagreement</option><option value="quality">Low quality</option><option value="gradient">Gradient path</option><option value="outer">Outer edge</option></select></label>
<div class="switches"><label><input type="checkbox" id="base" checked> Ordinary</label><label><input type="checkbox" id="alternative" checked> Bounded</label><button id="home">Center on window</button></div>
</div>
<div class="grid">
<section class="card" aria-label="Review window">
<div class="row"><h2>Ordinary surface</h2><span class="badge" id="cover"></span></div>
<div class="mapwrap"><canvas id="map" tabindex="0" aria-label="Review priorities and selected window. Arrow keys move one position. Home returns to the window." aria-describedby="keyboard read"></canvas></div>
<div class="legend"><span>Lower</span><div class="bar"></div><span>Higher priority</span><span>＋ Seed</span></div>
<p class="note" id="keyboard">Tap the map or use the arrow keys. Blank rays are outside the review set. The outlined window stays fixed as you move.</p>
<div class="foot">
<label class="scrub">Row<input id="row" aria-label="Chart row" type="range" min="24" max="104" step="1"><output id="rowval" for="row"></output></label>
<label class="scrub">Column<input id="column" aria-label="Chart column" type="range" min="24" max="104" step="1"><output id="colval" for="column"></output></label>
</div>
</section>
<section class="card" aria-label="Registered sections">
<div class="row"><h2>Cross-sections</h2><div class="legend"><span><i class="line"></i>Ordinary</span><span><i class="line bound"></i>Bounded</span></div></div>
<figure class="sliceRow"><figcaption class="row"><span id="rtitle">Along row</span><span class="value">Column →</span></figcaption>
<canvas class="slice" id="horizontal" tabindex="0" aria-label="Row section. Click to choose a column or use arrow keys." aria-describedby="read"></canvas></figure>
<figure class="sliceRow"><figcaption class="row"><span id="ctitle">Along column</span><span class="value">Row →</span></figcaption>
<canvas class="slice" id="vertical" tabindex="0" aria-label="Column section. Click to choose a row or use arrow keys." aria-describedby="read"></canvas></figure>
<div id="read" aria-live="polite" aria-atomic="true">
<div class="readout"><div><span>Priority rank</span><strong id="rank"></strong></div><div><span>Depth shift</span><strong id="shift"></strong></div><div><span>Warning</span><strong id="flag"></strong></div></div>
<p id="where"></p></div>
<p class="note">Signed depth increases down the screen. The vertical cursor marks the same point in both views. The white bar spans 20 native voxels. Depth shift is bounded minus ordinary.</p>
</section></div>
<div class="meta foot"><span id="caption"></span><button id="save">Save local view as PNG</button></div>
<details><summary>Source and interpretation</summary>
<p id="tile"></p><p id="calibration"></p>
<p>All ranks and inspection scores refer to the ordinary surface. Each control uses its own priorities. A white rectangle marks its selected window. Each panel covers nine grid steps in each direction counting cell widths. Top-ranked pixels can be outside the selected panel.</p>
<p>The CT sections use trilinear interpolation. Outside the volume is shown in blue-black. Traces break at missing vertices. Full-resolution geometry is available in the two source tifxyz proposals.</p>
<p id="choice"></p>
<p>Private file with embedded CT pixels. Keep it and any exports local. It works offline. No network or external storage is needed.</p>
<p>Source comparison SHA-256<br><code id="signature"></code></p>
</details>
</main>
<script type="application/json" id="payload">__PAYLOAD__</script>
<script>
"use strict";
const el = id => document.getElementById(id);
const data = JSON.parse(el("payload").textContent);
const record = data.record;
if(record.simulation){
  document.querySelector(".kicker").textContent="Simulated sheets · local review";
  document.title="GrowPatch · Simulated sheets";
}
const texture = Uint8Array.from(atob(data.data), c => c.charCodeAt(0));
delete data.data;
const state = {row:40, col:40, method:"return", ordinary:true, bounded:data.order.length>0};
const canvas = ["map","horizontal","vertical"].map(el);
const clamp = (v,a,b)=> Math.max(a,Math.min(b,v));
const chart = (y,x) => (y>=8&&y<73&&x>=8&&x<73) ? (y-8)*65+x-8 : -1;
const locationOf = ()=> state.row*81+state.col;
const slot = ()=> chart(state.row,state.col);
const swatches = [[38,57,65],[34,105,101],[96,184,144],[255,209,120],[255,129,90]];
function color(z) {
  const p=clamp(z,0,1)*4, i=Math.min(3,Math.floor(p));
  return swatches[i].map((v,k)=>Math.round(v+(p-i)*(swatches[i+1][k]-v)));
}
function backing(c,w,h) {
  const box=c.getBoundingClientRect(), scale=clamp(window.devicePixelRatio||1,1,3);
  const rw=Math.max(1,Math.round(box.width*scale)),rh=Math.max(1,Math.round(box.height*scale));
  if(c.width!==rw)c.width=rw;
  if(c.height!==rh)c.height=rh;
  const g=c.getContext("2d");
  g.setTransform(rw/w,0,0,rh/h,0,0);
  g.imageSmoothingEnabled=false;
  return g;
}
function offscreen(w,h,read){
  const c=document.createElement("canvas");
  c.width=w;c.height=h;
  const g=c.getContext("2d"),pixels=g.createImageData(w,h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=4*(y*w+x),v=read(x,y);
    pixels.data[i]=v[0];pixels.data[i+1]=v[1];pixels.data[i+2]=v[2];pixels.data[i+3]=255;
  }
  g.putImageData(pixels,0,0);
  return c;
}
const cache=new Map();
function surface(){
  const g=backing(canvas[0],81,81), method=state.method;
  const panel=record.windows[method];
  if(!cache.has(method))cache.set(method,offscreen(81,81,(x,y)=>{
    const r=data.rank[method][chart(y,x)];
    return r?color(r/record.eligible):[12,19,19];
  }));
  g.drawImage(cache.get(method),0,0);
  g.setLineDash([]);
  for(const [color,width] of [["#070c0b",0.77],["#fffdf0",0.35]]){
    g.strokeStyle=color;g.lineWidth=width;
    g.strokeRect(panel.column-28,panel.row-28,9,9);
    g.beginPath();g.moveTo(39,40.5);g.lineTo(42,40.5);
    g.moveTo(40.5,39);g.lineTo(40.5,42);g.stroke();
    g.beginPath();g.arc(state.col+.5,state.row+.5,1.15,0,2*Math.PI);g.stroke();
  }
  g.strokeStyle="#fff9ddad";g.lineWidth=.14;
  g.beginPath();g.moveTo(0,state.row+.5);g.lineTo(81,state.row+.5);
  g.moveTo(state.col+.5,0);g.lineTo(state.col+.5,81);g.stroke();
}
function slice(c,along){
  const g=backing(c,162,81), pos=locationOf();
  const reference=data.ct[pos]??data.order[pos]??0;
  const first=clamp(Math.round(reference)+128-40,0,176);
  const fixed=along?state.row:state.col, marker=along?state.col:state.row;
  const index=x=>along?fixed*81+x:x*81+fixed;
  const bg=offscreen(81,81,(x,y)=>{
    const u=along?x:fixed,v=along?fixed:x;
    const val=texture[(v*257+first+y)*81+u];
    return val===0?[9,25,34]:[val,val,val];
  });
  g.drawImage(bg,0,0,162,81);
  g.save();g.lineJoin="round";g.lineCap="round";
  function trace(arr,ink,dash){
    g.setLineDash(dash);
    for (const [color,width] of [["#081310dc",1.55],[ink,.77]]){
      let active=false;g.beginPath();
      for(let x=0;x<81;x++){
        const d=arr[index(x)];
        if(d===null||d===undefined){active=false;continue;}
        const py=d+128-first+.5;
        if(active)g.lineTo(2*x+1,py);else g.moveTo(2*x+1,py);
        active=true;
      }
      g.lineWidth=width;g.strokeStyle=color;g.stroke();
    }
  }
  if(state.ordinary)trace(data.ct,"#81f3d8",[]);
  if(state.bounded)trace(data.order,"#ffb464",[2.7,2.2]);
  g.setLineDash([]);
  const xpos=marker*2+1;
  for(const [color,width] of [["#000b",.91],["#fffce9",.38]]){
    g.beginPath();g.moveTo(xpos,0);g.lineTo(xpos,81);
    g.strokeStyle=color;g.lineWidth=width;g.stroke();
  }
  g.fillStyle="#050b0bbf";g.fillRect(131,72,28,6);
  g.fillStyle="#fffce9";g.fillRect(135,74.4,20,1.1);
  g.restore();
}
function render(){
  const ix=slot(), pos=locationOf(), p=record.windows[state.method];
  const a=data.ct[pos], b=data.order[pos];
  const rank=data.rank[state.method][ix];
  const seen=record.eligible;
  el("row").value=state.row+24;el("column").value=state.col+24;
  el("rowval").textContent=state.row+24;el("colval").textContent=state.col+24;
  el("cover").textContent=p.seen+" / 81 in scope";
  el("rtitle").textContent="Along row "+(state.row+24);
  el("ctitle").textContent="Along column "+(state.col+24);
  el("rank").textContent=rank?("#"+(seen-rank+1)):"—";
  el("flag").textContent=rank?(data.flags[ix]?"Yes":"No"):"—";
  el("shift").textContent=(a==null||b==null)?"—":((b-a>0?"+":"")+(b-a).toFixed(1)+" vx");
  const xyz=data.point.map((v,i)=>v+2*(state.col-40)*data.frame[0][i]+2*(state.row-40)*data.frame[1][i]+(a??0)*data.frame[2][i]);
  el("where").textContent="Row "+(state.row+24)+" · Column "+(state.col+24)+" · "+(a==null?"No ordinary vertex":"XYZ ≈ "+xyz.map(x=>x.toFixed(1)).join(", "))+(b==null?" · Bounded missing":"");
  el("tile").textContent="Selected window at row "+p.row+" and column "+p.column+". It includes "+p.flags+" warnings in "+p.seen+" eligible positions. The whole annulus has "+record.flagged+" warnings at "+seen+" eligible positions.";
  surface();slice(canvas[1],true);slice(canvas[2],false);
}
function home(){
  const q=record.windows[state.method];
  state.row=q.row-24;state.col=q.column-24;render();
}
function shift(y,x){
  state.row=clamp(y,0,80);state.col=clamp(x,0,80);render();
}
canvas.forEach((c,i)=>{
  c.addEventListener("click",e=>{
    const r=c.getBoundingClientRect();
    const x=Math.floor((e.clientX-r.left)*81/r.width), y=Math.floor((e.clientY-r.top)*81/r.height);
    if(!i)shift(y,x);else if(i===1)shift(state.row,x);else shift(x,state.col);
  });
  c.addEventListener("keydown",e=>{
    const delta={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]};
    if(e.key==="Home"){e.preventDefault();home();}
    if(delta[e.key]){e.preventDefault();const v=delta[e.key];shift(state.row+v[0],state.col+v[1]);}
  });
});
el("method").addEventListener("change",e=>{state.method=e.target.value;home();});
el("home").addEventListener("click",home);
el("row").addEventListener("input",e=>shift(Number(e.target.value)-24,state.col));
el("column").addEventListener("input",e=>shift(state.row,Number(e.target.value)-24));
el("base").addEventListener("change",e=>{state.ordinary=e.target.checked;render();});
el("alternative").checked=state.bounded;
el("alternative").disabled=!state.bounded;
el("alternative").addEventListener("change",e=>{state.bounded=e.target.checked;render();});
el("signature").textContent=record.comparison_sha256;
el("caption").textContent=record.voxel_um+" µm per voxel · 2 voxels per grid step · Keep exports private";
el("calibration").textContent="CT gray range "+data.range.map(v=>v.toFixed(2)).join(" to ")+". The scale bar measures "+(20*record.voxel_um).toFixed(2)+" µm at the supplied pitch.";
el("choice").textContent="An experimental whole-chart score prefers the "+(record.experimental_choice==="order"?"bounded":"ordinary")+" surface. Inspect both before deciding. No correction was applied.";
el("save").addEventListener("click",()=>{
  const out=document.createElement("canvas");
  out.width=1880;out.height=1060;
  const g=out.getContext("2d");
  g.fillStyle="#111716";g.fillRect(0,0,out.width,out.height);
  g.fillStyle="#f4f2e8";g.font="bold 29px sans-serif";
  g.fillText("GrowPatch   /   "+el("method").selectedOptions[0].textContent+"   /   "+(record.simulation?"Simulated sheets":"Private CT review"),32,44);
  g.font="21px monospace";g.fillText(el("where").textContent,32,84);
  g.drawImage(canvas[0],32,116,880,880);
  g.drawImage(canvas[1],938,116,896,448);g.drawImage(canvas[2],938,574,896,448);
  g.font="19px sans-serif";g.fillStyle="#81f3d8";g.fillText("Ordinary "+(state.ordinary?"on":"off"),1100,79);
  g.fillStyle="#ffb464";g.fillText("Bounded "+(state.bounded?"on":"off"),1310,79);
  g.fillStyle="#f4f2e8";g.fillText("Row above · Column below",1550,79);
  g.font="16px monospace";g.fillText(record.comparison_sha256,32,1030);
  g.fillText("Scale bar 20 voxels   ·   "+record.voxel_um+" µm/voxel",938,1048);
  out.toBlob(blob=>{
    if(!blob)return;
    const a=document.createElement("a");a.href=URL.createObjectURL(blob);
    a.download="private-review-"+(state.row+24)+"-"+(state.col+24)+".png";
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  });
});
let pending=false;
function schedule(){
  if(!pending){pending=true;requestAnimationFrame(()=>{pending=false;render();});}
}
new ResizeObserver(schedule).observe(el("map"));
window.addEventListener("resize",schedule);
home();
</script></body></html>"""
