"""Self-contained review surface. No third-party code or web resources."""

TEMPLATE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>Layer review · GrowPatch Retrace</title>
<style>
:root{--ink:#123631;--muted:#46635e;--teal:#00685f;--rim:#c9d8d1;--night:#0a2728;--cream:#f2f4ee;--gold:#ffbd45;--coral:#fa8266;--cyan:#63e6ea;--slate:#486064;--ghost:#b8ccc5;--code:ui-monospace,Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}body{margin:0;background:var(--cream);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
header{background:var(--night);color:#eef8ee}main,.bar{width:min(1260px,94vw);margin:auto}
.bar,nav,.line,.headline,.keys,.actions,.spread,.control{display:flex;gap:14px;align-items:center}
.bar{min-height:66px}.grow{flex:1 1 auto}.push{margin-left:auto}
.brand{font-size:17px;letter-spacing:-.25px;font-weight:720;display:flex;align-items:center;gap:10px}
.brand svg{width:35px}.brand span{color:#a7c5bd;font-size:15px;letter-spacing:0;font-weight:450}
.badge,.tag{display:inline-block;border-radius:4px;padding:5px 10px;font-size:12px;font-weight:700}
.badge{color:#ffdf9e;background:#384138;letter-spacing:.5px;text-transform:uppercase}
.local{color:#b6f2e4;background:#184540}.tag{background:#e2efea;color:var(--teal);font:600 13px var(--code)}
button{color:var(--ink);background:#fff;border:1px solid #aec4bc;border-radius:7px;min-height:44px;min-width:44px;font:inherit;font-weight:620;padding:8px 14px;cursor:pointer}
button:hover{background:#e7f3ee}button.primary{background:var(--teal);color:white;border-color:var(--teal)}
button.primary:hover{background:#005149}button:disabled{cursor:default;opacity:.5}
button:focus-visible,input:focus-visible,summary:focus-visible,canvas:focus-visible{outline:3px solid #d77821;outline-offset:3px}
#save{border:1px solid #50736c;background:#133936;color:white;font-size:14px}#save:hover{background:#245550}
.headline{justify-content:space-between;flex-wrap:wrap;padding:24px 0 20px}
h1{font-size:clamp(28px,3.3vw,38px);line-height:1.14;margin:0 0 5px;letter-spacing:-1.3px}
h2{font-size:18px;margin:0;line-height:1.3;letter-spacing:-.3px}p{margin:0;color:var(--muted)}
.stat{display:block;text-align:right;font-variant-numeric:tabular-nums}.stat b{font-size:22px;letter-spacing:-.6px}
.stat small{font-size:13px;color:var(--muted)}.panels{display:grid;grid-template-columns:1fr 2fr;gap:16px}
section,article{border:1px solid var(--rim);background:#fff;border-radius:13px;min-width:0;padding:16px 18px}
section{display:flex;flex-direction:column}
.spread{justify-content:space-between;min-height:32px;gap:8px}
.keys{font-size:13px;color:#385552;gap:8px 15px;flex-wrap:wrap;min-height:44px}
.key{display:flex;align-items:center;gap:7px}.sq,.dash{display:inline-block;flex-shrink:0}
.sq{width:12px;height:12px;border-radius:2px;box-shadow:inset 0 0 0 1px #16383230}
.shift{background:var(--gold)}.gone{background:var(--coral)}.common{background:var(--slate)}
.dash{width:24px;height:0;border-top:3px solid #008c9c}.bound{border-top:3px dashed #b87302}
label{font-size:14px;color:var(--muted);display:inline-flex;align-items:center;font-weight:550;gap:7px}
input{cursor:pointer;accent-color:var(--teal);margin:0}input[type=checkbox]{width:19px;height:19px}
.toggle{min-height:44px;margin:-6px 0}
.canvasBox{position:relative;width:100%;background:#0c2428;border-radius:6px;overflow:visible;margin:auto 0}
canvas{width:100%;height:100%;display:block;border-radius:6px;touch-action:manipulation;cursor:crosshair}
.mapbox{aspect-ratio:1}.ctbox{aspect-ratio:2.09}
.caption{color:var(--muted);font-size:13px;margin-top:12px;min-height:20px;display:flex;gap:8px;justify-content:space-between}
.under{display:grid;grid-template-columns:minmax(310px,1fr) 2fr;gap:16px;margin:16px 0}
.control{gap:10px}.control label{min-width:61px}.control output,.num{font-family:var(--code);font-variant-numeric:tabular-nums;font-size:14px}
.control output{min-width:64px;text-align:right;color:var(--ink)}
.control input{width:100%;min-width:10px;height:44px;flex:1}
.actions{gap:8px;margin-top:8px}.actions .primary{flex:1}
#helpKeys,.tiny{color:var(--muted);font-size:13px}
#helpKeys{margin-top:8px}.call{font-size:14px;line-height:1.4;font-weight:650;padding:5px 9px;border-radius:5px;background:#e3efeb;color:#116253}
.call.warn{background:#ffebc7;color:#754008}.call.drop{background:#ffe4db;color:#922f1b}
.table{display:grid;grid-template-columns:minmax(95px,1.2fr) repeat(4,minmax(0,1fr));align-items:center;font:14px var(--code);margin:12px 0 9px;text-align:right}
.table>*{padding:9px 1px;border-bottom:1px solid #d9e3dc}
.table>span:nth-child(5n+1){text-align:left;font:600 14px system-ui,sans-serif}
.table .low{font-weight:500;font-size:12px;color:var(--muted);font-family:system-ui,sans-serif}
#note{font-size:14px}details{margin:8px auto 22px;font-size:14px;color:var(--muted)}
summary{cursor:pointer;padding:12px 0;font-weight:630;color:var(--ink)}
details p{margin:7px 0;max-width:95ch}#fingerprint{overflow-wrap:anywhere;font:13px var(--code)}
#exportState{font-size:13px}.sr{position:absolute;clip-path:inset(50%);height:1px;width:1px;overflow:hidden}
@media(max-width:1020px){.panels,.under{grid-template-columns:minmax(292px,1fr) 1.6fr}
section,article{padding:13px}.keys{min-height:53px}.bar,nav,.line{gap:9px}.caption{flex-wrap:wrap}.ctbox{aspect-ratio:1.8}}
@media(max-width:790px){
.panels,.under{grid-template-columns:1fr;gap:10px}.under{margin:10px 0}
.bar{min-height:60px}.brand{font-size:15px}.brand svg{width:27px}.brand span,#exportState{display:none}
.headline{padding:16px 0;gap:10px}.stat{text-align:left}.stat b{font-size:17px}.stat small{display:inline;margin-left:8px}.stat br{display:none}
.mapbox{max-width:350px;align-self:center}.keys{min-height:42px}.ctbox{aspect-ratio:1.65}
.table{font-size:13px;grid-template-columns:minmax(82px,1.15fr) repeat(4,minmax(0,1fr))}
.table>span:nth-child(5n+1){font-size:13px}.badge{font-size:10px;padding:4px 6px}
#save{font-size:13px;padding:7px 10px}.caption{margin-top:8px}
}
@media(max-width:440px){main,.bar{width:94%}.brand{gap:6px}.badge{letter-spacing:0}
h2{font-size:16px}.spread{flex-wrap:wrap}.caption,.keys,.tiny{font-size:12px}.keys{gap:4px 10px}
.table{font-size:12px;grid-template-columns:75px repeat(4,minmax(0,1fr))}.table>span:nth-child(5n+1){font-size:12px}
.table>.low{font-size:11px}section,article{padding:12px}.stat small{margin-left:3px}.actions button{font-size:14px;padding:9px}.actions{gap:6px}
}
@media(max-width:356px){.brand svg{display:none}.keys{padding:6px 0}.badge{font-size:9px}.table{font-size:10.5px;grid-template-columns:64px repeat(4,minmax(0,1fr))}.table>span:nth-child(5n+1){font-size:11px}}
</style></head>
<body>
<header><div class="bar">
<div class="brand"><svg aria-hidden="true" viewBox="0 0 36 32" fill="none" stroke="#83dbbb" stroke-width="2.4" stroke-linecap="round"><path d="M3 10Q10 2 18 8T33 6"/><path d="M3 17Q10 9 18 15T33 13"/><path d="M3 24Q10 16 18 22T33 20" stroke="#f2cc82"/></svg>GrowPatch <span> / Retrace</span></div>
<span id="mode" class="badge"></span><span class="push" role="status" id="exportState"></span>
<button id="save" type="button">Save PNG ↓</button></div></header>
<main><div class="headline"><div><h1>Layer review</h1><p id="subtitle">Compare two traces against the same measured section.</p></div>
<div class="stat"><b id="summary"></b><br><small id="summaryNote"></small></div></div>
<div class="panels">
<section aria-labelledby="mapTitle">
<div class="spread"><h2 id="mapTitle">Disagreement map</h2><span id="size" class="tag"></span></div>
<div class="keys" id="mapKey"><span class="key"><i class="sq shift"></i>Shift ≥4 vox</span><span class="key"><i class="sq gone"></i>Dropped</span><span class="key"><i class="sq common"></i>Unmarked</span></div>
<div class="canvasBox mapbox"><canvas id="map" tabindex="0" role="img" aria-describedby="mapKey helpKeys live" aria-label="Choose a row and column. Arrow keys move one site.">Use the row and column controls below.</canvas></div>
<div class="caption"><span id="mapLabel"></span><span>White line marks the row</span></div>
</section>
<section aria-labelledby="sliceTitle">
<div class="spread"><h2 id="sliceTitle">Section through the volume</h2><label class="toggle"><input type="checkbox" id="raw"> Hide traces</label></div>
<div class="keys" id="sliceKey"><span class="key"><i class="dash"></i>Ordinary</span><span class="key"><i class="dash bound"></i>Bounded</span><span class="push tiny" id="window"></span></div>
<div class="canvasBox ctbox"><canvas id="section" tabindex="0" role="img" aria-label="Intensity section with signed depth increasing down. Select a column." aria-describedby="sliceKey helpKeys live">See signed depths and world positions below.</canvas></div>
<div class="caption"><span id="sectionLabel"></span><span id="pitch"></span></div>
</section></div>
<div class="under">
<article aria-label="Move through positions">
<div class="control"><label for="row">Row</label><input type="range" id="row" min="0" step="1"><output for="row" id="rowOut"></output></div>
<div class="control"><label for="col">Column</label><input type="range" id="col" min="0" step="1"><output for="col" id="colOut"></output></div>
<nav class="actions" aria-label="Navigate differences"><button type="button" id="previous" aria-label="Previous difference">←</button><button type="button" id="next" class="primary">Next difference →</button><button type="button" id="center">Seed</button></nav>
<p id="helpKeys">Tap a position or focus a plot and use the arrow keys.</p>
</article>
<article aria-label="Numerical comparison">
<div class="spread"><h2 id="siteTitle">Selected site</h2><span class="call" id="call"></span></div>
<div class="table" id="numbers" role="group" aria-label="Comparison at the selected site">
<span class="low">Trace</span><span class="low">X</span><span class="low">Y</span><span class="low">Z</span><span class="low">Depth</span>
<span>Ordinary</span><span id="a0"></span><span id="a1"></span><span id="a2"></span><span id="a3"></span>
<span>Bounded</span><span id="b0"></span><span id="b1"></span><span id="b2"></span><span id="b3"></span>
</div>
<p id="note"></p><div role="status" aria-live="polite" class="sr" id="live"></div>
</article></div>
<details><summary>How to read this view and check its source</summary>
<p id="source"></p><p id="fingerprint"></p>
<p>Rows and columns count from zero, two native voxels apart. The section follows the fitted survey frame. The horizontal axis runs across columns. Signed depth increases downward along the seed normal. The section fits each row to the two traces. Each axis has the same scale. The gray strip at lower right gives distance in native voxels. Outside the available scan, the image is dark teal.</p>
<p>The map marks ordinary vertices that moved by at least four voxels along the seed normal or disappeared. An empty cell has no ordinary vertex. Coincident traces can still follow the wrong sheet. Check the underlying intensity before using either trace. This view does not edit or merge a surface.</p>
<p>Keep the HTML and any exported PNG private. They contain local image samples and positions. Grayscale is for inspection only. No reading, ink score, hand label or reference surface enters this display.</p>
</details>
<noscript>This local review needs JavaScript to render. Its original TIFFs remain available in the comparison folder.</noscript>
</main>
<script>
"use strict";
const data=__DATA__;
const $=id=>document.getElementById(id),n=data.n,mid=(n-1)/2,m=$("map"),s=$("section"),raw=$("raw"),marks=data.marks;
const simulated=data.signature===null,flagged=new Set(marks),fmt=x=>x.toLocaleString("en-US"),clamp=(x,l,h)=>Math.max(l,Math.min(h,x));
const ct=Uint8Array.from(atob(data.ct),c=>c.charCodeAt(0));data.ct="";
const rgb={empty:"#142d31",still:"#486064",shift:"#ffbd45",dropped:"#fa8266",a:"#63e6ea",b:"#ffc54f",white:"#ffffff"};
const accepted=data.baseline.filter(Boolean).length;
const moved=marks.filter(i=>data.bounded[i]).length;
$("mode").textContent=simulated?"Simulation":"Local CT";
if(!simulated)$("mode").classList.add("local");
$("summary").textContent=fmt(marks.length)+" of "+fmt(accepted)+" sites marked";
$("summaryNote").textContent=fmt(moved)+" moved · "+fmt(marks.length-moved)+" dropped";
$("size").textContent=n+" × "+n;
$("pitch").textContent=simulated?"Simulation · native voxels":data.um+" µm per voxel";
$("window").textContent="Grayscale "+data.limits.map(x=>x.toFixed(1)).join(" – ");
$("source").textContent=simulated?"Simulated cut between two layers. Seed 144, minimum spacing 7 voxels. Both traces were computed on artificial data.":"The scan and both available proposals were replayed against the supplied comparison digest before export. This file includes resampled sections and coordinates. Use the source comparison for reproducible analysis.";
$("fingerprint").textContent=simulated?"":"Comparison SHA-256  "+data.signature;
if(simulated)$("subtitle").textContent="Explore a cut between two synthetic layers. Check each trace against the section.";
else if(!data.bounded.length)$("subtitle").textContent="Only the ordinary trace is available. The bounded solver abstained.";
$("row").max=$("col").max=n-1;
$("next").disabled=$("previous").disabled=!marks.length;
const raster=document.createElement("canvas"),ctx=raster.getContext("2d",{alpha:false});
raster.width=n;raster.height=257;
let pos=mid*n+mid;
const closest=(arr)=>arr.reduce((a,b)=>Math.hypot((a%n)-mid,Math.floor(a/n)-mid)<=Math.hypot((b%n)-mid,Math.floor(b/n)-mid)?a:b);
const shifts=marks.filter(i=>data.bounded[i]);
if(marks.length)pos=closest(shifts.length?shifts:marks);
let row=Math.floor(pos/n),col=pos%n,oldRow=-1,view=null,planned=false;
function prep(canvas){
 const r=canvas.getBoundingClientRect(),dpr=Math.min(2,window.devicePixelRatio||1);
 const w=r.width,h=r.height,bw=Math.max(1,Math.round(dpr*w)),bh=Math.max(1,Math.round(dpr*h));
 if(canvas.width!==bw||canvas.height!==bh){canvas.width=bw;canvas.height=bh}
 const c=canvas.getContext("2d",{alpha:false});
 c.setTransform(bw/w,0,0,bh/h,0,0);return {c,w,h};
}
const chart=document.createElement("canvas");chart.width=n;chart.height=n;
const cells=chart.getContext("2d",{alpha:false});
for(let i=0;i<n*n;i++){
 cells.fillStyle=flagged.has(i)?(data.bounded[i]?rgb.shift:rgb.dropped):data.baseline[i]?rgb.still:rgb.empty;
 cells.fillRect(i%n,Math.floor(i/n),1,1)
}
function stroke(c,color,width,x,y,u,v,dash=[]){
 c.beginPath();c.setLineDash(dash);c.lineWidth=width;c.strokeStyle=color;c.moveTo(x,y);c.lineTo(u,v);c.stroke();c.setLineDash([])
}
function dot(c,color,x,y,r){
 c.beginPath();c.fillStyle=color;c.arc(x,y,r,0,2*Math.PI);c.fill();
}
function drawMap(){
 const {c,w,h}=prep(m),x=(col+.5)*w/n,y=(row+.5)*h/n;
 c.imageSmoothingEnabled=false;c.drawImage(chart,0,0,w,h);
 if(n<=65&&w/n>4){c.fillStyle="rgba(0,0,0,.12)";
 for(let j=1;j<n;j++){c.fillRect(j*w/n-.35,0,.7,h);c.fillRect(0,j*h/n-.35,w,.7)}}
 stroke(c,"#0a2529",3,0,y,w,y);stroke(c,"#ffffff",1.4,0,y,w,y);
 stroke(c,"rgba(255,255,255,.75)",1,x,0,x,h,[4,4]);
 const p=Math.max(6,Math.min(11,w/n));
 c.strokeStyle="#0d2328";c.lineWidth=5;c.strokeRect(x-p,y-p,p*2,p*2);
 c.strokeStyle="#fff";c.lineWidth=2;c.strokeRect(x-p,y-p,p*2,p*2);
}
function rasterRow(){
 if(oldRow===row)return;
 let im=ctx.createImageData(n,257),j=row*n*257;
 for(let i=0;i<257*n;i++){
  const z=ct[j+i],v=z?Math.round((z-1)*255/254):0;
  im.data[4*i]=z?v:11;im.data[4*i+1]=z?v:38;im.data[4*i+2]=z?v:41;im.data[4*i+3]=255
 }
 ctx.putImageData(im,0,0);oldRow=row;
}
function trace(c,arr,x,y,color,dashed){
 c.save();c.beginPath();let down=false;
 for(let j=0;j<n;j++){
  const a=arr[row*n+j];
  if(!a){down=false;continue}
  if(down)c.lineTo(x(j),y(a[3]));else c.moveTo(x(j),y(a[3]));down=true
 }
 c.setLineDash(dashed?[7,6]:[]);c.lineWidth=dashed?4.4:5;c.lineCap="butt";c.lineJoin="round";c.strokeStyle="rgba(7,23,26,.82)";c.stroke();
 c.lineWidth=dashed?2.4:2.7;c.strokeStyle=color;c.stroke();c.restore();
 for(let j=0;j<n;j++){
  const i=row*n+j,a=arr[i];
  if(a&&(!j||!arr[i-1])&&(j===n-1||!arr[i+1]))dot(c,color,x(j),y(a[3]),2)
 }
}
function drawSection(){
 rasterRow();
 const {c,w,h}=prep(s);let lo=0,hi=0;
 for(const arr of [data.baseline,data.bounded])for(let j=0;j<n;j++){
  const a=arr[row*n+j];if(a){lo=Math.min(lo,a[3]);hi=Math.max(hi,a[3])}
 }
 const scale=Math.min(w/(2*n),h/(hi-lo+18)),left=(w-2*n*scale)/2;
 const x=j=>left+(2*j+1)*scale,center=(lo+hi)/2,y=z=>h/2+(z-center)*scale;
 view={left,width:n*2*scale,lo:center-h/(2*scale),hi:center+h/(2*scale)};
 c.fillStyle="#0b2629";c.fillRect(0,0,w,h);c.imageSmoothingEnabled=true;
 c.drawImage(raster,left,y(-128.5),2*n*scale,scale*257);
 if(!raw.checked){
  stroke(c,"rgba(255,255,255,.7)",1,x(col),0,x(col),h,[4,4]);
  trace(c,data.baseline,x,y,rgb.a,false);trace(c,data.bounded,x,y,rgb.b,true);
  const a=data.baseline[row*n+col],b=data.bounded[row*n+col];
  if(a){dot(c,"#12292e",x(col),y(a[3]),6);dot(c,rgb.a,x(col),y(a[3]),4)}
  if(b){const xx=x(col),yy=y(b[3]);c.fillStyle="#152329";c.fillRect(xx-4,yy-4,8,8);
    c.fillStyle=rgb.b;c.fillRect(xx-2.8,yy-2.8,5.6,5.6)}
 }
 const span=[50,20,10,5,2,1].find(u=>u*scale<w*.22)||1;
 const length=span*scale,x0=w-12-length,y0=h-13;
 c.fillStyle="rgba(7,24,25,.82)";c.fillRect(x0-66,h-30,length+78,30);
 c.font="12px system-ui";c.textAlign="right";c.textBaseline="middle";c.fillStyle="#f3f6ee";c.fillText(span+" vox",x0-7,y0);
 stroke(c,"#f3f6ee",2.3,x0,y0,w-12,y0);
 stroke(c,"#f3f6ee",1.7,x0,y0-4,x0,y0+4);stroke(c,"#f3f6ee",1.7,w-12,y0-4,w-12,y0+4);
 $("sectionLabel").textContent="Depth "+view.lo.toFixed(0)+" to "+view.hi.toFixed(0)+" vox ↓";
}
function render(){
 planned=false;
 if(m.clientWidth&&s.clientWidth){drawMap();drawSection()}
}
function redraw(){if(!planned){planned=true;requestAnimationFrame(render)}}
function number(x,j){
 const f=x.toFixed(j===3||Math.abs(x)<1000?2:1);
 return j===3&&x>0?"+"+f:f
}
function set(r,c){
 row=clamp(r,0,n-1);col=clamp(c,0,n-1);pos=row*n+col;
 $("row").value=row;$("col").value=col;
 $("rowOut").value=row+" / "+(n-1);$("colOut").value=col+" / "+(n-1);
 const a=data.baseline[pos],b=data.bounded[pos],marked=flagged.has(pos);
 const state=!a?(b?"Bounded only":"No trace"):!b?"Dropped":marked?"Shift ≥4 vox":"Unmarked";
 $("mapLabel").textContent="Row "+row+" · Col "+col;
 $("siteTitle").textContent="Row "+row+" · Column "+col;
 $("call").textContent=state;$("call").className="call"+(marked?(b?" warn":" drop"):"");
 for(let j=0;j<4;j++){
  $("a"+j).textContent=a?number(a[j],j):"—";
  $("b"+j).textContent=b?number(b[j],j):"—";
 }
 const delta=b&&a?b[3]-a[3]:0;
 let info=!a?"No ordinary vertex at this position.":!b?"The bounded chart has no vertex here. Review the ordinary position before dropping it.":
  "Depth change "+number(delta,3)+" vox"+(data.um?" ("+number(delta*data.um,3)+" µm)":"")+". "+(marked?"Inspect the contact before choosing a trace.":"Agreement alone cannot identify the sheet.");
 $("note").textContent=info;
 $("live").textContent=$("siteTitle").textContent+". "+state+". "+info+" Ordinary depth "+(a?a[3].toFixed(2):"absent")+". Bounded depth "+(b?b[3].toFixed(2):"absent")+".";
 redraw();
}
function advance(d){
 if(!marks.length)return;
 let a=d>0?marks.find(i=>i>pos):marks.slice().reverse().find(i=>i<pos);
 if(a===undefined)a=d>0?marks[0]:marks.at(-1);
 set(Math.floor(a/n),a%n)
}
$("previous").onclick=()=>advance(-1);$("next").onclick=()=>advance(1);$("center").onclick=()=>set(mid,mid);
$("row").oninput=e=>set(+e.target.value,col);$("col").oninput=e=>set(row,+e.target.value);
raw.onchange=redraw;
for(const canvas of [m,s]){
 canvas.addEventListener("click",e=>{
  const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
  if(canvas===m)set(Math.floor(y*n/r.height),Math.floor(x*n/r.width));
  else if(view&&x>=view.left&&x<=view.left+view.width)set(row,Math.floor((x-view.left)*n/view.width))
 });
 canvas.addEventListener("keydown",e=>{
  if(e.altKey||e.ctrlKey||e.metaKey)return;
  const delta={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]};
  if(delta[e.key]){e.preventDefault();set(row+delta[e.key][0],col+delta[e.key][1])}
 })
}
function exportView(){
 render();
 const save=document.createElement("canvas");save.width=1450;save.height=760;
 const c=save.getContext("2d");c.fillStyle="#f2f4ee";c.fillRect(0,0,1450,760);
 function text(t,x,y,size,color="#153d35",style="500"){
  c.fillStyle=color;c.font=style+" "+size+"px system-ui";c.fillText(t,x,y)
 }
 c.fillStyle="#0a2728";c.fillRect(0,0,1450,112);
 text("GROWPATCH   /   LAYER REVIEW   ·   "+(simulated?"SIMULATION":"PRIVATE LOCAL CT"),42,40,18,"#a2dbca","700");
 text($("siteTitle").textContent+"    /    "+$("call").textContent,42,86,32,"#fff","700");
 function panel(el,x,w){
  const factor=Math.min(w/el.width,424/el.height);
  const dw=el.width*factor,dh=el.height*factor;
  c.drawImage(el,x+(w-dw)/2,134+(424-dh)/2,dw,dh)
 }
 panel(m,42,424);panel(s,490,918);
 text("Gold moved   ·   Coral dropped",42,595,20);
 text(raw.checked?"Intensity only":"Cyan solid   Ordinary      /      Gold dashed   Bounded",490,595,20);
 text($("note").textContent,42,641,21,"#123d33","600");
 text($("pitch").textContent+"   ·   "+$("sectionLabel").textContent+"   ·   "+$("summary").textContent,42,681,18);
 text(simulated?"Synthetic cut, seed 144. No historical material.":"Comparison SHA-256   "+data.signature,42,721,17,"#46635e");
 save.toBlob(blob=>{
  if(!blob){$("exportState").textContent="Export failed";return}
  const a=document.createElement("a"),url=URL.createObjectURL(blob);
  a.href=url;a.download="growpatch-"+(simulated?"simulation":"local")+"-r"+row+"-c"+col+".png";a.click();
  setTimeout(()=>URL.revokeObjectURL(url),5000);$("exportState").textContent="PNG prepared"
 },"image/png")
}
$("save").onclick=exportView;
new ResizeObserver(redraw).observe(document.querySelector(".panels"));
window.addEventListener("resize",redraw);
set(row,col);
</script></body></html>
"""
