"use strict";
const by=id=>document.getElementById(id);
const show=(id,s)=>by(id).textContent=s;
const fmt=n=>n.toLocaleString("en-US");
const clamp=(x,m,M)=>Math.min(M,Math.max(m,x));
const data=JSON.parse(by("payload").textContent);
by("payload").textContent="";
let p, R, W, K, iw, ih, row, col, layer, slot, tau, current, before, original, changed, candidates;
const raw=document.createElement("canvas");
const ctx=(id)=>by(id).getContext("2d");
const aqua="#62f3e6",gold="#ffc368";
function setup(q){
  q.moves=[];q.saved=null;q.leftOff=0;
  q.forward=Array.from({length:q.components},()=>[]);
  q.back=Array.from({length:q.components},()=>[]);
  for(let i=0;i<q.src.length;i++){
    q.forward[q.src[i]].push(q.dst[i]);
    q.back[q.dst[i]].push(q.src[i]);
  }
  q.table=new Map();
  q.slot.forEach((s,i)=>q.table.set(s*q.d+q.threshold[i],q.group[i]));
}
function resolve(answers){
  const flags=new Int8Array(p.components);
  function assign(s,v,t){
    if((v>0&&t<p.low[s])||(v<0&&t>=p.high[s]))throw Error("Decision outside the feasible range");
    if(t<p.low[s]||t>=p.high[s])return;
    const j=p.table.get(s*p.d+t);
    if(j===undefined) throw Error("Missing depth event");
    const stack=[j],next=v>0?p.forward:p.back;
    while(stack.length){
      const i=stack.pop();
      if(flags[i]===v)continue;
      if(flags[i]===-v)throw Error("Conflicting decisions");
      flags[i]=v;
      for(const k of next[i])stack.push(k);
    }
  }
  answers.forEach(([r,k,a,b])=>{const s=r*K+k;assign(s,-1,a-1);assign(s,1,b);});
  const low=Int32Array.from(p.low),high=Int32Array.from(p.high);
  for(let j=0;j<p.slot.length;j++){
    const flag=flags[p.group[j]],s=p.slot[j];
    if(flag<0)low[s]++;else if(flag>0)high[s]--;
  }
  let open=0,span=0;
  for(let i=0;i<low.length;i++){
    if(high[i]<low[i])throw Error("No feasible surface");
    if(high[i]>low[i])open++;
    span+=high[i]-low[i];
  }
  return {low,high,flags,open,span,...exported(low,high)};
}
function exported(low,high){
  // Recompute the same support gate as the mesh exporter at the shallow optimum.
  const raw=Uint8Array.from(p.initial);
  for(let i=0;i<p.slot.length;i++){
    const s=p.slot[i];
    if(low[s]===p.threshold[i]+1)raw[s]=p.deeper[i];
  }
  const valid=new Uint8Array(raw.length),reason=new Uint8Array(raw.length);
  let retained=0;
  for(let i=0;i<raw.length;i++){
    const c=Math.floor(i/K)%W,r=Math.floor(i/(W*K)),s=W*K;
    let note=(raw[i]<p.minimum?1:0)|(high[i]-low[i]>p.spread?2:0);
    if(p.jump!==null&&((c>0&&Math.abs(low[i]-low[i-K])>p.jump)||
      (c+1<W&&Math.abs(low[i]-low[i+K])>p.jump)||
      (r>0&&Math.abs(low[i]-low[i-s])>p.jump)||
      (r+1<R&&Math.abs(low[i]-low[i+s])>p.jump)))note|=4;
    reason[i]=note;
    if(!note){valid[i]=1;retained++;}
  }
  return {valid,raw,reason,retained};
}
function change(old,a){
  let fixed=0,n=0;
  const touched=new Set(),sheets=new Set();
  for(let i=0;i<old.low.length;i++)if(old.low[i]!==a.low[i]||old.high[i]!==a.high[i]){
    n++;touched.add(i);sheets.add(i%K);
    if(a.low[i]===a.high[i])fixed++;
  }
  return {n,fixed,touched,sheets};
}
function allMoves(){return p.answers.concat(p.moves.map(t=>t.pin));}
function measure(){
  const m=allMoves();
  original=resolve(p.answers);current=resolve(m);
  if(original.retained!==p.retained)throw Error("The export mask differs from the verified mesh");
  before=p.moves.length?resolve(m.slice(0,-1)):current;
  changed=change(before,current);
}
function locate(s,t){
  row=Math.floor(s/(W*K));col=Math.floor(s/K)%W;layer=s%K;slot=s;
  const l=current.low[s],h=current.high[s];
  tau=t!==undefined&&l<=t&&t<h?t:Math.floor((l+h)/2);
  p.saved=[s,tau];draw();
}
function next(){
  const m=p.shortlist.length;
  for(let z=0;z<m;z++){
    const j=p.shortlist[(p.leftOff+z)%m];
    if(!current.flags[p.group[j]]){
      p.leftOff=(p.leftOff+z+1)%m;
      locate(p.slot[j],p.threshold[j]);return;
    }
  }
  locate(p.saved?p.saved[0]:Math.floor(R/2)*W*K+Math.floor(W/2)*K);
}
function pick(choice){
  if(!candidates||!candidates[choice])return;
  p.moves.push({pin:candidates[choice].pin,here:[slot,tau]});
  measure();locate(slot);
}
function undo(){
  const prev=p.moves.pop();
  if(prev){measure();locate(...prev.here);}
}
function fresh(){
  p.moves=[];p.leftOff=0;p.saved=null;measure();next();
}
function frame(){
  if(raw.width!==iw||raw.height!==ih){raw.width=iw;raw.height=ih;}
  const c=raw.getContext("2d"),rgba=c.createImageData(iw,ih);
  const a=rgba.data,off=row*iw*ih;
  for(let i=0;i<iw*ih;i++){
    a[4*i]=a[4*i+1]=a[4*i+2]=p.pixels[off+i];a[4*i+3]=255;
  }
  c.putImageData(rgba,0,0);
}
function path(c,k,bounds,stroke,width,edge){
  c.strokeStyle=stroke;c.lineWidth=width;c.beginPath();
  for(let x=0;x<W;x++){
    const y=bounds[(row*W+x)*K+k]+p.above+.5,xx=p.left+x*p.pitch+.5;
    if(!x)c.moveTo(xx,y+edge);else c.lineTo(xx,y+edge);
  }
  c.stroke();
}
function plot(id,crop){
  const view=by(id),c=ctx(id),focus=p.left+col*p.pitch+.5;
  const centre=p.above+.5+(current.low[slot]+current.high[slot])/2;
  const w=crop?Math.min(iw,111):iw,h=crop?Math.min(ih,48):ih;
  const x=crop?clamp(Math.floor(focus-w/2),0,iw-w):0;
  const y=crop?clamp(Math.floor(centre-h/2),0,ih-h):0;
  const scale=crop?6:Math.max(1,Math.min(3,Math.ceil(1560/iw)));
  view.width=w*scale;view.height=h*scale;
  c.scale(scale,scale);c.imageSmoothingEnabled=false;c.drawImage(raw,x,y,w,h,0,0,w,h);
  if(!by("overlay").checked)return;
  c.translate(-x,-y);c.lineCap="round";c.lineJoin="round";
  if(by("all").checked&&!crop){
    for(let j=0;j<K;j++)if(j!==layer){
      path(c,j,current.low,"rgba(14,35,38,.58)",1.65,0);
      path(c,j,current.low,"rgba(218,246,242,.76)",.68,0);
    }
  }
  const width=crop?.55:1.18;
  const low=current.low[slot],high=current.high[slot];
  for(const bounds of [current.low,current.high])path(c,layer,bounds,"#071b20ce",width*2.6,0);
  path(c,layer,current.high,gold,width*1.10,0);
  path(c,layer,current.low,aqua,width,0);
  c.beginPath();c.setLineDash(crop?[1.2,.8]:[4,3]);c.moveTo(focus,y);c.lineTo(focus,y+h);
  c.strokeStyle="#000c";c.lineWidth=crop?.85:1.6;c.stroke();c.strokeStyle="#ffffff";c.lineWidth=crop?.36:.84;c.stroke();c.setLineDash([]);
  // White dots show vertices that survive all export gates.
  if(!crop)for(let x=0;x<W;x++){
    const i=(row*W+x)*K+layer;
    if(!current.valid[i])continue;
    c.beginPath();c.arc(p.left+x*p.pitch+.5,current.low[i]+p.above+.5,1.18,0,Math.PI*2);
    c.fillStyle="#fff";c.fill();c.strokeStyle="#0b5854";c.lineWidth=.45;c.stroke();
  }
  const rad=crop?1.85:4.5;
  c.beginPath();c.arc(focus,centre,rad,0,Math.PI*2);
  c.lineWidth=crop?.95:2.8;c.strokeStyle="#092021";c.stroke();
  c.lineWidth=crop?.44:1.42;c.strokeStyle="#fff";c.stroke();
  if(crop&&low<high){
    const mid=p.above+tau+1;
    c.beginPath();c.moveTo(focus-8,mid);c.lineTo(focus-2.3,mid);c.moveTo(focus+2.3,mid);c.lineTo(focus+8,mid);
    c.strokeStyle="#041617";c.lineWidth=.95;c.stroke();c.strokeStyle="#fff";c.lineWidth=.35;c.stroke();
  }
}
function map(){
  const ca=by("map"),c=ctx("map"),cell=Math.max(1,Math.min(15,Math.ceil(635/W)));
  ca.width=W*cell;ca.height=R*cell;
  for(let r=0;r<R;r++)for(let x=0;x<W;x++){
    const i=(r*W+x)*K+layer;
    const width=current.high[i]-current.low[i];
    c.fillStyle=changed.touched.has(i)?"#e88e30":width===0?"#e1e9e5":width===1?"#99c7c0":width<=3?"#419c93":"#07524c";
    c.fillRect(x*cell,r*cell,cell,cell);
  }
  const X=(col+.5)*cell,Y=(row+.5)*cell;
  c.strokeStyle="#002628";c.lineWidth=3;c.beginPath();c.moveTo(0,Y);c.lineTo(ca.width,Y);c.stroke();
  c.beginPath();c.arc(X,Y,Math.max(6,cell*1.15),0,Math.PI*2);
  c.lineWidth=7;c.strokeStyle="#fff";c.stroke();c.lineWidth=4;c.strokeStyle="#162e30";c.stroke();
}
function draw(){
  const [x,y,z]=p.axes,l=current.low[slot],h=current.high[slot];
  show("volume",p.volume+"  ·  "+fmt(p.voxel_um)+" µm per voxel");
  show("edits",fmt(p.moves.length)+" new decisions  /  "+fmt(p.answers.length)+" inherited");
  show("frame",x+y+" section  ·  "+z+" "+p.rows[row]);
  show("rowLabel",z+" slice");show("colLabel",x+" ray");
  show("rowValue",p.rows[row]);show("colValue",p.x0+col*p.pitch);
  by("row").value=row;by("col").value=col;
  show("mapname","Depth range · sheet "+layer);
  show("mapcoords",R+" × "+W);
  show("sheettitle","Sheet "+layer+" · "+x+" "+(p.x0+col*p.pitch)+" · "+z+" "+p.rows[row]);
  show("interval",y+" "+(p.y0+l)+(l===h?"":" – "+(p.y0+h)));
  show("spanText",l===h?"One optimal depth":fmt((h-l)*p.voxel_um)+" µm span");
  show("zoomlabel",by("overlay").checked?(l===h?"This ray has a single optimal depth.":"The white tick marks the choice boundary."):"Traces hidden. This is a raw CT crop.");
  show("resolution","Grid pitch "+p.pitch+" voxels · minimum gap "+p.gap);
  const reasons=["low evidence","wide range","large jump"].filter((_,i)=>current.reason[slot]&(1<<i));
  show("message",reasons.length?"Current mesh omits this vertex due to "+reasons.join(" and ")+".":"Current mesh retains this vertex.");
  show("retained",fmt(current.retained)+" of "+fmt(p.low.length)+" vertices pass the export checks.");
  show("pinned",fmt(p.low.length-current.open));show("open",fmt(current.open));
  show("impact",fmt(original.open-current.open)+" additional fixed positions across "+K+" sheets.");
  show("cost",fmt(p.value)+"  ·  unchanged");
  show("sourceInfo","CT checksum (SHA-256) "+p.ct_hash+" · Fit "+p.graph_id);
  by("sourceInfo").style.overflowWrap="anywhere";
  by("undo").disabled=by("reset").disabled=!p.moves.length;
  by("pick").disabled=!current.open;
  by("choice").hidden=l===h;
  candidates=[];
  if(l<h){
    for(const [n,key] of ["one","two"].entries()){
      const pin=[row*W+col,layer,n?tau+1:0,n?p.d-1:tau];
      const pred=resolve([...allMoves(),pin]);
      const q=change(current,pred);
      candidates.push({pin});
      show(key+"Name",y+(n?" ≥ ":" ≤ ")+(p.y0+tau+n));
      const diff=pred.retained-current.retained;
      show(key+"Meta",fmt(q.n)+" narrowed · "+fmt(q.fixed)+" fixed · "+(diff>0?"+":"")+fmt(diff)+" retained");
    }
  }
  show("feedback",!p.moves.length?"":("Last choice narrowed "+fmt(changed.n)+" positions across "+changed.sheets.size+(changed.sheets.size===1?" sheet. ":" sheets. ")+fmt(changed.fixed)+" now have one depth."));
  Array.from(by("layers").children).forEach((b,i)=>{
    b.classList.toggle("selected",i===layer);b.classList.toggle("affected",changed.sheets.has(i));b.setAttribute("aria-pressed",String(i===layer));
  });
  frame();plot("scan",false);plot("zoom",true);map();
}
function openPanel(ix){
  p=data[ix];[R,W,K]=p.shape;[ih,iw]=p.image;
  if(!p.forward)setup(p);
  if(!p.pixels){
    p.pixels=Uint8Array.from(atob(p.ct),v=>v.charCodeAt(0));
    if(p.pixels.length!==R*iw*ih)throw Error("Truncated CT sections");
    delete p.ct;
  }
  by("row").max=R-1;by("col").max=W-1;
  const buttons=by("layers");
  buttons.replaceChildren();
  for(let k=0;k<K;k++){
    const b=document.createElement("button");
    b.textContent=String(k).padStart(2,"0");
    b.setAttribute("aria-label","Sheet "+k);
    b.onclick=()=>locate((row*W+col)*K+k);buttons.append(b);
  }
  measure();if(p.saved)locate(...p.saved);else next();
}
function save(){
  const m={format:"scrollphase-decisions-v1",graph_id:p.graph_id,answers:allMoves()};
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(m,null,2)],{type:"application/json"}));
  a.download="decisions-"+p.graph_id.slice(0,10)+".json";
  document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
function pointer(id,ev){
  const r=by(id).getBoundingClientRect();
  return [(ev.clientX-r.left)/r.width,(ev.clientY-r.top)/r.height];
}
by("map").onclick=ev=>{
  const [x,y]=pointer("map",ev);
  const r=clamp(Math.floor(y*R),0,R-1),c=clamp(Math.floor(x*W),0,W-1);
  locate((r*W+c)*K+layer);
};
by("scan").onclick=ev=>{
  const [x,y]=pointer("scan",ev),c=clamp(Math.round((x*iw-.5-p.left)/p.pitch),0,W-1);
  const b=(row*W+c)*K,at=y*ih-p.above-.5;
  let selected=layer,dist=Infinity;
  for(let k=0;k<K;k++){
    const i=b+k,score=Math.max(0,at-current.high[i],current.low[i]-at);
    if(score<dist){selected=k;dist=score;}
  }
  locate(b+selected);
};
by("scan").onkeydown=e=>{
  let r=row,c=col;
  switch(e.key){
    case "ArrowLeft":c--;break;
    case "ArrowRight":c++;break;
    case "ArrowUp":r--;break;
    case "ArrowDown":r++;break;
    default:return;
  }
  e.preventDefault();locate((clamp(r,0,R-1)*W+clamp(c,0,W-1))*K+layer);
};
by("row").oninput=()=>locate((+by("row").value*W+col)*K+layer);
by("col").oninput=()=>locate((row*W+(+by("col").value))*K+layer);
by("overlay").onchange=by("all").onchange=()=>draw();
by("one").onclick=()=>pick(0);by("two").onclick=()=>pick(1);
by("undo").onclick=undo;by("reset").onclick=fresh;by("pick").onclick=next;
by("export").onclick=save;
by("panel").onchange=()=>openPanel(+by("panel").value);
try{
  data.forEach((q,i)=>by("panel").add(new Option(q.title,String(i))));
  openPanel(0);
  by("loader").hidden=true;by("app").hidden=false;
  document.body.dataset.ready="1";
}catch(error){show("loader","The local data did not load. "+error.message);throw error;}

