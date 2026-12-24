// Alle Modelle laufen hier, in einem Worker: die Oberflaeche friert nie ein. Beim Schliessen
// des Elternbereichs gibt terminate() den Speicher kompletto frei. Foto bleibt auf der Geraet.
// U2Net-p und MobileSAM (Apache 2.0), onnxruntime-web (MIT)
const hol=async u=>{const r=await fetch(u);if(!r.ok)throw new Error("Laden "+r.status);return r.arrayBuffer()};
const einmal=f=>{let p;return()=>p??=f().catch(e=>{p=null;throw e})}; //retry
const laufzeit=einmal(async()=>{const [ort,w]=await Promise.all([import("./ort.mjs"),hol("ort.wasm")]);ort.env.wasm.numThreads=1;ort.env.wasm.wasmBinary=w;return ort});
const modell=u=>einmal(async()=>{const [ort,b]=await Promise.all([laufzeit(),hol(u)]);return ort.InferenceSession.create(b,{executionProviders:["wasm"],enableCpuMemArena:false,enableMemPattern:false})});
const umriss=modell("modell.onnx"),lesen=modell("tipp-bild.onnx"),punkt=modell("tipp-punkt.onnx");
let foto=null;
const AUFGABEN={
 async laden(){await umriss()},
 async umriss({pixel}){ // 320x320 RGBA -> Maske 0..1
  const s=await umriss(),ort=await laufzeit(),n=102400,t=new Float32Array(3*n);let mx=1;for(let i=0;i<4*n;i++)if(i%4<3&&pixel[i]>mx)mx=pixel[i];
  for(let i=0;i<n;i++){t[i]=(pixel[4*i]/mx-.485)/.229;t[n+i]=(pixel[4*i+1]/mx-.456)/.224;t[2*n+i]=(pixel[4*i+2]/mx-.406)/.225}
  const o=s.outputNames[0],r=(await s.run({[s.inputNames[0]]:new ort.Tensor("float32",t,[1,3,320,320])},[o]))[o].data;
  let lo=1e9,hi=-1e9;for(const v of r){lo=Math.min(lo,v);hi=Math.max(hi,v)}return Float32Array.from(r,v=>(v-lo)/(hi-lo||1))},
 async lesen({pixel}){ // 768x768 RGBA, einmal pro Foto
  foto=null;const s=await lesen(),ort=await laufzeit(),n=589824,t=new Float32Array(3*n);for(let i=0;i<n;i++){t[i]=pixel[4*i];t[n+i]=pixel[4*i+1];t[2*n+i]=pixel[4*i+2]}
  foto=(await s.run({bild:new ort.Tensor("float32",t,[1,3,768,768])})).emb;await punkt()},
 async punkt({x,y}){const s=await punkt(),ort=await laufzeit();if(!foto)throw new Error("Foto fehlt");
  const r=await s.run({emb:foto,punkt:new ort.Tensor("float32",Float32Array.of(x,y),[1,2])});return{m:r.masken.data,q:r.iou.data}}
};
let reihe=Promise.resolve(); // non-concurrency
onmessage=({data:{id,typ,...d}})=>{reihe=reihe.then(async()=>{try{postMessage({id,wert:await AUFGABEN[typ](d)})}catch(e){postMessage({id,fehler:e?.message||"unbekannt"})}})};
