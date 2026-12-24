import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const video = document.querySelector("#camera");
const canvas = document.querySelector("#fx");
const ctx = canvas.getContext("2d");
const startBtn = document.querySelector("#startBtn");
const intro = document.querySelector("#intro");
const trackingStatus = document.querySelector("#trackingStatus");
const techniqueLabel = document.querySelector("#techniqueLabel");
const readout = document.querySelector("#readout");
const fpsLabel = document.querySelector("#fpsLabel");
const toast = document.querySelector("#toast");
const gojoGuide = document.querySelector("#gojoGuide");
const shurikenGuide = document.querySelector("#shurikenGuide");

let landmarker, stream, running = false, mode = "gojo", facing = "user";
let lastVideoTime = -1, lastFrame = performance.now(), fps = 0;
let particles = [];
let lastGesture = "none";
let toastTimer;

const TAU = Math.PI * 2;
const clamp = (v,a,b) => Math.max(a,Math.min(b,v));
const dist = (a,b) => Math.hypot(a.x-b.x,a.y-b.y);
const lerp = (a,b,t) => a+(b-a)*t;

function notify(message) {
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 2800);
}

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(devicePixelRatio || 1, 2);
  canvas.width = Math.round(rect.width*dpr);
  canvas.height = Math.round(rect.height*dpr);
  ctx.setTransform(dpr,0,0,dpr,0,0);
}
new ResizeObserver(resizeCanvas).observe(canvas);
resizeCanvas();

async function initTracker() {
  trackingStatus.textContent = "LOADING TRACKER...";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numHands: 1
  });
}

async function startCamera() {
  try {
    startBtn.disabled = true;
    startBtn.textContent = "INITIALIZING...";
    if (!landmarker) await initTracker();
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: facing, width: {ideal: 1280}, height: {ideal: 720} }
    });
    video.srcObject = stream;
    await video.play();
    running = true;
    intro.classList.add("hidden");
    trackingStatus.textContent = "TRACKING ACTIVE";
    fpsLabel.textContent = "HAND TRACKING: SEARCHING";
    notify("Camera activated. Show one hand to begin.");
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    let message = "Could not start camera.";
    if (err.name === "NotAllowedError") message = "Camera permission was blocked. Allow camera access in your browser settings.";
    else if (err.name === "NotFoundError") message = "No camera was found on this device.";
    else if (!window.isSecureContext) message = "Camera access requires HTTPS or localhost.";
    notify(message);
    trackingStatus.textContent = "CAMERA ERROR";
    startBtn.disabled = false;
    startBtn.innerHTML = 'TRY AGAIN <span>↗</span>';
  }
}

function stopCamera() {
  running = false;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  ctx.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);
  intro.classList.remove("hidden");
  trackingStatus.textContent = "CAMERA OFFLINE";
  fpsLabel.textContent = "HAND TRACKING: IDLE";
  startBtn.disabled = false;
  startBtn.innerHTML = 'ACTIVATE CAMERA <span>↗</span>';
}

function fingerExtended(lm, tip, pip) {
  // In the camera's normalized image, a raised fingertip is above its PIP joint.
  return lm[tip].y < lm[pip].y - 0.025;
}

function classifyHand(lm) {
  const index = fingerExtended(lm,8,6);
  const middle = fingerExtended(lm,12,10);
  const ring = fingerExtended(lm,16,14);
  const pinky = fingerExtended(lm,20,18);
  const joined = dist(lm[8],lm[12]) < 0.105;

  if (mode === "shuriken") return "shuriken";
  if (index && middle && joined) return "purple";
  if (index && !middle && !ring && !pinky) return "blue";
  if (middle && !index && !ring && !pinky) return "red";
  return "none";
}

function point(lm, index) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  return {x:(1-lm[index].x)*w, y:lm[index].y*h};
}

function spawnParticles(x,y,color,count=5,power=1) {
  for(let i=0;i<count;i++){
    const a=Math.random()*TAU, speed=(.5+Math.random()*2.5)*power;
    particles.push({x,y,vx:Math.cos(a)*speed,vy:Math.sin(a)*speed,life:.5+Math.random()*.65,max:.9,size:1+Math.random()*3,color});
  }
  if(particles.length>450) particles.splice(0,particles.length-450);
}

function glowOrb(x,y,r,color,secondary, time, intensity=1) {
  ctx.save();
  ctx.globalCompositeOperation="lighter";
  const pulse=1+Math.sin(time*.004)*.055;
  const grad=ctx.createRadialGradient(x,y,0,x,y,r*2.4*pulse);
  grad.addColorStop(0,"rgba(255,255,255,.98)");
  grad.addColorStop(.12,color);
  grad.addColorStop(.42,secondary);
  grad.addColorStop(1,"rgba(0,0,0,0)");
  ctx.globalAlpha=.95*intensity;
  ctx.fillStyle=grad;
  ctx.beginPath();ctx.arc(x,y,r*2.4*pulse,0,TAU);ctx.fill();
  ctx.globalAlpha=.9*intensity;
  ctx.strokeStyle=color;ctx.lineWidth=1.5;
  ctx.beginPath();ctx.arc(x,y,r*(1.05+.04*Math.sin(time*.006)),0,TAU);ctx.stroke();
  for(let i=0;i<3;i++){
    ctx.globalAlpha=.4*intensity;
    ctx.lineWidth=1;
    ctx.beginPath();ctx.ellipse(x,y,r*(1.35+i*.22),r*(.62+i*.13),time*.0005+i,0,TAU);ctx.stroke();
  }
  ctx.restore();
}

function drawPurple(x,y,time) {
  ctx.save();ctx.globalCompositeOperation="lighter";
  const pulse=1+Math.sin(time*.006)*.07;
  const r=Math.min(canvas.clientWidth,canvas.clientHeight)*.105*pulse;
  const g=ctx.createRadialGradient(x-r*.15,y-r*.15,1,x,y,r*2.8);
  g.addColorStop(0,"#ffffff");g.addColorStop(.12,"#e6c9ff");g.addColorStop(.3,"#b14cff");g.addColorStop(.62,"#6320d9");g.addColorStop(1,"rgba(80,0,180,0)");
  ctx.fillStyle=g;ctx.globalAlpha=.96;ctx.beginPath();ctx.arc(x,y,r*2.8,0,TAU);ctx.fill();
  for(let i=0;i<5;i++){
    ctx.save();ctx.translate(x,y);ctx.rotate(time*.0006*(i%2?1:-1)+i);
    ctx.strokeStyle=i%2?"#e6b5ff":"#8c5cff";ctx.lineWidth=2-i*.2;ctx.globalAlpha=.65;
    ctx.beginPath();ctx.ellipse(0,0,r*(1.1+i*.2),r*(.4+i*.09),0,0,TAU);ctx.stroke();ctx.restore();
  }
  ctx.restore();
  for(let i=0;i<9;i++){const a=time*.001+i*TAU/9;spawnParticles(x+Math.cos(a)*r*.8,y+Math.sin(a)*r*.8,"#c88aff",1,1.1);}
}

function drawShuriken(x,y,time) {
  const size=Math.min(canvas.clientWidth,canvas.clientHeight)*.105;
  ctx.save();ctx.translate(x,y);ctx.rotate(time*.0025);
  ctx.globalCompositeOperation="lighter";
  const halo=ctx.createRadialGradient(0,0,2,0,0,size*2.4);
  halo.addColorStop(0,"#ffffff");halo.addColorStop(.22,"#bda3ff");halo.addColorStop(.55,"#6536d9");halo.addColorStop(1,"rgba(80,30,180,0)");
  ctx.fillStyle=halo;ctx.beginPath();ctx.arc(0,0,size*2.4,0,TAU);ctx.fill();
  ctx.shadowColor="#a77aff";ctx.shadowBlur=22;ctx.fillStyle="#d9ceff";ctx.strokeStyle="#8e65ff";ctx.lineWidth=2;
  ctx.beginPath();
  for(let i=0;i<8;i++){
    const a=i*Math.PI/4, r=i%2===0?size:size*.28;
    const px=Math.cos(a)*r,py=Math.sin(a)*r;
    if(i===0)ctx.moveTo(px,py);else ctx.lineTo(px,py);
  }
  ctx.closePath();ctx.fill();ctx.stroke();
  ctx.fillStyle="#5e38b5";ctx.beginPath();ctx.arc(0,0,size*.18,0,TAU);ctx.fill();
  ctx.restore();
}

function drawParticles(dt) {
  ctx.save();ctx.globalCompositeOperation="lighter";
  for(let i=particles.length-1;i>=0;i--){
    const p=particles[i];p.life-=dt;p.x+=p.vx*dt*60;p.y+=p.vy*dt*60;p.vx*=.99;p.vy*=.99;
    if(p.life<=0){particles.splice(i,1);continue;}
    ctx.globalAlpha=clamp(p.life/p.max,0,1);ctx.fillStyle=p.color;ctx.shadowColor=p.color;ctx.shadowBlur=9;
    ctx.beginPath();ctx.arc(p.x,p.y,p.size,0,TAU);ctx.fill();
  }
  ctx.restore();
}

function drawHandSkeleton(lm) {
  // Subtle landmark sparks make the tracking feel responsive without drawing a distracting skeleton.
  const tips=[4,8,12,16,20];
  for(const i of tips){const p=point(lm,i);ctx.save();ctx.globalCompositeOperation="lighter";ctx.fillStyle="#ffffff";ctx.shadowColor="#a98aff";ctx.shadowBlur=12;ctx.globalAlpha=.65;ctx.beginPath();ctx.arc(p.x,p.y,2.2,0,TAU);ctx.fill();ctx.restore();}
}

function updateReadout(gesture) {
  const labels={blue:"LAPSE BLUE — ACTIVE",red:"REVERSAL RED — ACTIVE",purple:"HOLLOW PURPLE — ACTIVE",shuriken:"SHURIKEN — ACTIVE",none:"AWAITING TECHNIQUE"};
  const names={blue:"BLUE",red:"RED",purple:"HOLLOW PURPLE",shuriken:"SHURIKEN",none:"INFINITY — STANDBY"};
  readout.textContent=labels[gesture]||labels.none;
  techniqueLabel.textContent=names[gesture]||names.none;
  if(gesture!==lastGesture && gesture!=="none") {
    const colors={blue:"#5cb8ff",red:"#ff6675",purple:"#c28aff",shuriken:"#b69aff"};
    notify(names[gesture]+" ACTIVATED");
  }
  lastGesture=gesture;
}

function loop(now) {
  if(!running)return;
  requestAnimationFrame(loop);
  const w=canvas.clientWidth,h=canvas.clientHeight;
  ctx.clearRect(0,0,w,h);
  const dt=Math.min((now-lastFrame)/1000,.05);lastFrame=now;
  fps=lerp(fps,1/Math.max(dt,.001),.08);
  if(video.currentTime!==lastVideoTime && video.readyState>=2){
    lastVideoTime=video.currentTime;
    const result=landmarker.detectForVideo(video,now);
    if(result.landmarks && result.landmarks.length){
      const lm=result.landmarks[0], gesture=classifyHand(lm);
      drawHandSkeleton(lm);
      if(gesture==="blue"){
        const p=point(lm,8);glowOrb(p.x,p.y,Math.min(w,h)*.055,"#d8f5ff","#087dff",now);
        spawnParticles(p.x,p.y,"#70c5ff",2,.7);
      } else if(gesture==="red"){
        const p=point(lm,12);glowOrb(p.x,p.y,Math.min(w,h)*.055,"#fff0e8","#ff263f",now);
        spawnParticles(p.x,p.y,"#ff5366",2,.7);
      } else if(gesture==="purple"){
        const a=point(lm,8),b=point(lm,12);drawPurple((a.x+b.x)/2,(a.y+b.y)/2,now);
      } else if(gesture==="shuriken"){
        // Palm center: average of wrist and the four finger bases.
        const ids=[0,5,9,13,17];let x=0,y=0;
        ids.forEach(i=>{const p=point(lm,i);x+=p.x;y+=p.y;});
        drawShuriken(x/ids.length,y/ids.length,now);
        spawnParticles(x/ids.length,y/ids.length,"#a88aff",2,.6);
      }
      updateReadout(gesture);
      fpsLabel.textContent=`HAND TRACKING: LOCKED  •  ${Math.round(fps)} FPS`;
    } else {
      updateReadout("none");
      fpsLabel.textContent=`HAND TRACKING: SEARCHING  •  ${Math.round(fps)} FPS`;
    }
  }
  drawParticles(dt);
}

startBtn.addEventListener("click",startCamera);
document.querySelectorAll(".mode-btn").forEach(btn=>{
  btn.addEventListener("click",()=>{
    mode=btn.dataset.mode;
    document.querySelectorAll(".mode-btn").forEach(b=>b.classList.toggle("active",b===btn));
    gojoGuide.classList.toggle("hidden",mode!=="gojo");
    shurikenGuide.classList.toggle("hidden",mode!=="shuriken");
    lastGesture="none";
    updateReadout("none");
    notify(mode==="gojo"?"Gojo technique selected.":"Shuriken mode selected.");
  });
});
document.querySelector("#flipBtn").addEventListener("click",async()=>{
  if(!running){notify("Activate the camera first.");return;}
  facing=facing==="user"?"environment":"user";
  stopCamera();
  await startCamera();
});

window.addEventListener("beforeunload",()=>{
  if(stream)stream.getTracks().forEach(t=>t.stop());
});
