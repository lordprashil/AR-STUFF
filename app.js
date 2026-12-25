import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const video = document.querySelector("#camera");
const canvas = document.querySelector("#fx");
const ctx = canvas.getContext("2d");
const stage = document.querySelector("#stage");
const startBtn = document.querySelector("#startBtn");
const intro = document.querySelector("#intro");
const trackingStatus = document.querySelector("#trackingStatus");
const techniqueLabel = document.querySelector("#techniqueLabel");
const readout = document.querySelector("#readout");
const fpsLabel = document.querySelector("#fpsLabel");
const toast = document.querySelector("#toast");
const gojoGuide = document.querySelector("#gojoGuide");
const shurikenGuide = document.querySelector("#shurikenGuide");
const fullscreenBtn = document.querySelector("#fullscreenBtn");

let landmarker, stream, running = false, mode = "gojo", facing = "user";
let lastVideoTime = -1, lastFrame = performance.now(), fps = 0;
let particles = [], lastGesture = "none", toastTimer;
let fistSince = 0, ultimate = null, chargePoint = null;
let lastLandmarks = null;

const TAU = Math.PI * 2;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const lerp = (a, b, t) => a + (b - a) * t;

function notify(message) {
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 2500);
}

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(devicePixelRatio || 1, 2);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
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
      video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } }
    });
    video.srcObject = stream;
    await video.play();
    running = true;
    lastFrame = performance.now();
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
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  intro.classList.remove("hidden");
  trackingStatus.textContent = "CAMERA OFFLINE";
  fpsLabel.textContent = "HAND TRACKING: IDLE";
  startBtn.disabled = false;
  startBtn.innerHTML = 'ACTIVATE CAMERA <span>↗</span>';
  resetTechnique();
}

// Finger extension uses joint straightness and relative length, not screen-up direction.
// This works more reliably when the hand is tilted or the camera is mirrored.
function angleAt(a, b, c) {
  const ab = { x: a.x - b.x, y: a.y - b.y, z: (a.z || 0) - (b.z || 0) };
  const cb = { x: c.x - b.x, y: c.y - b.y, z: (c.z || 0) - (b.z || 0) };
  const dot = ab.x * cb.x + ab.y * cb.y + ab.z * cb.z;
  const mag = Math.hypot(ab.x, ab.y, ab.z) * Math.hypot(cb.x, cb.y, cb.z);
  return Math.acos(clamp(dot / Math.max(mag, 1e-6), -1, 1)) * 180 / Math.PI;
}

function isExtended(lm, mcp, pip, tip) {
  const straight = angleAt(lm[mcp], lm[pip], lm[tip]) > 150;
  const lengthened = dist(lm[tip], lm[0]) > dist(lm[pip], lm[0]) * 1.08;
  return straight && lengthened;
}

function classifyHand(lm) {
  const index = isExtended(lm, 5, 6, 8);
  const middle = isExtended(lm, 9, 10, 12);
  const ring = isExtended(lm, 13, 14, 16);
  const pinky = isExtended(lm, 17, 18, 20);
  const palmWidth = Math.max(dist(lm[5], lm[17]), 0.001);
  const joined = dist(lm[8], lm[12]) < palmWidth * 0.58;
  const openPalm = index && middle && ring && pinky;
  const fist = !index && !middle && !ring && !pinky;

  if (fist) return "fist";
  if (mode === "shuriken") return openPalm ? "shuriken" : "none";
  if (openPalm) return "openPalm";
  if (index && middle && joined && !ring && !pinky) return "purple";
  if (index && !middle && !ring && !pinky) return "blue";
  if (middle && !index && !ring && !pinky) return "red";
  return "none";
}

function point(lm, index) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  return { x: (1 - lm[index].x) * w, y: lm[index].y * h };
}

function palmCenter(lm) {
  const ids = [0, 5, 9, 13, 17];
  let x = 0, y = 0;
  ids.forEach(i => { const p = point(lm, i); x += p.x; y += p.y; });
  return { x: x / ids.length, y: y / ids.length };
}

function spawnParticles(x, y, color, count = 5, power = 1) {
  for (let i = 0; i < count; i++) {
    const a = Math.random() * TAU, speed = (0.5 + Math.random() * 2.5) * power;
    particles.push({ x, y, vx: Math.cos(a) * speed, vy: Math.sin(a) * speed, life: 0.5 + Math.random() * 0.65, max: 0.9, size: 1 + Math.random() * 3, color });
  }
  if (particles.length > 450) particles.splice(0, particles.length - 450);
}

function glowOrb(x, y, r, color, secondary, time, intensity = 1) {
  ctx.save(); ctx.globalCompositeOperation = "lighter";
  const pulse = 1 + Math.sin(time * 0.004) * 0.055;
  const grad = ctx.createRadialGradient(x, y, 0, x, y, r * 2.4 * pulse);
  grad.addColorStop(0, "rgba(255,255,255,.98)"); grad.addColorStop(0.12, color); grad.addColorStop(0.42, secondary); grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.globalAlpha = 0.95 * intensity; ctx.fillStyle = grad;
  ctx.beginPath(); ctx.arc(x, y, r * 2.4 * pulse, 0, TAU); ctx.fill();
  ctx.globalAlpha = 0.9 * intensity; ctx.strokeStyle = color; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(x, y, r * (1.05 + 0.04 * Math.sin(time * 0.006)), 0, TAU); ctx.stroke();
  for (let i = 0; i < 3; i++) {
    ctx.globalAlpha = 0.4 * intensity; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.ellipse(x, y, r * (1.35 + i * 0.22), r * (0.62 + i * 0.13), time * 0.0005 + i, 0, TAU); ctx.stroke();
  }
  ctx.restore();
}

function drawPurple(x, y, time, scale = 1) {
  ctx.save(); ctx.globalCompositeOperation = "lighter";
  const pulse = 1 + Math.sin(time * 0.006) * 0.07;
  const r = Math.min(canvas.clientWidth, canvas.clientHeight) * 0.105 * pulse * scale;
  const g = ctx.createRadialGradient(x - r * 0.15, y - r * 0.15, 1, x, y, r * 2.8);
  g.addColorStop(0, "#fff"); g.addColorStop(0.12, "#e6c9ff"); g.addColorStop(0.3, "#b14cff"); g.addColorStop(0.62, "#6320d9"); g.addColorStop(1, "rgba(80,0,180,0)");
  ctx.fillStyle = g; ctx.globalAlpha = 0.96; ctx.beginPath(); ctx.arc(x, y, r * 2.8, 0, TAU); ctx.fill();
  for (let i = 0; i < 5; i++) {
    ctx.save(); ctx.translate(x, y); ctx.rotate(time * 0.0006 * (i % 2 ? 1 : -1) + i);
    ctx.strokeStyle = i % 2 ? "#e6b5ff" : "#8c5cff"; ctx.lineWidth = 2 - i * 0.2; ctx.globalAlpha = 0.65;
    ctx.beginPath(); ctx.ellipse(0, 0, r * (1.1 + i * 0.2), r * (0.4 + i * 0.09), 0, 0, TAU); ctx.stroke(); ctx.restore();
  }
  ctx.restore();
  if (scale < 1.5) for (let i = 0; i < 4; i++) { const a = time * 0.001 + i * TAU / 4; spawnParticles(x + Math.cos(a) * r * 0.8, y + Math.sin(a) * r * 0.8, "#c88aff", 1, 1.1); }
}

function drawShuriken(x, y, time) {
  const size = Math.min(canvas.clientWidth, canvas.clientHeight) * 0.105;
  ctx.save(); ctx.translate(x, y); ctx.rotate(time * 0.0025); ctx.globalCompositeOperation = "lighter";
  const halo = ctx.createRadialGradient(0, 0, 2, 0, 0, size * 2.4);
  halo.addColorStop(0, "#fff"); halo.addColorStop(0.22, "#bda3ff"); halo.addColorStop(0.55, "#6536d9"); halo.addColorStop(1, "rgba(80,30,180,0)");
  ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(0, 0, size * 2.4, 0, TAU); ctx.fill();
  ctx.shadowColor = "#a77aff"; ctx.shadowBlur = 22; ctx.fillStyle = "#d9ceff"; ctx.strokeStyle = "#8e65ff"; ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < 8; i++) { const a = i * Math.PI / 4, r = i % 2 === 0 ? size : size * 0.28; const px = Math.cos(a) * r, py = Math.sin(a) * r; if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); }
  ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.fillStyle = "#5e38b5"; ctx.beginPath(); ctx.arc(0, 0, size * 0.18, 0, TAU); ctx.fill(); ctx.restore();
}

function drawParticles(dt) {
  ctx.save(); ctx.globalCompositeOperation = "lighter";
  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i]; p.life -= dt; p.x += p.vx * dt * 60; p.y += p.vy * dt * 60; p.vx *= 0.99; p.vy *= 0.99;
    if (p.life <= 0) { particles.splice(i, 1); continue; }
    ctx.globalAlpha = clamp(p.life / p.max, 0, 1); ctx.fillStyle = p.color; ctx.shadowColor = p.color; ctx.shadowBlur = 9;
    ctx.beginPath(); ctx.arc(p.x, p.y, p.size, 0, TAU); ctx.fill();
  }
  ctx.restore();
}

function drawHandSkeleton(lm) {
  for (const i of [4, 8, 12, 16, 20]) {
    const p = point(lm, i); ctx.save(); ctx.globalCompositeOperation = "lighter"; ctx.fillStyle = "#fff"; ctx.shadowColor = "#a98aff"; ctx.shadowBlur = 12; ctx.globalAlpha = 0.65;
    ctx.beginPath(); ctx.arc(p.x, p.y, 2.2, 0, TAU); ctx.fill(); ctx.restore();
  }
}

function updateReadout(gesture) {
  const labels = { blue: "LAPSE BLUE — ACTIVE", red: "REVERSAL RED — ACTIVE", purple: "HOLLOW PURPLE — ACTIVE", shuriken: "SHURIKEN — ACTIVE", fist: "CURSED ENERGY — CHARGING", openPalm: "PALM RELEASE — READY", none: "AWAITING TECHNIQUE" };
  const names = { blue: "BLUE", red: "RED", purple: "HOLLOW PURPLE", shuriken: "SHURIKEN", fist: "CHARGING", openPalm: "OPEN PALM", none: "INFINITY — STANDBY" };
  readout.textContent = labels[gesture] || labels.none;
  techniqueLabel.textContent = names[gesture] || names.none;
  if (gesture !== lastGesture && !["none", "fist", "openPalm"].includes(gesture)) notify(names[gesture] + " ACTIVATED");
  lastGesture = gesture;
}

function resetTechnique() {
  fistSince = 0; ultimate = null; chargePoint = null;
  stage.classList.remove("charging", "shake", "manga", "falling");
}

function startUltimate(from) {
  ultimate = { phase: "rise", started: performance.now(), x: from.x, y: from.y, targetX: from.x, targetY: canvas.clientHeight * 0.19 };
  stage.classList.remove("charging");
  stage.classList.add("shake");
  notify("HOLLOW PURPLE — RELEASE!");
}

function drawSpeedLines(cx, cy, alpha = 1) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.save(); ctx.globalAlpha = alpha; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
  for (let i = 0; i < 75; i++) {
    const a = i * TAU / 75 + 0.025;
    const inner = Math.min(w, h) * (0.13 + (i % 5) * 0.025);
    const outer = Math.max(w, h) * 0.8;
    ctx.beginPath(); ctx.moveTo(cx + Math.cos(a) * inner, cy + Math.sin(a) * inner);
    ctx.lineTo(cx + Math.cos(a) * outer, cy + Math.sin(a) * outer); ctx.stroke();
  }
  ctx.restore();
}

function drawUltimate(now) {
  if (!ultimate) return;
  const elapsed = now - ultimate.started;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (ultimate.phase === "rise") {
    const t = clamp(elapsed / 850, 0, 1);
    const eased = 1 - Math.pow(1 - t, 3);
    const x = lerp(ultimate.x, ultimate.targetX, eased);
    const y = lerp(ultimate.y, ultimate.targetY, eased);
    drawPurple(x, y, now, 1.05 + t * 0.55);
    spawnParticles(x, y, "#d8aaff", 2, 1.5);
    if (t >= 1) { ultimate.phase = "blast"; ultimate.started = now; stage.classList.add("manga", "shake"); }
  } else if (ultimate.phase === "blast") {
    const t = clamp(elapsed / 1050, 0, 1);
    const radius = Math.max(w, h) * (0.12 + t * 1.15);
    ctx.save(); ctx.globalCompositeOperation = "screen";
    const flash = ctx.createRadialGradient(ultimate.targetX, ultimate.targetY, 0, ultimate.targetX, ultimate.targetY, radius);
    flash.addColorStop(0, `rgba(255,255,255,${0.95 * (1 - t * 0.45)})`);
    flash.addColorStop(0.18, `rgba(205,125,255,${0.85 * (1 - t * 0.55)})`);
    flash.addColorStop(0.55, `rgba(93,25,180,${0.42 * (1 - t)})`);
    flash.addColorStop(1, "rgba(40,0,90,0)");
    ctx.fillStyle = flash; ctx.fillRect(0, 0, w, h); ctx.restore();
    drawSpeedLines(ultimate.targetX, ultimate.targetY, 0.75 * (1 - t * 0.35));
    if (Math.random() > 0.45) spawnParticles(ultimate.targetX, ultimate.targetY, "#e4baff", 7, 3.5);
    if (t > 0.82) stage.classList.add("falling");
    if (t >= 1) { ultimate.phase = "fall"; ultimate.started = now; }
  } else if (ultimate.phase === "fall") {
    const t = clamp(elapsed / 800, 0, 1);
    ctx.save(); ctx.fillStyle = `rgba(0,0,0,${0.58 * (1 - t)})`; ctx.fillRect(0, 0, w, h);
    drawSpeedLines(w / 2, h / 2, 0.22 * (1 - t)); ctx.restore();
    if (t >= 1) {
      ultimate = null;
      stage.classList.remove("shake", "manga", "falling", "charging");
      notify("TECHNIQUE COMPLETE");
    }
  }
}

function processGesture(lm, gesture, now) {
  const center = palmCenter(lm);
  if (mode === "gojo" && !ultimate) {
    if (gesture === "fist") {
      if (!fistSince) { fistSince = now; chargePoint = center; }
      chargePoint = { x: lerp(chargePoint.x, center.x, 0.28), y: lerp(chargePoint.y, center.y, 0.28) };
      stage.classList.add("charging", "shake");
      const held = now - fistSince;
      glowOrb(chargePoint.x, chargePoint.y, Math.min(canvas.clientWidth, canvas.clientHeight) * (0.035 + Math.min(held / 1800, 1) * 0.045), "#f0d9ff", "#7d24ff", now, 0.75);
      spawnParticles(chargePoint.x, chargePoint.y, "#b77aff", 2, 0.9);
      updateReadout("fist");
      return;
    }
    if (gesture === "openPalm" && fistSince) {
      const held = now - fistSince;
      stage.classList.remove("charging");
      if (held >= 300) startUltimate(chargePoint || center);
      fistSince = 0; chargePoint = null;
      updateReadout("openPalm");
      return;
    }
    if (fistSince && gesture !== "fist") {
      // A brief tracking wobble should not leave the screen shaking forever.
      if (now - fistSince > 2200) { fistSince = 0; chargePoint = null; stage.classList.remove("charging", "shake"); }
    }
  }

  if (ultimate) { updateReadout("purple"); return; }
  if (gesture === "blue") {
    const p = point(lm, 8); glowOrb(p.x, p.y, Math.min(canvas.clientWidth, canvas.clientHeight) * 0.055, "#d8f5ff", "#087dff", now);
    spawnParticles(p.x, p.y, "#70c5ff", 2, 0.7);
  } else if (gesture === "red") {
    const p = point(lm, 12); glowOrb(p.x, p.y, Math.min(canvas.clientWidth, canvas.clientHeight) * 0.055, "#fff0e8", "#ff263f", now);
    spawnParticles(p.x, p.y, "#ff5366", 2, 0.7);
  } else if (gesture === "purple") {
    const a = point(lm, 8), b = point(lm, 12); drawPurple((a.x + b.x) / 2, (a.y + b.y) / 2, now);
  } else if (gesture === "shuriken") {
    drawShuriken(center.x, center.y, now);
    spawnParticles(center.x, center.y, "#a88aff", 2, 0.6);
  }
  updateReadout(gesture);
}

function loop(now) {
  if (!running) return;
  requestAnimationFrame(loop);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);
  const dt = Math.min((now - lastFrame) / 1000, 0.05); lastFrame = now;
  fps = lerp(fps, 1 / Math.max(dt, 0.001), 0.08);
  if (video.currentTime !== lastVideoTime && video.readyState >= 2) {
    lastVideoTime = video.currentTime;
    const result = landmarker.detectForVideo(video, now);
    if (result.landmarks && result.landmarks.length) {
      const lm = result.landmarks[0]; lastLandmarks = lm;
      drawHandSkeleton(lm);
      processGesture(lm, classifyHand(lm), now);
      fpsLabel.textContent = `HAND TRACKING: LOCKED  •  ${Math.round(fps)} FPS`;
    } else {
      lastLandmarks = null;
      if (fistSince && now - fistSince > 2200) { fistSince = 0; stage.classList.remove("charging", "shake"); }
      if (!ultimate) updateReadout("none");
      fpsLabel.textContent = `HAND TRACKING: SEARCHING  •  ${Math.round(fps)} FPS`;
    }
  }
  if (ultimate) drawUltimate(now);
  drawParticles(dt);
}

startBtn.addEventListener("click", startCamera);
document.querySelectorAll(".mode-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    mode = btn.dataset.mode;
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.toggle("active", b === btn));
    gojoGuide.classList.toggle("hidden", mode !== "gojo");
    shurikenGuide.classList.toggle("hidden", mode !== "shuriken");
    resetTechnique(); lastGesture = "none"; updateReadout("none");
    notify(mode === "gojo" ? "Gojo technique selected." : "Shuriken requires an open palm.");
  });
});

document.querySelector("#flipBtn").addEventListener("click", async () => {
  if (!running) { notify("Activate the camera first."); return; }
  facing = facing === "user" ? "environment" : "user";
  stopCamera(); await startCamera();
});

async function toggleFullscreen() {
  try {
    if (!document.fullscreenElement) {
      await stage.requestFullscreen();
      fullscreenBtn.textContent = "⤢ EXIT FULLSCREEN";
    } else {
      await document.exitFullscreen();
    }
  } catch (err) { notify("Fullscreen is not available in this browser."); }
}
fullscreenBtn.addEventListener("click", toggleFullscreen);
document.addEventListener("fullscreenchange", () => {
  fullscreenBtn.textContent = document.fullscreenElement ? "⤢ EXIT FULLSCREEN" : "⛶ FULLSCREEN";
  setTimeout(resizeCanvas, 100);
});

window.addEventListener("beforeunload", () => {
  if (stream) stream.getTracks().forEach(t => t.stop());
});
