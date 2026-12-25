import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

/* =====================================================================
   LORD CURSED ENERGY V3 — app.js (rev 2: tracker architecture)

   Structure:
   1. PURE GESTURE ENGINE  — no DOM. Landmark features, pose classifier,
      temporal stabilizer. Covered by node tests in test/engine.test.mjs.
   2. Browser runtime       — tracker, camera, canvas mapping, state wiring.
   3. Effects               — anime VFX (unchanged visual language).
   ===================================================================== */

// ==== BEGIN PURE ENGINE (no DOM access; extracted and unit-tested) ====

const CONFIG = Object.freeze({
  // MediaPipe model and runtime
  wasmPath: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm",
  modelPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
  detectionConfidence: 0.6,   // palm detection threshold (MediaPipe)
  presenceConfidence: 0.5,    // hand presence threshold (MediaPipe)
  trackingConfidence: 0.5,    // landmark tracking threshold (MediaPipe)
  minHandPx: 12,              // reject landmark sets smaller than this (video pixels)

  // Finger extension (per finger, 0..1 score -> extended / flexed / ambiguous)
  extendedOn: 0.62,
  extendedOff: 0.38,
  reachFlexed: 1.15,          // tip-to-wrist / mcp-to-wrist at or below = curled
  reachExtended: 1.5,         // at or above = reaching
  straightFlexed: 120,        // PIP interior angle (deg) at or below = bent
  straightExtended: 165,      // at or above = straight
  thumbExtendedOn: 0.6,

  // Palm geometry
  joinedMaxGap: 0.26,         // index-tip to middle-tip, in hand-size units
  palmFacingMin: 0.3,         // |palm normal z| / |normal| below this = edge-on
  palmSpreadMin: 0.18,        // 2D palm-width sine below this = edge-on
  minDecisiveness: 0.22,      // per-finger certainty required before a pose counts

  // Temporal stabilizer
  historySize: 8,
  enterCount: 5,              // window activation: frames of a challenger out of 8
  releaseCount: 3,            // hysteresis: active pose holds while >= this many frames
  fastStreak: 3,              // consecutive frames for a strong pose to activate early
  fastConf: 0.45,

  // Tracking loss handling (app runtime)
  holdMs: 350,                // brief drop: keep visuals and gesture state
  lostResetMs: 900,           // longer absence: reset gesture state entirely
  chargeArmMs: 550,
  fistToPalmMaxGapMs: 1100,
  ultimateCooldownMs: 3500,
  toastCooldownMs: 1400,
  debugDefault: false
});

// Gesture identifiers
const G = Object.freeze({ NONE: 0, BLUE: 1, RED: 2, PURPLE: 3, FIST: 4, OPEN: 5, SHURIKEN: 6 });
const GNAME = ["none", "blue", "red", "purple", "fist", "openPalm", "shuriken"];

// MediaPipe landmark indices
const LM_WRIST = 0;
const LM_THUMB_MCP = 2, LM_THUMB_IP = 3, LM_THUMB_TIP = 4;
const LM_INDEX_MCP = 5, LM_INDEX_TIP = 8;
const LM_MIDDLE_MCP = 9, LM_MIDDLE_TIP = 12;
const LM_PINKY_MCP = 17;
// Fingers as [mcp, pip, dip, tip]: index, middle, ring, pinky
const FINGERS = [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];

function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

/*
   Landmark buffer. Layout: P[3i], P[3i+1], P[3i+2] = x, y, z in video pixels.
   MediaPipe z uses the same scale as x, so z is multiplied by the video width.
   Reused every frame; no allocation.
*/
function createPixelBuffer() { return new Float32Array(63); }

function buildPixels(lm, vw, vh, P) {
  for (let i = 0; i < 21; i++) {
    P[3 * i] = lm[i].x * vw;
    P[3 * i + 1] = lm[i].y * vh;
    P[3 * i + 2] = (lm[i].z || 0) * vw;
  }
}

// 2D (image-plane) and 3D distances between landmarks a and b.
function d2(P, a, b) {
  return Math.hypot(P[3 * a] - P[3 * b], P[3 * a + 1] - P[3 * b + 1]);
}
function d3(P, a, b) {
  return Math.hypot(P[3 * a] - P[3 * b], P[3 * a + 1] - P[3 * b + 1], P[3 * a + 2] - P[3 * b + 2]);
}

// 3D angle in degrees at landmark b, formed by a-b-c.
function angle3(P, a, b, c) {
  const ax = P[3 * a] - P[3 * b], ay = P[3 * a + 1] - P[3 * b + 1], az = P[3 * a + 2] - P[3 * b + 2];
  const cx = P[3 * c] - P[3 * b], cy = P[3 * c + 1] - P[3 * b + 1], cz = P[3 * c + 2] - P[3 * b + 2];
  const den = Math.hypot(ax, ay, az) * Math.hypot(cx, cy, cz);
  if (den < 1e-6) return 180;
  return Math.acos(clamp((ax * cx + ay * cy + az * cz) / den, -1, 1)) * 180 / Math.PI;
}

/*
   Plausibility gate for a detection. Checks geometry, never handedness.
   The palm core (wrist and the four MCP joints) must be in frame and the hand must
   span a usable size. Fingertips may leave the frame when the hand is close to the
   camera: classification still works from the visible joints.
*/
const PALM_CORE = [0, 5, 9, 13, 17];
function isPlausibleHand(lm, P) {
  if (d2(P, LM_WRIST, LM_MIDDLE_MCP) < CONFIG.minHandPx) return false;
  for (let k = 0; k < PALM_CORE.length; k++) {
    const p = lm[PALM_CORE[k]];
    if (!(p.x > -0.1 && p.x < 1.1 && p.y > -0.1 && p.y < 1.1)) return false;
  }
  return true;
}

/*
   Finger extension score in [0,1], from three cues that are all relative to
   the hand itself (no absolute pixel thresholds):
     reach    — 3D tip distance from wrist vs. MCP distance from wrist.
                A curled finger folds its tip back toward the palm.
     straight — 3D interior angle at the PIP joint (MCP-PIP-DIP). Curled fingers are bent.
     align    — 3D direction of the finger (MCP->tip) vs. the palm axis
                (wrist->MCP). Curled fingers point back into the palm.
*/
function fingerScore(P, f) {
  const mcp = f[0], pip = f[1], dip = f[2], tip = f[3];
  // 3D reach: a finger pointing at the camera keeps its length in depth, so it is not mistaken for a curl.
  const reach = d3(P, tip, LM_WRIST) / Math.max(d3(P, mcp, LM_WRIST), 1e-6);
  const reachS = smoothstep(CONFIG.reachFlexed, CONFIG.reachExtended, reach);
  // True PIP joint angle: interior angle between the proximal and middle phalanges.
  const straightS = smoothstep(CONFIG.straightFlexed, CONFIG.straightExtended, angle3(P, mcp, pip, dip));

  const ax = P[3 * tip] - P[3 * mcp], ay = P[3 * tip + 1] - P[3 * mcp + 1], az = P[3 * tip + 2] - P[3 * mcp + 2];
  const bx = P[3 * mcp] - P[3 * LM_WRIST], by = P[3 * mcp + 1] - P[3 * LM_WRIST + 1], bz = P[3 * mcp + 2] - P[3 * LM_WRIST + 2];
  const den = Math.hypot(ax, ay, az) * Math.hypot(bx, by, bz);
  const cos = den > 1e-6 ? (ax * bx + ay * by + az * bz) / den : 0;
  const alignS = smoothstep(0.2, 0.75, cos);

  // Geometric mean: any single weak cue pulls the score down, so a finger that is
  // clearly bent at one joint cannot be carried over the extended threshold by the others.
  return Math.cbrt(reachS * straightS * alignS);
}

// Thumb extension: reach from the wrist plus a straight IP joint.
function thumbScore(P) {
  const reach = d2(P, LM_THUMB_TIP, LM_WRIST) / Math.max(d2(P, LM_THUMB_MCP, LM_WRIST), 1e-6);
  const reachS = smoothstep(1.15, 1.5, reach);
  const straightS = smoothstep(120, 165, angle3(P, LM_THUMB_MCP, LM_THUMB_IP, LM_THUMB_TIP));
  return 0.6 * reachS + 0.4 * straightS;
}

// Sine of the 2D angle between wrist->index-MCP and wrist->pinky-MCP. Near zero when the palm is edge-on.
function palmSpread2D(P) {
  const ax = P[3 * LM_INDEX_MCP] - P[0], ay = P[3 * LM_INDEX_MCP + 1] - P[1];
  const bx = P[3 * LM_PINKY_MCP] - P[0], by = P[3 * LM_PINKY_MCP + 1] - P[1];
  const den = Math.hypot(ax, ay) * Math.hypot(bx, by);
  return den > 1e-6 ? Math.abs(ax * by - ay * bx) / den : 0;
}

/*
   Palm orientation from the 3D palm normal n = (index-MCP - wrist) x (pinky-MCP - wrist).
   facing = |n.z| / |n|: 1 when the palm faces the camera, 0 when it is edge-on.
   Using z makes this robust to the 2D foreshortening that fools width-only checks.
*/
function palmOrientation(P, out) {
  const ax = P[3 * LM_INDEX_MCP] - P[0], ay = P[3 * LM_INDEX_MCP + 1] - P[1], az = P[3 * LM_INDEX_MCP + 2] - P[2];
  const bx = P[3 * LM_PINKY_MCP] - P[0], by = P[3 * LM_PINKY_MCP + 1] - P[1], bz = P[3 * LM_PINKY_MCP + 2] - P[2];
  const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
  const len = Math.hypot(nx, ny, nz);
  out.facing = len > 1e-6 ? Math.abs(nz) / len : 0;
  out.side = nz >= 0 ? 1 : -1;
  return out;
}

// Feature record, reused every frame.
function createFeatures() {
  return {
    handPx: 1,
    scores: new Float32Array(4),   // index, middle, ring, pinky
    dec: new Float32Array(4),      // decisiveness per finger, 0..1
    states: new Int8Array(4),      // +1 extended, -1 flexed, 0 ambiguous
    extCount: 0,
    thumb: 0,
    thumbState: 0,
    openness: 0,
    gap: 0,
    spread: 0,
    facing: 0,
    side: 1
  };
}

function analyzeHand(P, F) {
  F.handPx = Math.max(d3(P, LM_WRIST, LM_MIDDLE_MCP), 1e-6);
  let ext = 0, sum = 0;
  for (let k = 0; k < 4; k++) {
    const s = fingerScore(P, FINGERS[k]);
    F.scores[k] = s;
    F.dec[k] = Math.abs(s - 0.5) * 2;
    const st = s >= CONFIG.extendedOn ? 1 : s <= CONFIG.extendedOff ? -1 : 0;
    F.states[k] = st;
    if (st === 1) ext++;
    sum += s;
  }
  F.extCount = ext;
  F.openness = sum / 4;

  F.thumb = thumbScore(P);
  F.thumbState = F.thumb >= CONFIG.thumbExtendedOn ? 1 : F.thumb <= 0.38 ? -1 : 0;

  F.gap = d2(P, LM_INDEX_TIP, LM_MIDDLE_TIP) / F.handPx;
  F.spread = palmSpread2D(P);
  palmOrientation(P, F);
  return F;
}

/*
   Pose classifier. Writes into `out` = { raw, conf, reason }.
   Every rule needs explicit finger states, so ambiguous or partially
   curled fingers always fall through to NONE.
*/
function classifyPose(F, mode, out) {
  const st = F.states, d = F.dec;
  const shuriken = mode === "shuriken";
  const dMin4 = Math.min(d[0], d[1], d[2], d[3]);
  out.raw = G.NONE;
  out.conf = 0;
  out.reason = "none";

  if (st[0] === -1 && st[1] === -1 && st[2] === -1 && st[3] === -1) {
    out.raw = G.FIST;
    out.conf = dMin4;
    out.reason = "fist";
  } else if (F.extCount === 4) {
    if (F.spread < CONFIG.palmSpreadMin || F.facing < CONFIG.palmFacingMin) {
      out.reason = "palm-edge-on";
    } else if (shuriken) {
      if (F.thumbState === 1) {
        out.raw = G.SHURIKEN;
        out.conf = Math.min(dMin4, Math.abs(F.thumb - 0.5) * 2);
        out.reason = "shuriken";
      } else {
        out.reason = "open-no-thumb";
      }
    } else {
      out.raw = G.OPEN;
      out.conf = dMin4;
      out.reason = "open-palm";
    }
  } else if (shuriken) {
    // Shuriken only activates from a full open palm. No other pose can trigger it.
    out.reason = "shuriken-needs-open-palm";
  } else if (st[0] === 1 && st[1] === -1 && st[2] === -1 && st[3] === -1) {
    out.raw = G.BLUE;
    out.conf = dMin4;
    out.reason = "index-only";
  } else if (st[1] === 1 && st[0] === -1 && st[2] === -1 && st[3] === -1) {
    out.raw = G.RED;
    out.conf = dMin4;
    out.reason = "middle-only";
  } else if (st[0] === 1 && st[1] === 1 && st[2] === -1 && st[3] === -1) {
    if (F.gap < CONFIG.joinedMaxGap) {
      out.raw = G.PURPLE;
      out.conf = Math.min(dMin4, 1 - F.gap / CONFIG.joinedMaxGap);
      out.reason = "joined-pair";
    } else {
      out.reason = "separated-pair";
    }
  } else if (st[0] === 0 || st[1] === 0 || st[2] === 0 || st[3] === 0) {
    out.reason = "ambiguous-finger";
  } else {
    out.reason = "mixed-pose";
  }

  if (out.raw !== G.NONE && out.conf < CONFIG.minDecisiveness) {
    out.raw = G.NONE;
    out.reason = "low-confidence";
  }
  return out;
}

/*
   Temporal stabilizer.
   - Ring buffer of the last `historySize` raw poses.
   - Fast path: a strong pose seen for `fastStreak` consecutive frames activates early.
   - Window path: a challenger needs `enterCount` of the last N frames.
   - Hysteresis: the active pose holds while it keeps `releaseCount` frames.
   Only frames with a hand are pushed. Tracking drops are not evidence,
   so they do not end an active gesture.
*/
class PoseStabilizer {
  constructor() {
    this.hist = new Uint8Array(CONFIG.historySize);
    this.hconf = new Float32Array(CONFIG.historySize);
    this.counts = new Int32Array(7);
    this.confSum = new Float32Array(7);
    this.reset();
  }

  reset() {
    this.idx = 0;
    this.filled = 0;
    this.stable = G.NONE;
    this.prev = G.NONE;
    this.changed = false;
    this.viaFast = false;
    this.streakPose = G.NONE;
    this.streak = 0;
  }

  push(raw, conf) {
    const N = CONFIG.historySize;
    this.hist[this.idx] = raw;
    this.hconf[this.idx] = conf;
    this.idx = (this.idx + 1) % N;
    if (this.filled < N) this.filled++;

    if (raw === this.streakPose) this.streak++;
    else { this.streakPose = raw; this.streak = 1; }

    const prev = this.stable;
    let next = prev;
    let viaFast = false;

    if (raw !== G.NONE && raw !== prev && this.streak >= CONFIG.fastStreak && conf >= CONFIG.fastConf) {
      next = raw;
      viaFast = true;
    } else {
      this.counts.fill(0);
      this.confSum.fill(0);
      for (let i = 0; i < this.filled; i++) {
        const g = this.hist[i];
        this.counts[g]++;
        this.confSum[g] += this.hconf[i];
      }
      let best = G.NONE, bestCount = 0;
      for (let g = 1; g < 7; g++) {
        if (g !== prev && this.counts[g] > bestCount) { best = g; bestCount = this.counts[g]; }
      }
      if (best !== G.NONE && bestCount >= CONFIG.enterCount && this.confSum[best] / bestCount >= CONFIG.minDecisiveness) {
        next = best;
      } else if (prev !== G.NONE && this.counts[prev] < CONFIG.releaseCount) {
        next = G.NONE;
      }
    }

    this.prev = prev;
    this.stable = next;
    this.changed = next !== prev;
    this.viaFast = this.changed && viaFast;
    return next;
  }
}

// ==== END PURE ENGINE ====

/* =====================================================================
   DOM references (IDs and classes from index.html, unchanged)
   ===================================================================== */
const $ = sel => document.querySelector(sel);
const video = $("#camera");
const canvas = $("#fx");
const ctx = canvas.getContext("2d");
const stage = $("#stage");
const startBtn = $("#startBtn");
const intro = $("#intro");
const trackingStatus = $("#trackingStatus");
const techniqueLabel = $("#techniqueLabel");
const readout = $("#readout");
const fpsLabel = $("#fpsLabel");
const toast = $("#toast");
const gojoGuide = $("#gojoGuide");
const shurikenGuide = $("#shurikenGuide");
const fullscreenBtn = $("#fullscreenBtn");
const flipBtn = $("#flipBtn");

/* =====================================================================
   Runtime state
   ===================================================================== */
const TAU = Math.PI * 2;
const lerp = (a, b, t) => a + (b - a) * t;
const easeOutCubic = t => 1 - Math.pow(1 - t, 3);

const state = {
  running: false,
  starting: false,
  rafId: 0,
  mode: "gojo",
  facing: "user",
  mirrored: true,
  delegate: "GPU",
  stream: null,
  landmarker: null,
  trackerPromise: null,
  lastVideoTime: -1,
  lastTs: 0,
  lastFrame: 0,
  fps: 0,
  detFps: 0,
  lastDetAt: 0,
  lastSeen: 0,          // last time a plausible hand was detected
  handVisible: false,   // seen within holdMs
  lastLandmarks: null,
  handedness: { label: "—", score: 0 },
  debugOn: CONFIG.debugDefault || new URLSearchParams(location.search).has("debug"),
  toastTimer: 0,
  statusAt: 0,
  readoutKey: "",
  ultReadyAt: 0,
  shakeAmp: 0,
  rawSince: 0,
  lastRaw: -1,
  latencyMs: 0,
  wasVisible: false
};

const diag = { detections: 0, drops: 0, resets: 0, activations: 0, lastEvent: "—" };

// Camera-to-canvas mapping, recomputed on resize, rotation, fullscreen and camera switch.
const view = {
  ready: false,
  sx: 1, sy: 1, ox: 0, oy: 0,
  vw: 0, vh: 0,
  mirror: true,
  minDim: 1,
  rect: { x: 0, y: 0, w: 0, h: 0 }
};

// Engine buffers (single allocation at startup).
const P = createPixelBuffer();
const CP = new Float32Array(42);        // landmarks in canvas CSS pixels, mirror handled by CSS
const F = createFeatures();
const POSE = { raw: G.NONE, conf: 0, reason: "none" };
const stab = new PoseStabilizer();

let ult = null;
const ULT_PHASES = [["rise", 900], ["build", 900], ["blast", 1000], ["impact", 450], ["recover", 700]];
let fistStart = 0;
let fistRelease = 0;
let fistWasArmed = false;
let lastActivationToast = 0;

const PAL = {
  blue: { core: "#f2fbff", mid: "#3fb4ff", deep: "#0a4cff", spark: "#8fdcff" },
  red: { core: "#fff3ee", mid: "#ff4057", deep: "#a0001f", spark: "#ff8a98" },
  purple: { core: "#ffffff", mid: "#b56bff", deep: "#4b12c2", spark: "#e6ccff" }
};

const fx = {
  blue: { x: 0, y: 0, tx: 0, ty: 0, ready: false, level: 0, want: false },
  red: { x: 0, y: 0, tx: 0, ty: 0, ready: false, level: 0, want: false },
  purple: { x: 0, y: 0, tx: 0, ty: 0, ready: false, level: 0, want: false },
  shuriken: { x: 0, y: 0, tx: 0, ty: 0, ready: false, level: 0, want: false },
  charge: { x: 0, y: 0, tx: 0, ty: 0, ready: false, level: 0, want: false, power: 0 }
};

const SPEED_ANGLES = new Float32Array(60);
for (let i = 0; i < 60; i++) SPEED_ANGLES[i] = i * TAU / 60 + 0.025;

const SHURIKEN_PATH = new Path2D();
for (let k = 0; k < 4; k++) {
  const a = k * Math.PI / 2;
  SHURIKEN_PATH.moveTo(Math.cos(a - 0.35) * 0.28, Math.sin(a - 0.35) * 0.28);
  SHURIKEN_PATH.quadraticCurveTo(Math.cos(a - 0.12) * 0.6, Math.sin(a - 0.12) * 0.6, Math.cos(a), Math.sin(a));
  SHURIKEN_PATH.quadraticCurveTo(Math.cos(a + 0.12) * 0.6, Math.sin(a + 0.12) * 0.6, Math.cos(a + 0.35) * 0.28, Math.sin(a + 0.35) * 0.28);
  SHURIKEN_PATH.closePath();
}

const POOL_SIZE = 280;
const particles = [];
for (let i = 0; i < POOL_SIZE; i++) particles.push({ on: false, x: 0, y: 0, vx: 0, vy: 0, life: 0, max: 1, size: 1, color: "#fff" });
let poolCursor = 0;

let halftonePattern = null;

/* =====================================================================
   Notifications and readout
   ===================================================================== */
function notify(message) {
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => toast.classList.remove("show"), 2500);
}

const READOUT = {
  none: ["AWAITING TECHNIQUE", "INFINITY — STANDBY"],
  blue: ["LAPSE BLUE — ACTIVE", "BLUE"],
  red: ["REVERSAL RED — ACTIVE", "RED"],
  purple: ["HOLLOW PURPLE — ACTIVE", "HOLLOW PURPLE"],
  shuriken: ["SHURIKEN — ACTIVE", "SHURIKEN"],
  fist: ["CURSED ENERGY — CHARGING", "CHARGING"],
  openPalm: ["PALM RELEASE — READY", "OPEN PALM"],
  ult: ["HOLLOW PURPLE — RELEASE", "ULTIMATE"]
};

function refreshReadout() {
  const key = ult ? "ult" : GNAME[stab.stable];
  if (key === state.readoutKey) return;
  state.readoutKey = key;
  const row = READOUT[key] || READOUT.none;
  readout.textContent = row[0];
  techniqueLabel.textContent = row[1];
}

function setStatus(text) {
  if (trackingStatus.textContent !== text) trackingStatus.textContent = text;
}

/* =====================================================================
   Canvas sizing and camera-to-canvas mapping

   Mirroring is applied by the browser (CSS and inline transform on both
   #camera and #fx). Coordinates here are therefore never flipped in JS:
   the canvas coordinate system matches the video's, and the transform
   mirrors both together. Text is drawn with a counter-flip so it reads
   correctly on the mirrored canvas.
   ===================================================================== */
function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
  updateMapping();
}

function updateMapping() {
  const cw = canvas.clientWidth, ch = canvas.clientHeight;
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!cw || !ch || !vw || !vh) { view.ready = false; return false; }

  const eW = video.clientWidth || cw, eH = video.clientHeight || ch;
  const vr = video.getBoundingClientRect();
  const cr = canvas.getBoundingClientRect();
  const dx = vr.left - cr.left, dy = vr.top - cr.top;

  const fit = getComputedStyle(video).objectFit;
  let sx, sy;
  if (fit === "cover") { sx = sy = Math.max(eW / vw, eH / vh); }
  else if (fit === "contain") { sx = sy = Math.min(eW / vw, eH / vh); }
  else { sx = eW / vw; sy = eH / vh; }

  const dw = vw * sx, dh = vh * sy;
  view.sx = sx;
  view.sy = sy;
  view.ox = dx + (eW - dw) / 2;
  view.oy = dy + (eH - dh) / 2;
  view.vw = vw;
  view.vh = vh;
  view.minDim = Math.min(cw, ch);
  view.rect.x = view.ox;
  view.rect.y = view.oy;
  view.rect.w = dw;
  view.rect.h = dh;
  view.ready = true;
  return true;
}

function mapLandmarks(lm) {
  for (let i = 0; i < 21; i++) {
    CP[2 * i] = view.ox + lm[i].x * view.vw * view.sx;
    CP[2 * i + 1] = view.oy + lm[i].y * view.vh * view.sy;
  }
}

/* Draws text at a screen position, correct even when the canvas is mirrored. */
function screenText(str, sx, sy) {
  const cx = view.mirror ? canvas.clientWidth - sx : sx;
  ctx.save();
  ctx.translate(cx, sy);
  if (view.mirror) ctx.scale(-1, 1);
  ctx.fillText(str, 0, 0);
  ctx.restore();
}

/* =====================================================================
   Tracker loading (local; GPU first, CPU fallback)
   ===================================================================== */
function loadTracker() {
  if (state.landmarker) return Promise.resolve(state.landmarker);
  if (!state.trackerPromise) {
    state.trackerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(CONFIG.wasmPath);
      const build = delegate => HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: CONFIG.modelPath, delegate },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: CONFIG.detectionConfidence,
        minHandPresenceConfidence: CONFIG.presenceConfidence,
        minTrackingConfidence: CONFIG.trackingConfidence
      });
      try {
        state.landmarker = await build("GPU");
        state.delegate = "GPU";
      } catch (gpuErr) {
        console.warn("GPU delegate unavailable, using CPU.", gpuErr);
        state.landmarker = await build("CPU");
        state.delegate = "CPU";
      }
      return state.landmarker;
    })().catch(err => {
      state.trackerPromise = null;
      const wrapped = new Error(err && err.message ? err.message : "tracker failed");
      wrapped.kind = "tracker";
      throw wrapped;
    });
  }
  return state.trackerPromise;
}

/* =====================================================================
   Camera: open, attach, mirror, switch, teardown
   ===================================================================== */
async function openCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    const e = new Error("no media devices");
    e.name = "NotSupportedError";
    throw e;
  }
  const attempts = [
    { audio: false, video: { facingMode: { ideal: state.facing }, width: { ideal: 1280 }, height: { ideal: 720 } } },
    { audio: false, video: { facingMode: { ideal: state.facing } } },
    { audio: false, video: true }
  ];
  let lastErr = null;
  for (const constraints of attempts) {
    try {
      return await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
      lastErr = err;
      if (["NotAllowedError", "SecurityError", "NotFoundError", "NotReadableError", "AbortError"].includes(err.name)) break;
    }
  }
  throw lastErr;
}

/* Video and overlay get the same transform, so they always stay aligned. */
function applyMirror() {
  state.mirrored = state.facing === "user";
  view.mirror = state.mirrored;
  const t = state.mirrored ? "scaleX(-1)" : "none";
  video.style.transform = t;
  canvas.style.transform = t;
}

function attachStream(stream) {
  state.stream = stream;
  video.srcObject = stream;
  video.playsInline = true;
  video.muted = true;
  video.autoplay = true;
  const track = stream.getVideoTracks()[0];
  if (track) {
    track.onended = () => {
      if (state.running) {
        notify("Camera disconnected. Tap activate to restart.");
        stopCamera();
      }
    };
  }
}

function stopStream() {
  if (state.stream) state.stream.getTracks().forEach(t => t.stop());
  state.stream = null;
  video.srcObject = null;
}

function cameraErrorMessage(err) {
  if (err && err.kind === "tracker") return "Hand tracker failed to load. Check your connection and try again.";
  if (!window.isSecureContext) return "Camera access requires HTTPS or localhost.";
  switch (err && err.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera permission was blocked. Allow camera access in your browser settings.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No usable camera was found on this device.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is busy in another app. Close it and try again.";
    case "NotSupportedError":
      return "This browser cannot access the camera.";
    default:
      return "Could not start camera.";
  }
}

function setStartButton(html, disabled) {
  startBtn.disabled = disabled;
  startBtn.innerHTML = html;
}

async function waitForVideoSize() {
  if (video.videoWidth) return;
  await new Promise(resolve => {
    video.addEventListener("loadedmetadata", resolve, { once: true });
    setTimeout(resolve, 3000);
  });
}

async function startCamera() {
  if (state.running || state.starting) return;
  state.starting = true;
  setStartButton("INITIALIZING...", true);
  setStatus("REQUESTING CAMERA...");

  if (!window.isSecureContext) {
    notify(cameraErrorMessage(null));
    setStatus("CAMERA ERROR");
    setStartButton('TRY AGAIN <span>↗</span>', false);
    state.starting = false;
    return;
  }

  try {
    const stream = await openCamera();
    attachStream(stream);

    setStatus("LOADING TRACKER...");
    await loadTracker();

    await video.play();
    await waitForVideoSize();
    applyMirror();
    resizeCanvas();

    state.running = true;
    state.lastFrame = performance.now();
    intro.classList.add("hidden");
    setStatus("TRACKING ACTIVE");
    fpsLabel.textContent = "HAND TRACKING: SEARCHING";
    notify("Camera activated. Show one hand to begin.");
    state.rafId = requestAnimationFrame(frame);
  } catch (err) {
    console.error(err);
    stopStream();
    notify(cameraErrorMessage(err));
    setStatus("CAMERA ERROR");
    setStartButton('TRY AGAIN <span>↗</span>', false);
  } finally {
    state.starting = false;
  }
}

function stopCamera() {
  state.running = false;
  cancelAnimationFrame(state.rafId);
  stopStream();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  intro.classList.remove("hidden");
  setStatus("CAMERA OFFLINE");
  fpsLabel.textContent = "HAND TRACKING: IDLE";
  setStartButton('ACTIVATE CAMERA <span>↗</span>', false);
  ult = null;
  resetGestureState();
  stage.classList.remove("charging", "shake", "manga", "falling");
}

async function switchCamera() {
  if (!state.running) { notify("Activate the camera first."); return; }
  state.facing = state.facing === "user" ? "environment" : "user";
  cancelAnimationFrame(state.rafId);
  stopStream();
  resetGestureState();
  try {
    const stream = await openCamera();
    attachStream(stream);
    await video.play();
    await waitForVideoSize();
    applyMirror();
    resizeCanvas();
    state.lastFrame = performance.now();
    state.rafId = requestAnimationFrame(frame);
    notify(state.facing === "user" ? "Front camera." : "Rear camera.");
  } catch (err) {
    console.error(err);
    notify(cameraErrorMessage(err));
    stopCamera();
  }
}

/* =====================================================================
   Gesture state machine (side effects of stable pose changes)
   ===================================================================== */
const TECHNIQUE_POSES = [G.BLUE, G.RED, G.PURPLE, G.SHURIKEN];

function onStableChange(prev, next, now) {
  diag.lastEvent = `${GNAME[prev]} -> ${GNAME[next]}  (${stab.viaFast ? "fast" : "window"})`;

  if (prev === G.FIST) {
    fistWasArmed = now - fistStart >= CONFIG.chargeArmMs;
    fistRelease = now;
    stage.classList.remove("charging");
  }
  if (next === G.FIST) {
    fistStart = now;
    fistWasArmed = false;
    fistRelease = 0;
    if (state.mode === "gojo") stage.classList.add("charging");
  }

  if (TECHNIQUE_POSES.includes(next)) {
    // Any technique in between cancels a pending fist release.
    fistRelease = 0;
    fistWasArmed = false;
    diag.activations++;
    state.latencyMs = Math.round(now - state.rawSince);
    if (now - lastActivationToast > CONFIG.toastCooldownMs) {
      notify(next === G.PURPLE ? "HOLLOW PURPLE ACTIVATED" : GNAME[next].toUpperCase() + " ACTIVATED");
      lastActivationToast = now;
    }
  }

  if (next === G.OPEN) {
    const releasable = state.mode === "gojo" && !ult && fistWasArmed && fistRelease &&
      now - fistRelease <= CONFIG.fistToPalmMaxGapMs && now >= state.ultReadyAt;
    fistWasArmed = false;
    fistRelease = 0;
    if (releasable) startUltimate(now);
  }
}

function resetGestureState() {
  stab.reset();
  fistStart = 0;
  fistRelease = 0;
  fistWasArmed = false;
  state.handVisible = false;
  if (!ult) stage.classList.remove("charging", "shake");
  syncWants();
  refreshReadout();
}

function syncWants() {
  const visible = state.handVisible;
  const s = stab.stable;
  fx.blue.want = visible && s === G.BLUE;
  fx.red.want = visible && s === G.RED;
  fx.purple.want = visible && s === G.PURPLE;
  fx.shuriken.want = visible && s === G.SHURIKEN;
  fx.charge.want = visible && s === G.FIST && !ult && state.mode === "gojo";
}

/* =====================================================================
   Targets from the current detection (canvas CSS pixels)
   ===================================================================== */
function updateTargets(now) {
  let px = 0, py = 0;
  const palmIds = [0, 5, 9, 13, 17];
  for (let k = 0; k < palmIds.length; k++) { px += CP[2 * palmIds[k]]; py += CP[2 * palmIds[k] + 1]; }
  px /= palmIds.length;
  py /= palmIds.length;

  fx.blue.tx = CP[2 * LM_INDEX_TIP];
  fx.blue.ty = CP[2 * LM_INDEX_TIP + 1];
  fx.red.tx = CP[2 * LM_MIDDLE_TIP];
  fx.red.ty = CP[2 * LM_MIDDLE_TIP + 1];

  const mx = (CP[2 * LM_INDEX_TIP] + CP[2 * LM_MIDDLE_TIP]) / 2;
  const my = (CP[2 * LM_INDEX_TIP + 1] + CP[2 * LM_MIDDLE_TIP + 1]) / 2;
  const dx = mx - px, dy = my - py;
  const dl = Math.hypot(dx, dy) || 1;
  const handPx = Math.hypot(CP[0] - CP[18], CP[1] - CP[19]);
  fx.purple.tx = mx + (dx / dl) * handPx * 0.25;
  fx.purple.ty = my + (dy / dl) * handPx * 0.25;

  fx.shuriken.tx = px;
  fx.shuriken.ty = py;
  fx.charge.tx = px;
  fx.charge.ty = py;
  fx.charge.power = clamp((now - fistStart) / 1800, 0, 1);
}

/* =====================================================================
   Detection step
   ===================================================================== */
function processDetection(result, now) {
  diag.detections++;
  const landmarks = result && result.landmarks;
  const hasLandmarks = !!(landmarks && landmarks.length > 0);

  // Handedness is reported for display only. It never gates presence.
  if (result && result.handedness && result.handedness[0] && result.handedness[0][0]) {
    state.handedness.label = result.handedness[0][0].categoryName || result.handedness[0][0].displayName || "?";
    state.handedness.score = result.handedness[0][0].score;
  } else {
    state.handedness.label = "—";
    state.handedness.score = 0;
  }

  let plausible = false;
  if (hasLandmarks) {
    buildPixels(landmarks[0], view.vw, view.vh, P);
    plausible = isPlausibleHand(landmarks[0], P);
  }

  if (plausible) {
    const lm = landmarks[0];
    state.lastSeen = now;
    state.lastLandmarks = lm;
    analyzeHand(P, F);
    classifyPose(F, state.mode, POSE);
    if (POSE.raw !== state.lastRaw) {
      state.lastRaw = POSE.raw;
      state.rawSince = now;
    }
    stab.push(POSE.raw, POSE.conf);
    mapLandmarks(lm);
    updateTargets(now);
    if (stab.changed) onStableChange(stab.prev, stab.stable, now);
  } else {
    // Only a detection with a valid hand is evidence. A dropped frame changes nothing here.
    state.lastLandmarks = null;
  }
  refreshReadout();
}

function runDetection(now) {
  if (!state.landmarker || video.readyState < 2 || !view.ready) return;
  if (video.currentTime === state.lastVideoTime) return;
  state.lastVideoTime = video.currentTime;

  const ts = Math.max(now, state.lastTs + 1);
  state.lastTs = ts;

  let result;
  try {
    result = state.landmarker.detectForVideo(video, ts);
  } catch (err) {
    console.warn("Detection frame skipped:", err);
    return;
  }

  if (state.lastDetAt) {
    const inst = 1000 / Math.max(now - state.lastDetAt, 1);
    state.detFps = state.detFps ? lerp(state.detFps, inst, 0.12) : inst;
  }
  state.lastDetAt = now;
  processDetection(result, now);
}

/* =====================================================================
   Drawing primitives (anime VFX, unchanged visual language)
   ===================================================================== */
function drawOrb(x, y, r, pal, now, level, seed, rings, glowScale) {
  if (level < 0.01 || r < 1) return;
  const pulse = 1 + Math.sin(now * 0.005 + seed) * 0.05;
  ctx.save();
  ctx.globalCompositeOperation = "lighter";

  ctx.globalAlpha = level * 0.95;
  const glow = ctx.createRadialGradient(x, y, 0, x, y, r * glowScale * pulse);
  glow.addColorStop(0, pal.core);
  glow.addColorStop(0.18, pal.mid);
  glow.addColorStop(0.5, pal.deep);
  glow.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(x, y, r * glowScale * pulse, 0, TAU);
  ctx.fill();

  ctx.translate(x, y);
  for (let i = 0; i < rings; i++) {
    const rx = r * (1.3 + i * 0.26);
    const ry = r * (0.42 + i * 0.11);
    const dir = i % 2 ? -1 : 1;
    const ang = seed + i * (Math.PI / rings) + now * 0.0009 * dir * (1 + i * 0.35);
    ctx.save();
    ctx.rotate(ang);
    ctx.strokeStyle = i === 1 ? pal.spark : pal.mid;
    ctx.lineWidth = Math.max(0.8, 1.7 - i * 0.2);
    ctx.globalAlpha = level * clamp(0.8 - i * 0.12, 0.3, 0.8);
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, TAU);
    ctx.stroke();
    const th = now * 0.0045 * (i + 1) * dir + seed;
    ctx.fillStyle = "#ffffff";
    ctx.globalAlpha = level * 0.95;
    ctx.beginPath();
    ctx.arc(Math.cos(th) * rx, Math.sin(th) * ry, 1.6 + i * 0.3, 0, TAU);
    ctx.fill();
    ctx.restore();
  }

  ctx.globalAlpha = level;
  const core = ctx.createRadialGradient(0, 0, 0, 0, 0, r * pulse);
  core.addColorStop(0, "#ffffff");
  core.addColorStop(0.5, pal.core);
  core.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = core;
  ctx.beginPath();
  ctx.arc(0, 0, r * pulse, 0, TAU);
  ctx.fill();
  ctx.restore();
}

function drawShuriken(x, y, r, now, level) {
  if (level < 0.01) return;
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.globalAlpha = level;
  ctx.translate(x, y);

  const halo = ctx.createRadialGradient(0, 0, r * 0.2, 0, 0, r * 2.4);
  halo.addColorStop(0, "#ffffff");
  halo.addColorStop(0.25, "#bda3ff");
  halo.addColorStop(0.6, "#6536d9");
  halo.addColorStop(1, "rgba(80,30,180,0)");
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(0, 0, r * 2.4, 0, TAU);
  ctx.fill();

  ctx.globalCompositeOperation = "source-over";
  ctx.rotate((now * 0.0034) % TAU);
  ctx.scale(r, r);
  ctx.fillStyle = "#d9ceff";
  ctx.strokeStyle = "#8e65ff";
  ctx.lineWidth = 0.06;
  ctx.fill(SHURIKEN_PATH);
  ctx.stroke(SHURIKEN_PATH);
  ctx.fillStyle = "#5e38b5";
  ctx.beginPath();
  ctx.arc(0, 0, 0.16, 0, TAU);
  ctx.fill();
  ctx.restore();
}

function emit(x, y, color, count, power, inward, cx, cy) {
  for (let n = 0; n < count; n++) {
    const p = particles[poolCursor];
    poolCursor = (poolCursor + 1) % POOL_SIZE;
    const a = Math.random() * TAU;
    p.on = true;
    p.color = color;
    p.size = 1 + Math.random() * 2.4;
    p.life = 0.45 + Math.random() * 0.6;
    p.max = p.life;
    if (inward) {
      const rad = (40 + Math.random() * 60) * power;
      p.x = cx + Math.cos(a) * rad;
      p.y = cy + Math.sin(a) * rad;
      p.vx = (cx - p.x) * 0.05;
      p.vy = (cy - p.y) * 0.05;
    } else {
      const sp = (0.6 + Math.random() * 2.2) * power;
      p.x = x;
      p.y = y;
      p.vx = Math.cos(a) * sp;
      p.vy = Math.sin(a) * sp;
    }
  }
}

function drawParticles(dt) {
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  for (let i = 0; i < POOL_SIZE; i++) {
    const p = particles[i];
    if (!p.on) continue;
    p.life -= dt;
    if (p.life <= 0) { p.on = false; continue; }
    p.x += p.vx * dt * 60;
    p.y += p.vy * dt * 60;
    p.vx *= 0.98;
    p.vy *= 0.98;
    ctx.globalAlpha = clamp(p.life / p.max, 0, 1);
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.size, 0, TAU);
    ctx.fill();
  }
  ctx.restore();
}

function drawSpeedLines(cx, cy, alpha) {
  if (alpha <= 0.01) return;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  const inner0 = Math.min(w, h);
  const outer = Math.max(w, h) * 0.8;
  for (let i = 0; i < SPEED_ANGLES.length; i++) {
    const a = SPEED_ANGLES[i];
    const inner = inner0 * (0.13 + (i % 5) * 0.025);
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * inner, cy + Math.sin(a) * inner);
    ctx.lineTo(cx + Math.cos(a) * outer, cy + Math.sin(a) * outer);
    ctx.stroke();
  }
  ctx.restore();
}

function buildHalftone() {
  const c = document.createElement("canvas");
  c.width = 8;
  c.height = 8;
  const g = c.getContext("2d");
  g.fillStyle = "rgba(0,0,0,0.9)";
  g.beginPath();
  g.arc(4, 4, 2, 0, TAU);
  g.fill();
  halftonePattern = ctx.createPattern(c, "repeat");
}

/* =====================================================================
   Continuous effects
   ===================================================================== */
function followTarget(e, minDim) {
  if (!e.ready) {
    e.x = e.tx;
    e.y = e.ty;
    e.ready = true;
    return;
  }
  const d = Math.hypot(e.tx - e.x, e.ty - e.y) / Math.max(minDim, 1);
  const a = clamp(0.35 + d * 6, 0.35, 0.92);
  e.x += (e.tx - e.x) * a;
  e.y += (e.ty - e.y) * a;
}

function fadeLevel(e) {
  e.level += ((e.want ? 1 : 0) - e.level) * 0.18;
  if (!e.want && e.level < 0.01) { e.level = 0; e.ready = false; }
}

function drawContinuousEffects(now, minDim) {
  for (const key of ["blue", "red", "purple", "shuriken", "charge"]) {
    const e = fx[key];
    if (e.want) followTarget(e, minDim);
    fadeLevel(e);
  }

  const blue = fx.blue, red = fx.red, purple = fx.purple, shur = fx.shuriken, charge = fx.charge;

  if (blue.level > 0.01) {
    drawOrb(blue.x, blue.y, minDim * 0.05, PAL.blue, now, blue.level, 0, 3, 2.6);
    if (Math.random() < 0.4) emit(blue.x, blue.y, PAL.blue.spark, 1, 0.5);
  }
  if (red.level > 0.01) {
    drawOrb(red.x, red.y, minDim * 0.05, PAL.red, now, red.level, 1.3, 3, 2.6);
    if (Math.random() < 0.4) emit(red.x, red.y, PAL.red.spark, 1, 0.5);
  }
  if (purple.level > 0.01) {
    drawOrb(purple.x, purple.y, minDim * 0.085, PAL.purple, now, purple.level, 2.1, 5, 3.4);
    if (Math.random() < 0.5) emit(purple.x, purple.y, PAL.purple.spark, 1, 0.6);
  }
  if (shur.level > 0.01) {
    drawShuriken(shur.x, shur.y, minDim * 0.09, now, shur.level);
    if (Math.random() < 0.3) emit(shur.x, shur.y, "#a88aff", 1, 0.5);
  }
  if (charge.level > 0.01) {
    const r = minDim * (0.03 + 0.04 * charge.power);
    drawOrb(charge.x, charge.y, r, PAL.purple, now, charge.level * 0.8, 0.7, 3, 2.8);
    emit(charge.x, charge.y, PAL.purple.spark, 1, 0.9, true, charge.x, charge.y);
    state.shakeAmp = Math.max(state.shakeAmp, 1.2 * charge.power);
  }
}

/* =====================================================================
   Ultimate: fist charge -> open palm release -> sphere -> blast -> recovery
   ===================================================================== */
function startUltimate(now) {
  const c = fx.charge;
  const r = view.rect;
  ult = {
    idx: 0,
    t0: now,
    sx: c.ready ? c.x : r.x + r.w / 2,
    sy: c.ready ? c.y : r.y + r.h / 2,
    tx: r.x + r.w * 0.5,
    ty: r.y + r.h * 0.2   // top-centre of the camera frame (face tracking is not used)
  };
  fx.charge.want = false;
  stage.classList.remove("charging");
  stage.classList.add("shake");
  notify("HOLLOW PURPLE — RELEASE!");
  enterUltPhase(0);
}

function enterUltPhase(index) {
  const name = ULT_PHASES[index][0];
  if (name === "build") {
    stage.classList.add("charging");
  } else if (name === "blast") {
    stage.classList.remove("charging");
    stage.classList.add("manga", "shake");
  } else if (name === "impact") {
    stage.classList.add("falling");
  }
}

function finishUltimate(now) {
  stage.classList.remove("shake", "manga", "falling", "charging");
  ult = null;
  state.ultReadyAt = now + CONFIG.ultimateCooldownMs;
  fistWasArmed = false;
  fistRelease = 0;
  syncWants();
  notify("TECHNIQUE COMPLETE");
}

function updateUltimate(now, minDim) {
  const u = ult;
  if (!u) return 0;
  const name = ULT_PHASES[u.idx][0];
  const duration = ULT_PHASES[u.idx][1];
  const el = now - u.t0;
  const t = clamp(el / duration, 0, 1);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  let shake = 0;

  if (name === "rise") {
    const e = easeOutCubic(t);
    const x = lerp(u.sx, u.tx, e);
    const y = lerp(u.sy, u.ty, e);
    drawOrb(x, y, minDim * (0.085 + 0.02 * t), PAL.purple, now, 1, 2.1, 5, 3.4);
    if (Math.random() < 0.8) emit(x, y, "#d8aaff", 2, 1.2);
    shake = 1 + 2 * t;
  } else if (name === "build") {
    drawOrb(u.tx, u.ty, minDim * (0.1 + 0.05 * t), PAL.purple, now, 1, 2.1, 5, 3.4);
    for (let i = 0; i < 3; i++) emit(0, 0, "#e4baff", 1, 1, true, u.tx, u.ty);
    shake = 2 + 4 * t;
  } else if (name === "blast") {
    const radius = Math.max(w, h) * (0.12 + t * 1.15);
    ctx.save();
    ctx.globalCompositeOperation = "screen";
    const flash = ctx.createRadialGradient(u.tx, u.ty, 0, u.tx, u.ty, radius);
    flash.addColorStop(0, `rgba(255,255,255,${0.95 * (1 - t * 0.45)})`);
    flash.addColorStop(0.18, `rgba(205,125,255,${0.85 * (1 - t * 0.55)})`);
    flash.addColorStop(0.55, `rgba(93,25,180,${0.42 * (1 - t)})`);
    flash.addColorStop(1, "rgba(40,0,90,0)");
    ctx.fillStyle = flash;
    ctx.fillRect(0, 0, w, h);
    ctx.restore();

    if (halftonePattern) {
      ctx.save();
      ctx.globalAlpha = 0.22 * (1 - t);
      ctx.fillStyle = halftonePattern;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
    }
    drawSpeedLines(u.tx, u.ty, 0.75 * (1 - t * 0.35));
    drawOrb(u.tx, u.ty, minDim * (0.1 + 0.25 * t), PAL.purple, now, 1 - t * 0.6, 2.1, 5, 3.4);
    if (Math.random() > 0.4) emit(u.tx, u.ty, "#e4baff", 7, 3.5);
    shake = 6 + 12 * (1 - t);
  } else if (name === "impact") {
    ctx.save();
    ctx.fillStyle = `rgba(255,255,255,${0.85 * (1 - t)})`;
    ctx.fillRect(0, 0, w, h);
    ctx.restore();
    shake = 8 * (1 - t);
  } else if (name === "recover") {
    ctx.save();
    ctx.fillStyle = `rgba(0,0,0,${0.5 * (1 - t)})`;
    ctx.fillRect(0, 0, w, h);
    ctx.restore();
    drawSpeedLines(w / 2, h / 2, 0.22 * (1 - t));
    shake = 1.5 * (1 - t);
  }

  if (el >= duration) {
    u.idx++;
    u.t0 = now;
    if (u.idx >= ULT_PHASES.length) finishUltimate(now);
    else enterUltPhase(u.idx);
  }
  return shake;
}

/* =====================================================================
   Debug overlay (off by default: ?debug=1, key D, or tap the tracking label)
   ===================================================================== */
const FINGER_LETTERS = ["I", "M", "R", "P"];
function stateChar(s) { return s === 1 ? "E" : s === -1 ? "F" : "~"; }

function drawDebug(now) {
  const w = canvas.clientWidth;
  ctx.save();
  ctx.font = "11px monospace";
  ctx.textBaseline = "middle";

  if (state.lastLandmarks) {
    const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12], [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20], [5, 9], [9, 13], [13, 17]];
    ctx.strokeStyle = "rgba(120,255,160,0.85)";
    ctx.lineWidth = 1.5;
    for (let b = 0; b < BONES.length; b++) {
      const a = BONES[b][0], c = BONES[b][1];
      ctx.beginPath();
      ctx.moveTo(CP[2 * a], CP[2 * a + 1]);
      ctx.lineTo(CP[2 * c], CP[2 * c + 1]);
      ctx.stroke();
    }
    for (let i = 0; i < 21; i++) {
      ctx.fillStyle = "#ffe066";
      ctx.beginPath();
      ctx.arc(CP[2 * i], CP[2 * i + 1], 3, 0, TAU);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      const sx = view.mirror ? w - CP[2 * i] : CP[2 * i];
      screenText(String(i), sx + 5, CP[2 * i + 1] - 4);
    }
  }

  const since = state.lastSeen ? Math.round(now - state.lastSeen) : -1;
  const handState = state.handVisible ? (since <= 120 ? "TRACKED" : "HOLD (drop)") : "LOST";
  const latest = ult ? ULT_PHASES[ult.idx][0] : "off";
  const cooldown = Math.max(0, Math.round(state.ultReadyAt - now));

  const lines = [
    `MODE ${state.mode}  FACING ${state.facing}  DELEGATE ${state.delegate}`,
    `FPS render ${Math.round(state.fps)}  tracking ${Math.round(state.detFps)}`,
    `HAND ${handState}  last seen ${since >= 0 ? since + "ms" : "never"}  drops ${diag.drops}  resets ${diag.resets}`,
    `HANDEDNESS ${state.handedness.label} ${state.handedness.score.toFixed(2)} (display only, not a gate)`,
    `FINGERS I:${stateChar(F.states[0])}${F.scores[0].toFixed(2)} M:${stateChar(F.states[1])}${F.scores[1].toFixed(2)} R:${stateChar(F.states[2])}${F.scores[2].toFixed(2)} P:${stateChar(F.states[3])}${F.scores[3].toFixed(2)}  EXT ${F.extCount}/4`,
    `THUMB ${stateChar(F.thumbState)}${F.thumb.toFixed(2)}  OPENNESS ${F.openness.toFixed(2)}`,
    `PALM facing ${F.facing.toFixed(2)}  spread ${F.spread.toFixed(2)}  gap ${F.gap.toFixed(2)}  side ${F.side > 0 ? "+z" : "-z"}`,
    `RAW ${GNAME[POSE.raw]}  conf ${POSE.conf.toFixed(2)}  reason ${POSE.reason}`,
    `STABLE ${GNAME[stab.stable]}  streak ${stab.streak}  latency ${state.latencyMs}ms  activations ${diag.activations}`,
    `ULT ${latest}  cooldown ${cooldown}ms  fist ${fistWasArmed ? "ARMED" : "-"}`,
    `EVENT ${diag.lastEvent}`
  ];

  let maxW = 0;
  for (let i = 0; i < lines.length; i++) {
    const m = ctx.measureText(lines[i]).width;
    if (m > maxW) maxW = m;
  }
  const pw = Math.min(maxW + 16, w - 12), ph = lines.length * 15 + 10;
  ctx.fillStyle = "rgba(0,0,0,0.62)";
  ctx.fillRect(6, 6, pw, ph);
  ctx.fillStyle = "#b8ffcf";
  for (let i = 0; i < lines.length; i++) screenText(lines[i], 12, 18 + i * 15);
  ctx.restore();
}

function toggleDebug() {
  state.debugOn = !state.debugOn;
  notify(state.debugOn ? "Debug mode on." : "Debug mode off.");
}

/* =====================================================================
   Main loop: detection and rendering in one rAF cycle
   ===================================================================== */
function frame(now) {
  if (!state.running) return;
  state.rafId = requestAnimationFrame(frame);

  const dt = clamp((now - state.lastFrame) / 1000, 0, 0.05);
  state.lastFrame = now;
  state.fps = state.fps ? lerp(state.fps, 1 / Math.max(dt, 0.001), 0.08) : 60;
  state.shakeAmp = 0;

  runDetection(now);

  // Hand visibility with hold: a brief drop keeps the visuals and the gesture.
  const sinceSeen = state.lastSeen ? now - state.lastSeen : Infinity;
  const nowVisible = sinceSeen <= CONFIG.holdMs;
  if (state.wasVisible && !nowVisible) diag.drops++;
  state.wasVisible = nowVisible;
  state.handVisible = nowVisible;

  // Longer absence resets the gesture state (charge, pending release, active pose).
  if (sinceSeen > CONFIG.lostResetMs && (stab.stable !== G.NONE || fistStart)) {
    resetGestureState();
    diag.resets++;
  }

  if (fistRelease && now - fistRelease > CONFIG.fistToPalmMaxGapMs) {
    fistRelease = 0;
    fistWasArmed = false;
  }
  if (stab.stable === G.FIST && fistStart && now - fistStart >= CONFIG.chargeArmMs && !ult) {
    stage.classList.add("shake");
  }

  syncWants();

  const w = canvas.clientWidth, h = canvas.clientHeight;
  const minDim = view.minDim || Math.min(w, h);
  const ultShake = ult ? updateUltimate(now, minDim) : 0;
  const amp = state.shakeAmp + ultShake;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const sx = amp > 0 ? (Math.random() * 2 - 1) * amp : 0;
  const sy = amp > 0 ? (Math.random() * 2 - 1) * amp : 0;

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.setTransform(dpr, 0, 0, dpr, sx, sy);

  // Fingertip markers on every tracked frame.
  if (nowVisible && state.lastLandmarks) {
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.fillStyle = "#ffffff";
    ctx.shadowColor = "#a98aff";
    ctx.shadowBlur = 8;
    ctx.globalAlpha = 0.55;
    for (const i of [4, 8, 12, 16, 20]) {
      ctx.beginPath();
      ctx.arc(CP[2 * i], CP[2 * i + 1], 2.2, 0, TAU);
      ctx.fill();
    }
    ctx.restore();
  }

  drawContinuousEffects(now, minDim);
  drawParticles(dt);
  if (state.debugOn) drawDebug(now);

  refreshReadout();

  if (now - state.statusAt > 250) {
    state.statusAt = now;
    const trackText = nowVisible ? "LOCKED" : "SEARCHING";
    fpsLabel.textContent = `HAND TRACKING: ${trackText}  •  ${Math.round(state.detFps || 0)} FPS`;
  }
}

/* =====================================================================
   Events
   ===================================================================== */
startBtn.addEventListener("click", startCamera);

document.querySelectorAll(".mode-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    state.mode = btn.dataset.mode === "shuriken" ? "shuriken" : "gojo";
    document.querySelectorAll(".mode-btn").forEach(b => b.classList.toggle("active", b === btn));
    gojoGuide.classList.toggle("hidden", state.mode !== "gojo");
    shurikenGuide.classList.toggle("hidden", state.mode !== "shuriken");
    ult = null;
    resetGestureState();
    stage.classList.remove("charging", "shake", "manga", "falling");
    notify(state.mode === "gojo" ? "Gojo technique selected." : "Shuriken requires an open palm.");
  });
});

if (flipBtn) flipBtn.addEventListener("click", switchCamera);

async function toggleFullscreen() {
  try {
    const fsElement = document.fullscreenElement || document.webkitFullscreenElement;
    if (!fsElement) {
      if (stage.requestFullscreen) await stage.requestFullscreen();
      else if (stage.webkitRequestFullscreen) stage.webkitRequestFullscreen();
      else throw new Error("unsupported");
    } else if (document.exitFullscreen) {
      await document.exitFullscreen();
    } else if (document.webkitExitFullscreen) {
      document.webkitExitFullscreen();
    }
  } catch (err) {
    notify("Fullscreen is not available in this browser.");
  }
}
fullscreenBtn.addEventListener("click", toggleFullscreen);

function onFullscreenChange() {
  const active = !!(document.fullscreenElement || document.webkitFullscreenElement);
  fullscreenBtn.textContent = active ? "⤢ EXIT FULLSCREEN" : "⛶ FULLSCREEN";
  setTimeout(resizeCanvas, 100);
}
document.addEventListener("fullscreenchange", onFullscreenChange);
document.addEventListener("webkitfullscreenchange", onFullscreenChange);

window.addEventListener("resize", resizeCanvas);
window.addEventListener("orientationchange", () => setTimeout(resizeCanvas, 150));
if (window.ResizeObserver) new ResizeObserver(resizeCanvas).observe(canvas);
video.addEventListener("loadedmetadata", updateMapping);

document.addEventListener("visibilitychange", () => {
  if (!document.hidden && state.running) state.lastFrame = performance.now();
});

window.addEventListener("keydown", e => {
  if (e.key === "d" || e.key === "D") toggleDebug();
});
fpsLabel.addEventListener("click", toggleDebug);

window.addEventListener("pagehide", stopStream);
window.addEventListener("beforeunload", stopStream);

/* Initial setup */
buildHalftone();
resizeCanvas();
resetGestureState();
