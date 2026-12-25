import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
import { Hold, LaunchDetector, Projectile, SnapMachine, DomainTrigger, DomainEffect, BurstEffect, FxPool, drawFireball, drawPalmGlow, drawPurpleBall, VoiceListener, matchesDomainPhrase, TRAVEL_MS, IMPACT_MS, EXPLOSION_MS, DOMAIN_MS } from "./abilities.js";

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
  // Shuriken two-hand charging
  maxHands: 2,
  horizontalMaxVertical: 0.7,  // palm axis: vertical share below this = held horizontally
  zoneMaxDx: 1.1,              // second palm horizontal offset (hand-size units)
  zoneMinDy: 0.9,              // second palm vertical offset band, above or below
  zoneMaxDy: 3.4,
  zoneSettleMs: 200,           // second hand must hold the zone this long before charging starts
  chargeSeconds: 7,            // charge duration once the zone is confirmed
  chargeGraceMs: 1200,         // interruption: progress holds this long, then decays
  chargeDecaySeconds: 1.5,     // full decay time after the grace period
  orbDim: 0.25,                // starting brightness of the shuriken orb
  orbModerate: 0.6,            // full-charge brightness (deliberately moderate)

  // Hollow Purple launch and DOMAIN EXPANSION gesture
  launchTilt: -0.35,           // forward tilt of the joined fingertips (hand-size units), negative = toward camera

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

  if (!shuriken && st[0] === -1 && st[1] === -1 && st[2] === -1 && st[3] === -1) {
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
      // Index stays up and middle lifts: Red, without closing the index first.
      out.raw = G.RED;
      out.conf = dMin4;
      out.reason = "index-middle-apart";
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


// Palm centre (average of the palm core) in video-pixel space, written into out.
function palmCentreP(P, out) {
  let x = 0, y = 0;
  for (let k = 0; k < PALM_CORE.length; k++) {
    x += P[3 * PALM_CORE[k]];
    y += P[3 * PALM_CORE[k] + 1];
  }
  out.x = x / PALM_CORE.length;
  out.y = y / PALM_CORE.length;
  return out;
}

/*
   Palm held horizontally: the wrist-to-middle-MCP axis leans more sideways than upright.
   Horizontal when its vertical share is below horizontalMaxVertical.
*/
function isHorizontalPalm(P) {
  const ax = P[3 * LM_MIDDLE_MCP] - P[0], ay = P[3 * LM_MIDDLE_MCP + 1] - P[1];
  const len = Math.hypot(ax, ay);
  return len > 1e-6 && Math.abs(ay) / len < CONFIG.horizontalMaxVertical;
}

/*
   Second palm relative to the primary palm, in hand-size units.
   Returns 0 (not in zone), 1 (above), 2 (below). The two palms must be roughly
   vertically aligned and separated by a band, so they are stacked, not overlapping.
*/
const _zA = { x: 0, y: 0 }, _zB = { x: 0, y: 0 };
function secondHandZone(PA, PBuf, handPx) {
  palmCentreP(PA, _zA);
  palmCentreP(PBuf, _zB);
  const dx = Math.abs(_zB.x - _zA.x) / handPx;
  const dy = (_zB.y - _zA.y) / handPx;
  if (dx > CONFIG.zoneMaxDx) return 0;
  const ady = Math.abs(dy);
  if (ady < CONFIG.zoneMinDy || ady > CONFIG.zoneMaxDy) return 0;
  return dy < 0 ? 1 : 2;
}

/*
   Shuriken charge timer. Charging advances only while the second hand stays in zone
   (after a settle period), so a full charge takes exactly chargeSeconds of in-zone time.
   Interruption: progress holds for chargeGraceMs, then decays. Re-entering resumes.
*/
class ChargeMeter {
  constructor() { this.reset(); }
  reset() {
    this.progress = 0;
    this.zoneHeld = 0;
    this.lastT = 0;
    this.leftAt = -Infinity;
    this.wasIn = false;
  }
  update(nowMs, inZone) {
    const dt = this.lastT ? clamp((nowMs - this.lastT) / 1000, 0, 0.1) : 0;
    this.lastT = nowMs;
    if (inZone) {
      this.wasIn = true;
      this.zoneHeld += dt;
      if (this.zoneHeld * 1000 >= CONFIG.zoneSettleMs) {
        this.progress = Math.min(1, this.progress + dt / CONFIG.chargeSeconds);
      }
    } else {
      if (this.wasIn) { this.wasIn = false; this.zoneHeld = 0; this.leftAt = nowMs; }
      if (this.progress > 0 && nowMs - this.leftAt > CONFIG.chargeGraceMs) {
        this.progress = Math.max(0, this.progress - dt / CONFIG.chargeDecaySeconds);
      }
    }
    return this.progress;
  }
}

/*
   Thumb-to-middle-fingertip distance in hand-size units. Small = touching (pinch).
   SNAP uses this to detect the snap-ready pose and the release.
*/
function pinchRatio(P) {
  return d3(P, LM_THUMB_TIP, LM_MIDDLE_TIP) / Math.max(d3(P, LM_WRIST, LM_MIDDLE_MCP), 1e-6);
}

/*
   Forward tilt of the index and middle fingers: depth of the fingertips relative to their knuckles,
   in hand-size units. Negative = fingertips closer to the camera than the knuckles.
   Uses MediaPipe depth, which is coarser than x and y, so thresholds are approximate.
*/
function forwardTilt(P) {
  const handPx = Math.max(d3(P, LM_WRIST, LM_MIDDLE_MCP), 1e-6);
  const zTip = (P[3 * 8 + 2] + P[3 * 12 + 2]) / 2;
  const zMcp = (P[3 * 5 + 2] + P[3 * 9 + 2]) / 2;
  return (zTip - zMcp) / handPx;
}

/*
   Gojo-style crossed index and middle fingers, approximated in the image plane: both fingers extended
   and the fingertips have swapped sides relative to their knuckles. Mirror-invariant.
   This is an approximation: it cannot tell a true crossing from a strong rotation in depth.
*/
function isCrossedFingers(P, F) {
  if (F.states[0] !== 1 || F.states[1] !== 1) return false;
  const tipDx = P[3 * 8] - P[3 * 12];
  const mcpDx = P[3 * 5] - P[3 * 9];
  const margin = 0.15 * F.handPx;
  return Math.abs(tipDx) > margin && Math.abs(mcpDx) > 1e-6 && Math.sign(tipDx) !== Math.sign(mcpDx);
}

// ==== END PURE ENGINE ====

/* =====================================================================
   Runtime (browser only)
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
const snapGuide = $("#snapGuide");
const domainGuide = $("#domainGuide");
const domainPanel = $("#domainPanel");
const domainBtn = $("#domainBtn");
const voiceBtn = $("#voiceBtn");
const voiceStatus = $("#voiceStatus");
const MODE_NAMES = { gojo: "Blue / Red / Hollow Purple", shuriken: "Shuriken", domain: "Domain Expansion", snap: "Snap" };

const TAU = Math.PI * 2;
const lerp = (a, b, t) => a + (b - a) * t;
const easeOutCubic = t => 1 - Math.pow(1 - t, 3);
const easeInOutCubic = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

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
  clock: 0,              // rAF timestamp of the current frame; abilities use this clock only
  lastTs: 0,
  lastFrame: 0,
  fps: 0,
  detFps: 0,
  lastDetAt: 0,
  lastSeen: 0,           // last time the primary hand was valid
  handVisible: false,    // seen within holdMs
  lastLandmarks: null,
  handedness: { label: "—", score: 0 },
  handCount: 0,          // valid hands in the last detection
  primary: -1,           // index of the hand driving the gesture
  horizontal: false,     // shuriken: primary palm held horizontally
  zoneCode: 0,           // shuriken: 0 none, 1 second hand above, 2 below
  zoneSeenAt: 0,
  orbRoll: 0,            // shuriken: orientation of the palm orb (radians)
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

// Camera-to-canvas mapping.
const view = {
  ready: false,
  sx: 1, sy: 1, ox: 0, oy: 0,
  vw: 0, vh: 0,
  mirror: true,
  minDim: 1,
  rect: { x: 0, y: 0, w: 0, h: 0 }
};

// Per-hand buffers (index 0 and 1), allocated once.
const PB = [createPixelBuffer(), createPixelBuffer()];
const FB = [createFeatures(), createFeatures()];
const PO = [{ raw: 0, conf: 0, reason: "" }, { raw: 0, conf: 0, reason: "" }];
const VALID = [false, false];
const CP = new Float32Array(42);        // primary hand landmarks in canvas CSS pixels
const stab = new PoseStabilizer();
const meter = new ChargeMeter();
const _pc = { x: 0, y: 0 };
const _zc = { x: 0, y: 0 };
const _q = { x: 0, y: 0 };
let dbgF = FB[0];
let dbgPose = PO[0];

let ult = null;

// Ability objects. Each is created once and reset by cancelAbilities() on mode change or camera stop.
const projectile = new Projectile();
const launcher = new LaunchDetector();
const impactFx = new BurstEffect("purple", IMPACT_MS, 9);
const explosionFx = new BurstEffect("fire", EXPLOSION_MS, 10);
const snapM = new SnapMachine();
const domainTrig = new DomainTrigger();
const domainFx = new DomainEffect();
const fxPool = new FxPool(260);
const snapP = { ix: 0, iy: 0, px: 0, py: 0, rx: 0, ry: 0, dx: 0, dy: 0 };
const purpleAxis = { x: 1, y: 0 };
let fwdTilt = 0;
let crossed = false;
let pinch = 1;
let voice = null;
let lastAbilityShake = 0;
const ULT_PHASES = [["rise", 900], ["build", 900], ["blast", 900], ["shatter", 1300], ["restore", 700]];
const SHARD_COUNT = 10;
let shards = [];
let shardBase = 0;
let snapReady = false;
let fistStart = 0;
let fistRelease = 0;
let fistWasArmed = false;
let lastActivationToast = 0;
let lastFilter = "";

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
  sorb: { x: 0, y: 0, tx: 0, ty: 0, ready: false, level: 0, want: false },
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

// Offscreen snapshot used by the glass-shatter release (created once).
const snapCanvas = document.createElement("canvas");
const snapCtx = snapCanvas.getContext("2d");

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
   Canvas sizing and mapping
   Mirroring is applied by the browser: video and canvas share one inline
   transform, so coordinates are never flipped in JS. Text is counter-flipped.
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

// Video-pixel point -> canvas CSS pixel point.
function mapP(px, py, out) {
  out.x = view.ox + px * view.sx;
  out.y = view.oy + py * view.sy;
  return out;
}

function screenText(str, sx, sy) {
  const cx = view.mirror ? canvas.clientWidth - sx : sx;
  ctx.save();
  ctx.translate(cx, sy);
  if (view.mirror) ctx.scale(-1, 1);
  ctx.fillText(str, 0, 0);
  ctx.restore();
}

/* =====================================================================
   Tracker (local; GPU first, CPU fallback; up to two hands)
   ===================================================================== */
function loadTracker() {
  if (state.landmarker) return Promise.resolve(state.landmarker);
  if (!state.trackerPromise) {
    state.trackerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(CONFIG.wasmPath);
      const build = delegate => HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: CONFIG.modelPath, delegate },
        runningMode: "VIDEO",
        numHands: CONFIG.maxHands,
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
   Camera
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

// Video and canvas share one transform, so they always stay aligned.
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
  cancelAbilities();
  resetGestureState();
}

// Flip keeps the existing behaviour: a new stream for the other camera.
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
   Gesture state machine
   ===================================================================== */
const TECHNIQUE_POSES = [G.BLUE, G.RED, G.PURPLE, G.SHURIKEN];

function burst(x, y, color) {
  emit(x, y, color, 36, 2.6);
  emit(x, y, "#ffffff", 10, 1.6);
}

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

  // Shuriken release: leaving the shuriken pose with an orb charged releases it with a burst.
  if (prev === G.SHURIKEN && next !== G.SHURIKEN) {
    if (meter.progress > 0.02) burst(fx.sorb.x, fx.sorb.y, PAL.purple.spark);
    meter.reset();
  }

  if (TECHNIQUE_POSES.includes(next)) {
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
  state.horizontal = false;
  state.zoneCode = 0;
  if (!ult) stage.classList.remove("charging", "shake");
  syncWants();
  refreshReadout();
}

// Each effect is visible only for its own mode and pose. Blue/Red/Gojo never run in Shuriken mode.
function syncWants() {
  const visible = state.handVisible;
  const s = stab.stable;
  const m = state.mode;
  fx.blue.want = visible && m === "gojo" && s === G.BLUE;
  fx.red.want = visible && m === "gojo" && s === G.RED;   // crossfades with Blue as the middle finger lifts
  fx.purple.want = visible && m === "gojo" && s === G.PURPLE && !projectile.active;
  fx.shuriken.want = visible && m === "shuriken" && s === G.SHURIKEN;
  fx.sorb.want = visible && m === "shuriken" && s === G.SHURIKEN && state.horizontal;
  fx.charge.want = visible && m === "gojo" && s === G.FIST && !ult;
}

/* Targets (canvas CSS pixels) from the primary hand. */
function updateTargets(now) {
  let px = 0, py = 0;
  const palmIds = [0, 5, 9, 13, 17];
  for (let k = 0; k < palmIds.length; k++) { px += CP[2 * palmIds[k]]; py += CP[2 * palmIds[k] + 1]; }
  px /= palmIds.length;
  py /= palmIds.length;

  fx.blue.tx = CP[2 * 8];
  fx.blue.ty = CP[2 * 8 + 1];
  fx.red.tx = CP[2 * 12];
  fx.red.ty = CP[2 * 12 + 1];

  // Hollow Purple: directly above the joined tips, along the direction the fingers point.
  // For an upright hand that is screen-up; it follows the hand as it rotates.
  const mx = (CP[2 * 8] + CP[2 * 12]) / 2;
  const my = (CP[2 * 8 + 1] + CP[2 * 12 + 1]) / 2;
  const kx = (CP[2 * 5] + CP[2 * 9]) / 2;
  const ky = (CP[2 * 5 + 1] + CP[2 * 9 + 1]) / 2;
  const ax = mx - kx, ay = my - ky;
  const al = Math.hypot(ax, ay) || 1;
  const handPx = Math.hypot(CP[0] - CP[18], CP[1] - CP[19]);
  purpleAxis.x = ax / al;
  purpleAxis.y = ay / al;
  fx.purple.tx = mx + purpleAxis.x * handPx * 0.3;
  fx.purple.ty = my + purpleAxis.y * handPx * 0.3;

  // SNAP positions: fireball at the index tip, palm glow at the palm, directional fireball past the middle tip.
  const ix = CP[2 * 8], iy = CP[2 * 8 + 1];
  snapP.ix += (ix - snapP.ix) * 0.5;
  snapP.iy += (iy - 0.25 * handPx - snapP.iy) * 0.5;
  snapP.px += (px - snapP.px) * 0.5;
  snapP.py += (py - snapP.py) * 0.5;
  const mdx = CP[2 * 12] - CP[2 * 9], mdy = CP[2 * 12 + 1] - CP[2 * 9 + 1];
  const ml = Math.hypot(mdx, mdy) || 1;
  snapP.dx = mdx / ml;
  snapP.dy = mdy / ml;
  snapP.rx = CP[2 * 12] + snapP.dx * 0.35 * handPx;
  snapP.ry = CP[2 * 12 + 1] + snapP.dy * 0.35 * handPx;

  fx.shuriken.tx = px;
  fx.shuriken.ty = py;
  fx.charge.tx = px;
  fx.charge.ty = py;
  fx.charge.power = clamp((now - fistStart) / 1800, 0, 1);

  // Shuriken orb: above the palm, in the palm's own frame (video pixels mapped to canvas).
  const pr = state.primary;
  if (pr >= 0) {
    const P0 = PB[pr];
    palmCentreP(P0, _pc);
    const h = FB[pr].handPx;
    mapP(_pc.x, _pc.y - 0.85 * h, _q);
    fx.sorb.tx = _q.x;
    fx.sorb.ty = _q.y;
    state.orbRoll = axisRoll(P0);
  }
}

function axisRoll(P) {
  // Angle of the hand axis (wrist -> middle MCP) measured from upward; used to orient the orb rings.
  const ax = P[27] - P[0], ay = P[28] - P[1];
  return Math.atan2(ax, -ay);
}

/* =====================================================================
   Detection: up to two hands. Gojo uses hand 0 only (unchanged behaviour).
   Shuriken picks the hand showing the shuriken pose as primary; the other
   valid hand is the second hand used for charging.
   ===================================================================== */
function processDetection(result, now) {
  diag.detections++;
  const list = result && result.landmarks ? result.landmarks : [];
  const n = Math.min(list.length, CONFIG.maxHands);
  const h0 = result && result.handedness && result.handedness[0] && result.handedness[0][0];
  state.handedness.label = h0 ? (h0.categoryName || h0.displayName || "?") : "—";
  state.handedness.score = h0 ? h0.score : 0;

  const shuriken = state.mode === "shuriken";
  const scan = shuriken ? n : Math.min(n, 1);
  VALID[0] = VALID[1] = false;
  for (let i = 0; i < scan; i++) {
    buildPixels(list[i], view.vw, view.vh, PB[i]);
    VALID[i] = isPlausibleHand(list[i], PB[i]);
    if (VALID[i]) {
      analyzeHand(PB[i], FB[i]);
      classifyPose(FB[i], state.mode, PO[i]);
    }
  }

  let prim = -1;
  if (shuriken) {
    for (let i = 0; i < scan; i++) if (VALID[i] && PO[i].raw === G.SHURIKEN) { prim = i; break; }
    if (prim < 0) for (let i = 0; i < scan; i++) if (VALID[i]) { prim = i; break; }
  } else if (VALID[0]) {
    prim = 0;
  }

  let sec = -1;
  if (shuriken && prim >= 0) {
    for (let i = 0; i < scan; i++) if (VALID[i] && i !== prim) { sec = i; break; }
  }

  state.handCount = (VALID[0] ? 1 : 0) + (VALID[1] ? 1 : 0);

  if (prim >= 0) {
    state.lastSeen = now;
    state.primary = prim;
    state.lastLandmarks = list[prim];
    dbgF = FB[prim];
    dbgPose = PO[prim];
    if (PO[prim].raw !== state.lastRaw) {
      state.lastRaw = PO[prim].raw;
      state.rawSince = now;
    }
    stab.push(PO[prim].raw, PO[prim].conf);
    mapLandmarks(list[prim]);
    state.horizontal = shuriken && isHorizontalPalm(PB[prim]);
    if (sec >= 0) {
      const z = secondHandZone(PB[prim], PB[sec], FB[prim].handPx);
      state.zoneCode = z;
      if (z) state.zoneSeenAt = now;
    } else {
      state.zoneCode = 0;
    }
    updateTargets(now);
    if (stab.changed) onStableChange(stab.prev, stab.stable, now);
    abilityInputs(PB[prim], FB[prim]);
  } else {
    state.lastLandmarks = null;
    state.primary = -1;
    state.zoneCode = 0;
    state.horizontal = false;
    abilityInputs(null, null);
  }
  updateAbilities(now);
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
   Drawing primitives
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

// Fade in over ~0.3 s, out over ~0.5 s: orbs never pop on or off.
function fadeLevel(e) {
  const rate = e.want ? 0.18 : 0.12;
  e.level += ((e.want ? 1 : 0) - e.level) * rate;
  if (!e.want && e.level < 0.01) { e.level = 0; e.ready = false; }
}

function drawContinuousEffects(now, minDim) {
  for (const key of ["blue", "red", "purple", "shuriken", "sorb", "charge"]) {
    const e = fx[key];
    if (e.want) followTarget(e, minDim);
    fadeLevel(e);
  }

  const blue = fx.blue, red = fx.red, purple = fx.purple, shur = fx.shuriken, sorb = fx.sorb, charge = fx.charge;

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
  if (sorb.level > 0.01) {
    // Brightness grows over the 7-second charge, from dim to moderate. It never reaches full brightness.
    const p = meter.progress;
    const bright = lerp(CONFIG.orbDim, CONFIG.orbModerate, p);
    const r = minDim * (0.035 + 0.012 * p);
    drawOrb(sorb.x, sorb.y, r, PAL.purple, now, sorb.level * bright, state.orbRoll, 3, 2.6);
    if (p > 0.05 && Math.random() < 0.25 * p) emit(sorb.x, sorb.y, PAL.purple.spark, 1, 0.4);
  }
  if (charge.level > 0.01) {
    const r = minDim * (0.03 + 0.04 * charge.power);
    drawOrb(charge.x, charge.y, r, PAL.purple, now, charge.level * 0.8, 0.7, 3, 2.8);
    emit(charge.x, charge.y, PAL.purple.spark, 1, 0.9, true, charge.x, charge.y);
    state.shakeAmp = Math.max(state.shakeAmp, 1.2 * charge.power);
  }
}

/* =====================================================================
   Gojo ultimate: fist -> open palm -> sphere -> blast -> glass shatter -> restore
   ===================================================================== */
function setFilter(g) {
  const value = g < 0.01 ? "" : `grayscale(${g.toFixed(2)}) contrast(${(1 + 0.6 * g).toFixed(2)})`;
  if (value === lastFilter) return;
  lastFilter = value;
  video.style.filter = value;
}

function startUltimate(now) {
  const c = fx.charge;
  const r = view.rect;
  ult = {
    idx: 0,
    t0: now,
    sx: c.ready ? c.x : r.x + r.w / 2,
    sy: c.ready ? c.y : r.y + r.h / 2,
    tx: r.x + r.w * 0.5,
    ty: r.y + r.h * 0.2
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
    prepareShatter();
  } else if (name === "restore") {
    stage.classList.remove("shake");
  }
}

// Snapshot the live frame in greyscale and cut it into shards. Runs once per release.
function prepareShatter() {
  const r = view.rect;
  try {
    if (snapCanvas.width !== view.vw) snapCanvas.width = view.vw;
    if (snapCanvas.height !== view.vh) snapCanvas.height = view.vh;
    const canFilter = "filter" in snapCtx;
    if (canFilter) snapCtx.filter = "grayscale(1) contrast(1.4)";
    snapCtx.drawImage(video, 0, 0, view.vw, view.vh);
    if (canFilter) snapCtx.filter = "none";
    snapReady = true;
  } catch (err) {
    console.warn("Shatter snapshot unavailable; using cracks only.", err);
    snapReady = false;
  }
  buildShards(ult.tx, ult.ty, Math.hypot(r.w, r.h) * 0.75);
}

// Radial glass cracks from the impact point: an inner ring and an outer ring of shards.
function buildShards(cx, cy, R) {
  shards = [];
  shardBase = Math.random() * TAU;
  const step = TAU / SHARD_COUNT;
  for (let k = 0; k < SHARD_COUNT; k++) {
    const a0 = shardBase + k * step;
    const a1 = a0 + step;
    const am = a0 + step / 2;
    const r1 = R * (0.3 + Math.random() * 0.1);
    const r2 = R * (0.62 + Math.random() * 0.12);
    const j0 = (Math.random() - 0.5) * step * 0.35;
    const j1 = (Math.random() - 0.5) * step * 0.35;
    const inner = [
      cx, cy,
      cx + Math.cos(a0) * r1, cy + Math.sin(a0) * r1,
      cx + Math.cos(am) * r1 * 1.08, cy + Math.sin(am) * r1 * 1.08,
      cx + Math.cos(a1) * r1, cy + Math.sin(a1) * r1
    ];
    shards.push(makeShard(inner, am, R * 0.16));
    const outer = [
      cx + Math.cos(a0) * r1, cy + Math.sin(a0) * r1,
      cx + Math.cos(a0 + j0) * r2, cy + Math.sin(a0 + j0) * r2,
      cx + Math.cos(am) * r2 * 1.12, cy + Math.sin(am) * r2 * 1.12,
      cx + Math.cos(a1 + j1) * r2, cy + Math.sin(a1 + j1) * r2,
      cx + Math.cos(a1) * r1, cy + Math.sin(a1) * r1
    ];
    shards.push(makeShard(outer, am, R * 0.32));
  }
}

function makeShard(flat, dirAngle, dist) {
  const d = dist * (0.8 + Math.random() * 0.4);
  return { pts: Float32Array.from(flat), dx: Math.cos(dirAngle) * d, dy: Math.sin(dirAngle) * d };
}

const SHATTER_CRACK_END = 0.23;

// t in 0..1 across the shatter phase. Cracks grow first, then the pieces separate and fade.
function drawShatter(t, impact, R) {
  const r = view.rect;
  const cracking = t < SHATTER_CRACK_END;
  const crackT = Math.min(1, t / SHATTER_CRACK_END);
  const sepT = cracking ? 0 : easeOutCubic(Math.min(1, (t - SHATTER_CRACK_END) / (1 - SHATTER_CRACK_END)));
  const alpha = cracking ? 1 : clamp(1 - Math.max(0, sepT - 0.45) * 1.8, 0, 1);

  ctx.save();
  if (snapReady) {
    if (cracking) {
      ctx.globalAlpha = 1;
      ctx.drawImage(snapCanvas, r.x, r.y, r.w, r.h);
    } else {
      ctx.globalAlpha = alpha;
      for (let i = 0; i < shards.length; i++) {
        const s = shards[i];
        const ox = s.dx * sepT, oy = s.dy * sepT;
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(s.pts[0] + ox, s.pts[1] + oy);
        for (let p = 2; p < s.pts.length; p += 2) ctx.lineTo(s.pts[p] + ox, s.pts[p + 1] + oy);
        ctx.closePath();
        ctx.clip();
        ctx.drawImage(snapCanvas, r.x + ox, r.y + oy, r.w, r.h);
        ctx.restore();
      }
    }
  }

  // Crack lines radiate from the impact point while the glass breaks.
  const crackAlpha = cracking ? 0.9 : alpha * 0.7 * (1 - sepT);
  if (crackAlpha > 0.01) {
    ctx.globalAlpha = crackAlpha;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.6;
    const step = TAU / SHARD_COUNT;
    for (let k = 0; k < SHARD_COUNT; k++) {
      const a = shardBase + k * step;
      const len = R * crackT;
      const mx = impact.x + Math.cos(a + 0.05) * len * 0.55;
      const my = impact.y + Math.sin(a + 0.05) * len * 0.55;
      ctx.beginPath();
      ctx.moveTo(impact.x, impact.y);
      ctx.lineTo(mx, my);
      ctx.lineTo(impact.x + Math.cos(a) * len, impact.y + Math.sin(a) * len);
      ctx.stroke();
    }
  }
  ctx.restore();
}

function clearUltVisuals() {
  setFilter(0);
  lastFilter = "";
  video.style.filter = "";
  shards = [];
  snapReady = false;
  stage.classList.remove("shake", "manga", "falling", "charging");
}

function finishUltimate(now) {
  clearUltVisuals();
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
    // Greyscale fades in as the flash builds.
    setFilter(easeOutCubic(t));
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
    shake = 6 + 10 * (1 - t);
  } else if (name === "shatter") {
    setFilter(1);
    drawShatter(t, { x: u.tx, y: u.ty }, Math.hypot(view.rect.w, view.rect.h) * 0.75);
    shake = 3 * (1 - t);
  } else if (name === "restore") {
    // Back to colour over the live feed. The camera itself was never interrupted.
    setFilter(1 - easeInOutCubic(t));
    drawSpeedLines(w / 2, h / 2, 0.15 * (1 - t));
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
const ZONE_NAMES = ["none", "above", "below"];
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
  const phase = ult ? ULT_PHASES[ult.idx][0] : "off";
  const cooldown = Math.max(0, Math.round(state.ultReadyAt - now));
  const F = dbgF;

  const lines = [
    `MODE ${state.mode}  FACING ${state.facing}  DELEGATE ${state.delegate}`,
    `FPS render ${Math.round(state.fps)}  tracking ${Math.round(state.detFps)}`,
    `HANDS ${state.handCount}  primary ${state.primary}  HAND ${handState}  seen ${since >= 0 ? since + "ms" : "never"}`,
    `drops ${diag.drops}  resets ${diag.resets}  HANDEDNESS ${state.handedness.label} ${state.handedness.score.toFixed(2)} (display only)`,
    `FINGERS I:${stateChar(F.states[0])}${F.scores[0].toFixed(2)} M:${stateChar(F.states[1])}${F.scores[1].toFixed(2)} R:${stateChar(F.states[2])}${F.scores[2].toFixed(2)} P:${stateChar(F.states[3])}${F.scores[3].toFixed(2)}  EXT ${F.extCount}/4`,
    `THUMB ${stateChar(F.thumbState)}${F.thumb.toFixed(2)}  PALM facing ${F.facing.toFixed(2)}  spread ${F.spread.toFixed(2)}  gap ${F.gap.toFixed(2)}`,
    `RAW ${GNAME[dbgPose.raw]}  conf ${dbgPose.conf.toFixed(2)}  reason ${dbgPose.reason}`,
    `STABLE ${GNAME[stab.stable]}  streak ${stab.streak}  latency ${state.latencyMs}ms  activations ${diag.activations}`,
    `SHURIKEN horizontal ${state.horizontal ? "yes" : "no"}  second hand ${ZONE_NAMES[state.zoneCode]}  charge ${(meter.progress * 100).toFixed(0)}%`,
    `ULT ${phase}  cooldown ${cooldown}ms  fist ${fistWasArmed ? "ARMED" : "-"}`,
    `HAND 0 ${VALID[0] ? PO[0].reason : "-"} | HAND 1 ${VALID[1] ? PO[1].reason : "-"} | second-hand zone ${ZONE_NAMES[state.zoneCode]} | horizontal ${state.horizontal}`,
    `ABILITY ${state.mode}  projectile ${projectile.active ? "flying" : "-"}  snap ${snapM.state}  domain ${domainFx.active ? "on" : "off"}  tilt ${fwdTilt.toFixed(2)}  pinch ${pinch.toFixed(2)}`,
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
   Main loop
   ===================================================================== */
function frame(now) {
  if (!state.running) return;
  state.rafId = requestAnimationFrame(frame);

  const dt = clamp((now - state.lastFrame) / 1000, 0, 0.05);
  state.lastFrame = now;
  state.clock = now;
  state.fps = state.fps ? lerp(state.fps, 1 / Math.max(dt, 0.001), 0.08) : 60;
  state.shakeAmp = 0;

  runDetection(now);

  const sinceSeen = state.lastSeen ? now - state.lastSeen : Infinity;
  const nowVisible = sinceSeen <= CONFIG.holdMs;
  if (state.wasVisible && !nowVisible) diag.drops++;
  state.wasVisible = nowVisible;
  state.handVisible = nowVisible;

  // Long absence resets gesture state. A running release animation is not interrupted.
  if (sinceSeen > CONFIG.lostResetMs && (stab.stable !== G.NONE || fistStart)) {
    resetGestureState();
    diag.resets++;
  }

  if (fistRelease && now - fistRelease > CONFIG.fistToPalmMaxGapMs) {
    fistRelease = 0;
    fistWasArmed = false;
  }
  if (stab.stable === G.FIST && fistStart && now - fistStart >= CONFIG.chargeArmMs && !ult && state.mode === "gojo") {
    stage.classList.add("shake");
  }

  // Shuriken second-hand charge: only while the primary palm is shuriken, horizontal, and the second hand is in zone.
  const inZone = state.mode === "shuriken" && stab.stable === G.SHURIKEN && state.horizontal &&
    state.zoneCode !== 0 && nowVisible && (now - state.zoneSeenAt) <= CONFIG.holdMs;
  meter.update(now, inZone);

  syncWants();

  const w = canvas.clientWidth, h = canvas.clientHeight;
  const minDim = view.minDim || Math.min(w, h);
  const ultShake = ult ? updateUltimate(now, minDim) : 0;
  const amp = state.shakeAmp + ultShake + lastAbilityShake;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const sx = amp > 0 ? (Math.random() * 2 - 1) * amp : 0;
  const sy = amp > 0 ? (Math.random() * 2 - 1) * amp : 0;

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.setTransform(dpr, 0, 0, dpr, sx, sy);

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
  const abilityShake = drawAbilities(now, minDim, dt);
  drawParticles(dt);
  const domainShake = drawDomain(now, minDim);
  lastAbilityShake = abilityShake + domainShake;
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
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

domainBtn.addEventListener("click", () => requestDomain("manual"));
voiceBtn.addEventListener("click", () => {
  if (!VoiceListener.supported()) { setVoiceStatus("unsupported"); return; }
  const v = ensureVoice();
  if (v.active) v.stop(); else v.start();
});

if (flipBtn) flipBtn.addEventListener("click", switchCamera);

const IMMERSIVE_CLASS = "fs-on";
function isFullscreen() { return !!(document.fullscreenElement || document.webkitFullscreenElement); }

/*
   Fullscreen targets the whole document, not the stage. The stage was the old target and some
   Android browsers rendered a black stage in that mode. When the browser refuses fullscreen
   (for example iOS Safari), the same layout fills the viewport through the fs-on class.
*/
async function toggleFullscreen() {
  const root = document.documentElement;
  try {
    if (!isFullscreen()) {
      if (root.requestFullscreen) await root.requestFullscreen();
      else if (root.webkitRequestFullscreen) root.webkitRequestFullscreen();
      else throw new Error("no fullscreen API");
    } else if (document.exitFullscreen) {
      await document.exitFullscreen();
    } else if (document.webkitExitFullscreen) {
      document.webkitExitFullscreen();
    }
  } catch (err) {
    document.body.classList.toggle(IMMERSIVE_CLASS);
    notify(document.body.classList.contains(IMMERSIVE_CLASS)
      ? "Full-screen view on (browser fullscreen unavailable)."
      : "Full-screen view off.");
    requestAnimationFrame(() => requestAnimationFrame(resizeCanvas));
  }
}
fullscreenBtn.addEventListener("click", toggleFullscreen);

/*
   Fullscreen: the stage element goes fullscreen and keeps its children, so the stream is not
   re-attached. Layout changes during the transition, so the canvas is re-measured on the next
   frames. A paused video is resumed. The stream itself is never restarted.
*/
function onFullscreenChange() {
  const active = isFullscreen();
  document.body.classList.toggle(IMMERSIVE_CLASS, active);
  fullscreenBtn.textContent = active ? "⤢ EXIT FULLSCREEN" : "⛶ FULLSCREEN";
  // Only reopen the camera if its track ended. A live track is never restarted.
  const track = state.stream && state.stream.getVideoTracks()[0];
  if (state.running && track && track.readyState !== "live") reopenStream();
  if (state.running && video.paused) video.play().catch(() => {});
  // Layout changes during the transition: re-measure on the following frames.
  requestAnimationFrame(() => { resizeCanvas(); requestAnimationFrame(resizeCanvas); });
  setTimeout(resizeCanvas, 250);
}
document.addEventListener("fullscreenchange", onFullscreenChange);
document.addEventListener("webkitfullscreenchange", onFullscreenChange);
document.addEventListener("fullscreenerror", () => notify("Fullscreen request was refused."));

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

/* =====================================================================
   Ability controller. One ability is active at a time. Switching resets the old one.
   ===================================================================== */
function cancelAbilities() {
  clearUltVisuals();
  ult = null;
  projectile.reset();
  launcher.reset();
  impactFx.cancel();
  explosionFx.cancel();
  snapM.reset();
  domainFx.cancel();
  domainTrig.reset();
  fxPool.clear();
  meter.reset();
  if (voice && voice.active) voice.stop();
  lastAbilityShake = 0;
}

function setMode(mode) {
  if (state.mode === mode || !MODE_NAMES[mode]) return;
  cancelAbilities();
  // Orbs from the previous mode disappear at once rather than fading across the switch.
  for (const key of Object.keys(fx)) { fx[key].level = 0; fx[key].ready = false; fx[key].want = false; }
  state.mode = mode;
  stage.classList.remove("charging", "shake", "manga", "falling");
  resetGestureState();
  updatePanels();
  notify(`${MODE_NAMES[mode]} selected.`);
}

function updatePanels() {
  const m = state.mode;
  gojoGuide.classList.toggle("hidden", m !== "gojo");
  shurikenGuide.classList.toggle("hidden", m !== "shuriken");
  snapGuide.classList.toggle("hidden", m !== "snap");
  domainGuide.classList.toggle("hidden", m !== "domain");
  domainPanel.classList.toggle("hidden", m !== "domain");
  document.querySelectorAll(".mode-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === m));
}

// Gesture-side inputs for the ability modules, computed from the primary hand.
function abilityInputs(P, F) {
  if (!P) { fwdTilt = 0; crossed = false; pinch = 1; return; }
  fwdTilt = forwardTilt(P);
  crossed = isCrossedFingers(P, F);
  pinch = pinchRatio(P);
}

// Runs once per detection: advances the active ability's state machine.
function updateAbilities(now) {
  const m = state.mode;
  const visible = state.handVisible;

  if (m === "gojo") {
    const joined = visible && stab.stable === G.PURPLE;
    const tiltOk = joined && fwdTilt < CONFIG.launchTilt;
    const st = launcher.step(joined, tiltOk);
    if (st === "launch" && !projectile.active) {
      const ox = fx.purple.ready ? fx.purple.x : fx.purple.tx;
      const oy = fx.purple.ready ? fx.purple.y : fx.purple.ty;
      const dist = 0.9 * Math.hypot(canvas.clientWidth, canvas.clientHeight);
      projectile.launch(ox, oy, purpleAxis.x, purpleAxis.y, dist, now);
      launcher.consumeLaunch();
      notify("HOLLOW PURPLE — LAUNCH");
    }
  }

  if (m === "domain") {
    if (domainTrig.step(visible && crossed, now)) startDomain(now);
  }

  if (m === "snap") {
    const input = {
      indexOnly: visible && stab.stable === G.BLUE,
      fist: visible && stab.stable === G.FIST,
      pinch: visible ? pinch : 1
    };
    snapM.step(input, now);
    if (snapM.snapped) {
      explosionFx.start(snapP.rx, snapP.ry, now);
      notify("SNAP!");
    }
  }
}

// Draws Hollow Purple projectile/impact and SNAP stages/explosion. Returns this frame's shake.
function drawAbilities(now, minDim, dt) {
  let shake = 0;
  if (projectile.active) {
    const p = projectile.update(now);
    if (p && p.arrived) {
      impactFx.start(p.x, p.y, now);
      notify("HOLLOW PURPLE — IMPACT");
    } else if (p) {
      drawPurpleBall(ctx, p.x, p.y, minDim * 0.085, now, 1);
      if (Math.random() < 0.7) fxPool.spawn(p.x, p.y, (Math.random() - 0.5) * 0.8, (Math.random() - 0.5) * 0.8, 0.4 + Math.random() * 0.4, 1.5 + Math.random() * 2, PAL.purple.spark);
    }
  }
  shake = Math.max(shake, impactFx.draw(ctx, fxPool, now, minDim));

  if (state.mode === "snap" && state.handVisible) {
    const st = snapM.state;
    if (st === "fireball") drawFireball(ctx, fxPool, snapP.ix, snapP.iy, minDim * 0.045, now, 0.85, 0, 0);
    if (st === "glow") drawPalmGlow(ctx, snapP.px, snapP.py, minDim * 0.32, snapM.glowProgress(now));
    if (st === "ready") drawFireball(ctx, fxPool, snapP.rx, snapP.ry, minDim * 0.055, now, 0.95, snapP.dx, snapP.dy);
  }
  shake = Math.max(shake, explosionFx.draw(ctx, fxPool, now, minDim));

  fxPool.update(dt, 0.97);
  fxPool.draw(ctx);
  return shake;
}

// DOMAIN EXPANSION veil and sequence. Drawn last, above everything except the debug overlay.
function drawDomain(now, minDim) {
  if (!domainFx.active) return 0;
  const r = domainFx.draw(ctx, fxPool, now, canvas.clientWidth, canvas.clientHeight, minDim);
  return r.shake;
}

function startDomain(now) {
  domainFx.start(now);
  notify("DOMAIN EXPANSION: INFINITY VOID");
}

// Manual button and voice both go through the same cooldown-aware request.
function requestDomain(source) {
  if (state.mode !== "domain") { notify("Select Domain Expansion first."); return; }
  if (domainFx.active) return;
  const now = state.clock || performance.now();
  if (domainTrig.request(now)) startDomain(now);
  else notify("Domain Expansion is recharging.");
}

const VOICE_TEXT = {
  listening: "Voice: listening. Say \"Domain Expansion: Infinity Void\".",
  denied: "Voice: microphone blocked. Use the button instead.",
  unsupported: "Voice: not supported in this browser. Use the button instead.",
  error: "Voice: error. Use the button instead.",
  stopped: "Voice: stopped. Tap ENABLE VOICE to try again.",
  off: "Voice: off."
};
function setVoiceStatus(status) {
  voiceStatus.textContent = VOICE_TEXT[status] || VOICE_TEXT.off;
  voiceBtn.textContent = status === "listening" ? "⏹ STOP VOICE" : "🎙 ENABLE VOICE";
}
function ensureVoice() {
  if (!voice) voice = new VoiceListener(() => requestDomain("voice"), setVoiceStatus);
  return voice;
}

async function reopenStream() {
  stopStream();
  try {
    const s = await openCamera();
    attachStream(s);
    await video.play();
    notify("Camera reconnected.");
  } catch (err) {
    notify(cameraErrorMessage(err));
    stopCamera();
  }
}

/* Initial setup */
updatePanels();
buildHalftone();
resizeCanvas();
resetGestureState();
