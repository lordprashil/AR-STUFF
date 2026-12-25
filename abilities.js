/* =====================================================================
   LORD CURSED ENERGY V4 — abilities.js

   Hollow Purple projectile and impact, SNAP stage machine and effects,
   DOMAIN EXPANSION trigger, effect and voice listener.

   Timing and state logic is pure (no DOM) so it can be tested in Node.
   Drawing functions take a 2D context and only run in the browser.
   Nothing here touches the camera or the hand tracker: app.js feeds in
   stabilised poses and measurements, and calls update/draw once per frame.
   ===================================================================== */

export const TRAVEL_MS = 3000;           // Hollow Purple projectile: exact travel time
export const GLOW_MS = 2000;             // SNAP palm glow: exact duration
export const DOMAIN_MS = 7000;           // DOMAIN EXPANSION: total sequence length
export const IMPACT_MS = 1400;           // Hollow Purple impact sequence
export const EXPLOSION_MS = 1300;        // SNAP explosion sequence
export const DOMAIN_COOLDOWN_MS = 8000;

export const PINCH_ON = 0.3;             // thumb-to-middle-tip distance (hand-size units): touching
export const PINCH_OPEN = 0.45;          // above this, the pinch has opened
export const SNAP_WINDOW_MS = 600;       // the pinch must open within this time to count as a snap
export const PINCH_HOLD_FRAMES = 4;      // stable pinch frames before a snap is armed
export const LAUNCH_PREP_FRAMES = 3;     // stable forward tilt before the orb is "prepared"
export const LAUNCH_FRAMES = 6;          // stable forward tilt before the launch is confirmed
export const DOMAIN_HOLD_FRAMES = 6;     // crossed-finger pose frames before Domain Expansion activates

const TAU = Math.PI * 2;
function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
function smooth(t) { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); }

/* ---------------------------------------------------------------------
   Stability counter: returns true only after `need` consecutive frames.
   --------------------------------------------------------------------- */
export class Hold {
  constructor(need) { this.need = need; this.count = 0; }
  step(ok) { this.count = ok ? this.count + 1 : 0; return this.count >= this.need; }
  reset() { this.count = 0; }
}

/* ---------------------------------------------------------------------
   Hollow Purple launch detection: joined fingers tilted forward.
   States: idle -> prepare -> launch (once) -> spent until the tilt is released.
   --------------------------------------------------------------------- */
export class LaunchDetector {
  constructor() { this.tiltHold = new Hold(LAUNCH_FRAMES); this.reset(); }
  reset() { this.state = "idle"; this.tiltHold.reset(); this.releaseCount = 0; this.prepHold = new Hold(LAUNCH_PREP_FRAMES); }
  /* joined: purple pose is stable. tiltOk: forward tilt past threshold. Returns the state after this frame. */
  step(joined, tiltOk) {
    if (!joined) { this.reset(); return this.state; }
    if (this.state === "spent") {
      this.releaseCount = tiltOk ? 0 : this.releaseCount + 1;
      if (this.releaseCount >= 4) { this.state = "idle"; this.tiltHold.reset(); }
      return this.state;
    }
    if (tiltOk) {
      if (this.prepHold.step(true)) this.state = "prepare";
      if (this.tiltHold.step(true)) { this.state = "launch"; return this.state; }
    } else {
      this.prepHold.reset();
      this.tiltHold.reset();
      if (this.state === "prepare") this.state = "idle";
    }
    return this.state;
  }
  /* Called once after the launch has been acted on. */
  consumeLaunch() { if (this.state === "launch") this.state = "spent"; this.releaseCount = 0; }
}

/* ---------------------------------------------------------------------
   Projectile: straight-line travel over exactly TRAVEL_MS.
   --------------------------------------------------------------------- */
export class Projectile {
  constructor() { this.active = false; this.done = false; this.x = 0; this.y = 0; this.progress = 0; }
  launch(x, y, dx, dy, distance, now) {
    const l = Math.hypot(dx, dy) || 1;
    this.x0 = x; this.y0 = y;
    this.ux = dx / l; this.uy = dy / l;
    this.dist = distance;
    this.t0 = now;
    this.active = true; this.done = false;
    this.x = x; this.y = y; this.progress = 0;
  }
  /* Returns { x, y, progress, arrived } while active, null otherwise. */
  update(now) {
    if (!this.active) return null;
    const p = clamp((now - this.t0) / TRAVEL_MS, 0, 1);
    this.progress = p;
    this.x = this.x0 + this.ux * this.dist * p;
    this.y = this.y0 + this.uy * this.dist * p;
    if (p >= 1) { this.active = false; this.done = true; return { x: this.x, y: this.y, progress: 1, arrived: true }; }
    return { x: this.x, y: this.y, progress: p, arrived: false };
  }
  reset() { this.active = false; this.done = false; }
}

/* ---------------------------------------------------------------------
   SNAP stage machine.
   Inputs per frame (stabilised where noted):
     indexOnly  — stable index-only pose (Stage 1 fireball)
     fist       — stable fist (Stage 2 palm glow, 2 s)
     pinch      — thumb-to-middle-tip distance in hand-size units (Stage 3 snap-ready)
   States: idle, fireball, glow, ready, snapped (one frame), then back to idle.
   --------------------------------------------------------------------- */
export class SnapMachine {
  constructor() { this.reset(); }
  reset() {
    this.state = "idle";
    this.glowStart = 0;
    this.pinchHold = new Hold(PINCH_HOLD_FRAMES);
    this.pinchStart = 0;
    this.readyStart = 0;
    this.snapped = false;
  }
  /* Returns the state after this frame. `snapped` is true for exactly one frame when a snap confirms. */
  step(input, now) {
    const { indexOnly, fist, pinch } = input;
    this.snapped = false;

    if (this.state === "glow") {
      if (now - this.glowStart >= GLOW_MS) this.state = "idle";
      return this.state;
    }

    if (fist && (this.state === "fireball" || this.state === "idle")) {
      this.state = "glow";
      this.glowStart = now;
      this.pinchHold.reset();
      return this.state;
    }

    const pinching = pinch < PINCH_ON;
    if (this.state === "ready") {
      if (now - this.readyStart > SNAP_WINDOW_MS) { this.state = "idle"; return this.state; }
      if (pinch > PINCH_OPEN) {
        this.snapped = true;
        this.state = "snapped";
        return this.state;
      }
      return this.state;
    }

    if (this.state === "snapped") {
      this.state = "idle";
    }

    // Snap-ready: a held pinch arms the directional fireball.
    if (pinching && (this.state === "idle" || this.state === "fireball")) {
      if (this.pinchHold.step(true)) {
        this.state = "ready";
        this.readyStart = now;
        return this.state;
      }
      return this.state;
    }
    this.pinchHold.reset();

    if (indexOnly && (this.state === "idle" || this.state === "fireball")) {
      this.state = "fireball";
    } else if (!indexOnly && this.state === "fireball") {
      this.state = "idle";
    }
    return this.state;
  }
  /* Opacity-style progress for the palm glow, 0..1 over its exact duration. */
  glowProgress(now) { return this.state === "glow" ? clamp((now - this.glowStart) / GLOW_MS, 0, 1) : 0; }
}

/* ---------------------------------------------------------------------
   DOMAIN EXPANSION trigger: crossed-finger pose held, cooldown, and the
   manual and voice routes all converge here.
   --------------------------------------------------------------------- */
export class DomainTrigger {
  constructor() { this.hold = new Hold(DOMAIN_HOLD_FRAMES); this.readyAt = 0; }
  /* crossed: this frame's crossed-finger pose. Returns true on the frame activation confirms. */
  step(crossed, now) {
    if (now < this.readyAt) { this.hold.reset(); return false; }
    if (this.hold.step(crossed)) { this.hold.reset(); this.readyAt = now + DOMAIN_COOLDOWN_MS; return true; }
    return false;
  }
  /* Manual and voice activation bypass the pose hold but still respect the cooldown. */
  request(now) {
    if (now < this.readyAt) return false;
    this.readyAt = now + DOMAIN_COOLDOWN_MS;
    this.hold.reset();
    return true;
  }
  reset() { this.hold.reset(); }
}

/* Phrase match for voice activation. Case, punctuation and spacing are ignored. */
export function matchesDomainPhrase(text) {
  const t = String(text || "").toLowerCase().replace(/[^a-z ]/g, " ").replace(/\s+/g, " ");
  // Whole-word matching: "expansions" or "voids" must not count as the phrase.
  return /(^| )domain expansion( |$)/.test(t) && /(^| )infinity void( |$)/.test(t);
}

/* ---------------------------------------------------------------------
   Particle pool: fixed size, reused, no per-frame allocation.
   --------------------------------------------------------------------- */
export class FxPool {
  constructor(n) {
    this.p = [];
    for (let i = 0; i < n; i++) this.p.push({ on: false, x: 0, y: 0, vx: 0, vy: 0, life: 0, max: 1, size: 1, color: "#fff" });
    this.i = 0;
  }
  spawn(x, y, vx, vy, life, size, color) {
    const q = this.p[this.i];
    this.i = (this.i + 1) % this.p.length;
    q.on = true; q.x = x; q.y = y; q.vx = vx; q.vy = vy;
    q.life = life; q.max = life; q.size = size; q.color = color;
  }
  update(dt, drag) {
    for (let i = 0; i < this.p.length; i++) {
      const q = this.p[i];
      if (!q.on) continue;
      q.life -= dt;
      if (q.life <= 0) { q.on = false; continue; }
      q.x += q.vx * dt * 60; q.y += q.vy * dt * 60;
      q.vx *= drag; q.vy *= drag;
    }
  }
  draw(ctx) {
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    for (let i = 0; i < this.p.length; i++) {
      const q = this.p[i];
      if (!q.on) continue;
      ctx.globalAlpha = clamp(q.life / q.max, 0, 1) * 0.9;
      ctx.fillStyle = q.color;
      ctx.beginPath();
      ctx.arc(q.x, q.y, q.size, 0, TAU);
      ctx.fill();
    }
    ctx.restore();
  }
  clear() { for (const q of this.p) q.on = false; }
}

/* ---------------------------------------------------------------------
   Sequenced effect: runs through named phases with exact durations.
   --------------------------------------------------------------------- */
class Sequence {
  constructor(phases) { this.phases = phases; this.total = phases.reduce((s, p) => s + p[1], 0); this.t0 = 0; this.active = false; }
  start(now) { this.t0 = now; this.active = true; }
  cancel() { this.active = false; }
  /* Returns { name, t (0..1 in phase), elapsed, done }. */
  at(now) {
    if (!this.active) return null;
    let el = now - this.t0;
    if (el >= this.total) { this.active = false; return { name: "done", t: 1, elapsed: el, done: true }; }
    for (let i = 0; i < this.phases.length; i++) {
      const d = this.phases[i][1];
      if (el < d) return { name: this.phases[i][0], t: el / d, elapsed: el, done: false };
      el -= d;
    }
    return { name: "done", t: 1, elapsed: el, done: true };
  }
}

/* ---------------------------------------------------------------------
   Burst effect (Hollow Purple impact and SNAP explosion share this).
   --------------------------------------------------------------------- */
const BURST_PALETTES = {
  purple: { ring: [190, 120, 255], core: "rgba(230,200,255,", spark: ["#d8aaff", "#8fdcff", "#b56bff"] },
  fire: { ring: [255, 170, 60], core: "rgba(255,230,120,", spark: ["#ffd35a", "#ff7a1a", "#ff4a1a"] }
};

export class BurstEffect {
  constructor(palette, durationMs, maxShake) {
    this.pal = BURST_PALETTES[palette];
    this.seq = new Sequence([["burst", durationMs]]);
    this.dur = durationMs;
    this.maxShake = maxShake;
    this.spawned = false;
    this.x = 0; this.y = 0;
  }
  start(x, y, now) { this.x = x; this.y = y; this.spawned = false; this.seq.start(now); this.t0 = now; }
  get active() { return this.seq.active; }
  cancel() { this.seq.cancel(); }
  /* Draws the burst and returns the screen-shake amplitude for this frame. */
  draw(ctx, pool, now, minDim) {
    const s = this.seq.at(now);
    if (!s || s.done) return 0;
    const t = s.t;
    if (!this.spawned) {
      this.spawned = true;
      for (let i = 0; i < 46; i++) {
        const a = Math.random() * TAU, sp = 1.2 + Math.random() * 4.2;
        pool.spawn(this.x, this.y, Math.cos(a) * sp, Math.sin(a) * sp,
          0.6 + Math.random() * 0.7, 1.2 + Math.random() * 2.6,
          this.pal.spark[i % this.pal.spark.length]);
      }
    }
    const r0 = minDim * 0.05, rMax = minDim * 0.9;
    // Flash: short and bounded, never a full-screen wash.
    const flash = clamp(1 - t * 3, 0, 1) * 0.35;
    if (flash > 0.01) {
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.globalAlpha = flash;
      const g = ctx.createRadialGradient(this.x, this.y, 0, this.x, this.y, rMax * 0.6);
      g.addColorStop(0, this.pal.core + "1)");
      g.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(this.x, this.y, rMax * 0.6, 0, TAU);
      ctx.fill();
      ctx.restore();
    }
    // Two expanding shockwave rings.
    const rings = [[t, 1], [clamp(t - 0.12, 0, 1), 0.6]];
    for (const [rt, a] of rings) {
      if (rt <= 0) continue;
      const r = r0 + (rMax - r0) * easeOut(rt);
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.strokeStyle = `rgba(${this.pal.ring[0]},${this.pal.ring[1]},${this.pal.ring[2]},${(1 - rt) * 0.7 * a})`;
      ctx.lineWidth = Math.max(1.5, 10 * (1 - rt));
      ctx.beginPath();
      ctx.arc(this.x, this.y, r, 0, TAU);
      ctx.stroke();
      ctx.restore();
    }
    // Heat-distortion shimmer for the fire palette: thin wavy lines near the centre.
    if (this.pal === BURST_PALETTES.fire && t < 0.8) {
      ctx.save();
      ctx.globalAlpha = 0.12 * (1 - t / 0.8);
      ctx.strokeStyle = "#ffe0a0";
      ctx.lineWidth = 1;
      for (let k = 0; k < 6; k++) {
        const y = this.y - minDim * 0.35 + k * minDim * 0.14;
        ctx.beginPath();
        for (let x = 0; x <= 40; x++) {
          const px = this.x - minDim * 0.5 + x * minDim / 40;
          const py = y + Math.sin(x * 0.7 + now * 0.02 + k) * 4;
          if (x === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.restore();
    }
    return this.maxShake * (1 - t);
  }
}

function easeOut(t) { return 1 - Math.pow(1 - clamp(t, 0, 1), 3); }

/* ---------------------------------------------------------------------
   Flame fireball for SNAP stages 1 and 3.
   --------------------------------------------------------------------- */
export function drawFireball(ctx, pool, x, y, r, now, level, dirX, dirY) {
  if (level < 0.01) return;
  const flick = 1 + 0.07 * Math.sin(now * 0.02) + 0.04 * Math.sin(now * 0.037 + 1.3);
  const R = r * flick;
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.globalAlpha = level * 0.85;
  const g = ctx.createRadialGradient(x, y, 0, x, y, R * 2.2);
  g.addColorStop(0, "rgba(255,250,200,0.95)");
  g.addColorStop(0.25, "rgba(255,190,40,0.7)");
  g.addColorStop(0.6, "rgba(255,90,20,0.35)");
  g.addColorStop(1, "rgba(180,20,0,0)");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, R * 2.2, 0, TAU);
  ctx.fill();
  ctx.globalAlpha = level;
  ctx.fillStyle = "rgba(255,245,190,0.9)";
  ctx.beginPath();
  ctx.arc(x, y, R * 0.45, 0, TAU);
  ctx.fill();
  ctx.restore();
  // Flames drift away from the fireball, opposite the launch direction when given.
  if (Math.random() < 0.6 * level) {
    const back = dirX || dirY ? -1 : 0;
    const vx = (Math.random() - 0.5) * 0.7 + back * dirX * 0.8;
    const vy = -(0.6 + Math.random() * 1.1) + back * dirY * 0.8;
    pool.spawn(x + (Math.random() - 0.5) * R, y + (Math.random() - 0.5) * R * 0.5, vx, vy,
      0.35 + Math.random() * 0.35, 1.4 + Math.random() * 2.4,
      Math.random() < 0.5 ? "#ffd35a" : "#ff7a1a");
  }
}

/* Yellow-orange palm glow for SNAP stage 2. alpha = envelope over the exact 2 s. */
export function drawPalmGlow(ctx, x, y, r, progress) {
  const alpha = smooth(progress / 0.15) * smooth((1 - progress) / 0.15) * 0.75;
  if (alpha < 0.01) return;
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.globalAlpha = alpha;
  const g = ctx.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, "rgba(255,230,120,0.9)");
  g.addColorStop(0.45, "rgba(255,150,40,0.5)");
  g.addColorStop(1, "rgba(255,80,0,0)");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, TAU);
  ctx.fill();
  ctx.restore();
}

/* Purple energy ball for the Hollow Purple projectile (simplified core + rings). */
export function drawPurpleBall(ctx, x, y, r, now, level) {
  if (level < 0.01) return;
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.globalAlpha = level * 0.9;
  const g = ctx.createRadialGradient(x, y, 0, x, y, r * 2.8);
  g.addColorStop(0, "#ffffff");
  g.addColorStop(0.2, "#b56bff");
  g.addColorStop(0.55, "#4b12c2");
  g.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r * 2.8, 0, TAU);
  ctx.fill();
  ctx.translate(x, y);
  for (let i = 0; i < 3; i++) {
    ctx.save();
    ctx.rotate(now * 0.0008 * (i % 2 ? -1 : 1) + i);
    ctx.strokeStyle = i === 1 ? "#8fdcff" : "#b56bff";
    ctx.lineWidth = 1.4;
    ctx.globalAlpha = level * 0.7;
    ctx.beginPath();
    ctx.ellipse(0, 0, r * (1.4 + i * 0.3), r * (0.5 + i * 0.12), 0, 0, TAU);
    ctx.stroke();
    ctx.restore();
  }
  ctx.restore();
}

/* ---------------------------------------------------------------------
   DOMAIN EXPANSION — INFINITY VOID visual sequence.
   The camera stays visible under a veil that never fully covers it.
   --------------------------------------------------------------------- */
const DOMAIN_PHASES = [
  ["distort", 600], ["void", 1200], ["rings", 2000], ["atmosphere", 1500], ["composition", 1000], ["recover", 700]
];
const STAR_COUNT = 90;
const STARS = new Float32Array(STAR_COUNT * 2);
{
  // Fixed starfield: deterministic, so the sky does not shimmer between runs.
  let s = 12345;
  const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  for (let i = 0; i < STAR_COUNT; i++) { STARS[2 * i] = rnd(); STARS[2 * i + 1] = rnd(); }
}

export class DomainEffect {
  constructor() { this.seq = new Sequence(DOMAIN_PHASES); this.lastPhase = ""; }
  start(now) { this.seq.start(now); this.lastPhase = ""; }
  cancel() { this.seq.cancel(); }
  get active() { return this.seq.active; }
  /* Draws the sequence over the whole canvas. Returns { shake, phase }. */
  draw(ctx, pool, now, w, h, minDim) {
    const s = this.seq.at(now);
    if (!s || s.done) return { shake: 0, phase: s ? s.name : "idle" };
    const t = s.t, name = s.name;
    const cx = w / 2, cy = h / 2;
    const maxR = Math.hypot(w, h) * 0.6;
    let veil = 0, shake = 0;

    if (name === "distort") {
      veil = 0.15 * smooth(t);
      shake = 4 * (1 - t) + 1;
      ctx.save();
      ctx.globalAlpha = 0.25 * (1 - t);
      ctx.strokeStyle = "#b8a8ff";
      ctx.lineWidth = 1;
      for (let k = 0; k < 18; k++) {
        const y = (k / 18) * h;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y + Math.sin(now * 0.03 + k) * 10 * (1 - t));
        ctx.stroke();
      }
      ctx.restore();
    } else if (name === "void") {
      veil = 0.15 + 0.55 * smooth(t);
      shake = 2 * (1 - t);
    } else if (name === "rings") {
      veil = 0.7;
      shake = 1.5;
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      for (let k = 0; k < 5; k++) {
        const rt = clamp(t * 1.4 - k * 0.14, 0, 1);
        if (rt <= 0) continue;
        const r = minDim * 0.08 + maxR * 0.55 * easeOut(rt);
        const alpha = (1 - rt) * 0.55;
        ctx.strokeStyle = k % 2 ? `rgba(120,190,255,${alpha})` : `rgba(170,110,255,${alpha})`;
        ctx.lineWidth = 2.2 - k * 0.25;
        ctx.beginPath();
        ctx.ellipse(cx, cy, r, r * 0.55, now * 0.0002 * (k % 2 ? -1 : 1), 0, TAU);
        ctx.stroke();
      }
      ctx.restore();
    } else if (name === "atmosphere") {
      veil = 0.7;
      shake = 0.8;
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      for (let i = 0; i < STAR_COUNT; i++) {
        const tw = 0.4 + 0.6 * Math.abs(Math.sin(now * 0.003 + i));
        ctx.globalAlpha = 0.45 * tw * smooth(t * 3);
        ctx.fillStyle = i % 3 ? "#cfd8ff" : "#c9a6ff";
        ctx.beginPath();
        ctx.arc(STARS[2 * i] * w, STARS[2 * i + 1] * h, 1.1, 0, TAU);
        ctx.fill();
      }
      ctx.restore();
      if (Math.random() < 0.5) {
        pool.spawn(Math.random() * w, h + 5, (Math.random() - 0.5) * 0.4, -(0.4 + Math.random() * 0.7),
          1.6 + Math.random() * 1.2, 1.2 + Math.random() * 2, Math.random() < 0.5 ? "#8fdcff" : "#b56bff");
      }
    } else if (name === "composition") {
      veil = 0.6;
      shake = 0.4;
      const pulse = 0.5 + 0.5 * Math.sin(now * 0.006);
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.translate(cx, cy);
      ctx.globalAlpha = 0.4 * smooth(t * 2) * (0.7 + 0.3 * pulse);
      for (let i = 0; i < 3; i++) {
        ctx.rotate(now * 0.0004 * (i % 2 ? -1 : 1));
        ctx.strokeStyle = i === 1 ? "#8fdcff" : "#b56bff";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.ellipse(0, 0, minDim * (0.24 + i * 0.09), minDim * (0.13 + i * 0.05), 0, 0, TAU);
        ctx.stroke();
      }
      ctx.restore();
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, minDim * 0.22);
      g.addColorStop(0, "rgba(255,255,255,0.5)");
      g.addColorStop(0.4, "rgba(180,120,255,0.25)");
      g.addColorStop(1, "rgba(0,0,0,0)");
      ctx.globalAlpha = smooth(t * 2) * 0.8;
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(cx, cy, minDim * 0.22, 0, TAU);
      ctx.fill();
      ctx.restore();
    } else if (name === "recover") {
      veil = 0.6 * (1 - smooth(t));
      shake = 0;
    }

    if (veil > 0.005) {
      ctx.save();
      const g = ctx.createRadialGradient(cx, cy, minDim * 0.1, cx, cy, Math.max(w, h) * 0.75);
      g.addColorStop(0, `rgba(12,6,34,${veil * 0.6})`);
      g.addColorStop(0.6, `rgba(20,8,48,${veil * 0.85})`);
      g.addColorStop(1, `rgba(4,2,14,${veil})`);
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
    }
    return { shake, phase: name };
  }
}

/* ---------------------------------------------------------------------
   Voice listener for "Domain Expansion: Infinity Void".
   Uses the browser's SpeechRecognition where available. The browser asks
   for microphone permission only when start() is called from a user tap.
   --------------------------------------------------------------------- */
export class VoiceListener {
  constructor(onMatch, onStatus) {
    this.onMatch = onMatch;
    this.onStatus = onStatus;
    this.rec = null;
    this.active = false;
    this.restarts = 0;
  }
  static supported() {
    return typeof window !== "undefined" && !!(window.SpeechRecognition || window.webkitSpeechRecognition);
  }
  start() {
    if (this.active) return true;
    if (!VoiceListener.supported()) { this.onStatus("unsupported"); return false; }
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    let rec;
    try { rec = new SR(); } catch (err) { this.onStatus("unsupported"); return false; }
    rec.continuous = true;
    rec.interimResults = false;
    rec.lang = "en-US";
    rec.onresult = e => {
      this.restarts = 0;
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const alt = e.results[i][0];
        if (alt && matchesDomainPhrase(alt.transcript)) this.onMatch();
      }
    };
    rec.onerror = e => {
      if (e.error === "not-allowed" || e.error === "service-not-allowed") {
        this.active = false;
        this.onStatus("denied");
      } else if (e.error !== "no-speech" && e.error !== "aborted") {
        this.onStatus("error");
      }
    };
    rec.onend = () => {
      if (!this.active) return;
      if (this.restarts < 5) {
        this.restarts++;
        setTimeout(() => { if (this.active) { try { rec.start(); } catch (err) { /* already started */ } } }, 400);
      } else {
        this.active = false;
        this.onStatus("stopped");
      }
    };
    this.rec = rec;
    this.active = true;
    try {
      rec.start();
      this.onStatus("listening");
      return true;
    } catch (err) {
      this.active = false;
      this.onStatus("error");
      return false;
    }
  }
  stop() {
    const was = this.active;
    this.active = false;
    try { if (this.rec) this.rec.stop(); } catch (err) { /* ignore */ }
    this.rec = null;
    if (was) this.onStatus("off");
  }
}
