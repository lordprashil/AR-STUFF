// Node test harness for the LORD CURSED ENERGY V3 pure gesture engine.
// The engine block is extracted verbatim from app.js, so these tests exercise the shipped code.
// The hand model is synthetic: it validates the classifier's logic and its invariance to
// scale, position, rotation, tilt, handedness and landmark noise. It does NOT prove accuracy
// on real camera footage; that requires the manual checklist.

import fs from "fs";
import os from "os";
import path from "path";

// Usage: node engine.test.mjs [path/to/app.js]
const APP = path.resolve(process.argv[2] ?? "app.js");
const OUT = path.join(os.tmpdir(), `lcev3-engine-${process.pid}.mjs`);
const src = fs.readFileSync(APP, "utf8");
const a = src.indexOf("// ==== BEGIN PURE ENGINE");
const b = src.indexOf("// ==== END PURE ENGINE ====");
if (a < 0 || b < 0) throw new Error("engine markers not found in app.js");
fs.writeFileSync(OUT, src.slice(a, b) +
  "\nexport { CONFIG, G, GNAME, createFeatures, analyzeHand, classifyPose, PoseStabilizer, buildPixels, createPixelBuffer, isPlausibleHand, palmCentreP, isHorizontalPalm, secondHandZone, ChargeMeter, pinchRatio, forwardTilt, isCrossedFingers };\n");
const E = await import(OUT);
const { G, GNAME, CONFIG } = E;
const CURLED = 240, PARTIAL = 100;
const CURLED_ARR = () => [CURLED, CURLED, CURLED, CURLED];

const VW = 640, VH = 480;

/* ---------------- synthetic hand model (3D, hand-size units) ---------------- */
const add = (p, q) => [p[0] + q[0], p[1] + q[1], p[2] + q[2]];
const scl = (p, s) => [p[0] * s, p[1] * s, p[2] * s];
const nrm = p => { const l = Math.hypot(p[0], p[1], p[2]); return [p[0] / l, p[1] / l, p[2] / l]; };
const TOCAM = [0, 0, -1];
const rad = d => d * Math.PI / 180;
// Bend a direction toward the camera by beta degrees (directions lie in the image plane).
// Rotate v by beta toward the camera axis, in the plane spanned by v and TOCAM (orthonormal rotation).
const bend = (v, beta) => {
  const d = v[0] * TOCAM[0] + v[1] * TOCAM[1] + v[2] * TOCAM[2];
  const w = nrm(add(TOCAM, scl(v, -d)));   // unit vector perpendicular to v, in plane(v, TOCAM)
  return add(scl(v, Math.cos(rad(beta))), scl(w, Math.sin(rad(beta))));
};

function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }

/*
   o.curls   [index, middle, ring, pinky] total flexion in degrees (0 = straight, ~CURLED = curled)
   o.thumbCurl  thumb flexion in degrees
   o.splay   [index, middle, ring, pinky] in-plane splay angle, degrees (+ = outward)
   o.side    +1 right hand, -1 left hand
   o.S       hand scale in pixels (wrist to middle MCP)
   o.cx,o.cy wrist position in pixels
   o.roll    in-plane rotation, degrees
   o.tilt    rotation about the lateral axis, degrees (90 = palm edge-on to camera)
   o.noise   landmark jitter, in hand-size units
   o.seed    noise seed
*/
function buildHand(o) {
  const side = o.side ?? 1;
  const S = o.S ?? 150, cx = o.cx ?? 320, cy = o.cy ?? 240;
  const up = [0, -1, 0], lat = [side, 0, 0];
  const splay = o.splay ?? [0, 0, 0, 0];
  const curls = o.curls;
  const mcpBase = [[0.85, 0.22], [0.95, 0.08], [0.90, -0.08], [0.78, -0.24]];
  const L = [0.42, 0.26, 0.20];
  const lm = new Array(21);
  lm[0] = [0, 0, 0];

  // Thumb: CMC(1), MCP(2), IP(3), tip(4)
  const tMcp = add(scl(up, 0.25), scl(lat, 0.45));
  const tDir0 = nrm(add(scl(lat, 0.85), scl(up, 0.55)));
  const tCmc = add(scl(up, 0.12), scl(lat, 0.2));
  const tA = bend(tDir0, 0.3 * (o.thumbCurl ?? 0));
  const tIp = add(tMcp, scl(tA, 0.33));
  const tB = bend(tA, 0.7 * (o.thumbCurl ?? 0));
  lm[1] = tCmc;
  lm[2] = tMcp;
  lm[3] = tIp;
  lm[4] = add(tIp, scl(tB, 0.28));

  for (let k = 0; k < 4; k++) {
    const mcp = add(scl(up, mcpBase[k][0]), scl(lat, mcpBase[k][1]));
    const dir0 = nrm(add(scl(up, Math.cos(rad(splay[k]))), scl(lat, Math.sin(rad(splay[k])))));
    const c = curls[k];
    const dA = bend(dir0, 0.3 * c);
    const pip = add(mcp, scl(dA, L[0]));
    const dB = bend(dA, 0.45 * c);
    const dip = add(pip, scl(dB, L[1]));
    const dC = bend(dB, 0.25 * c);
    const tip = add(dip, scl(dC, L[2]));
    const base = 5 + 4 * k;
    lm[base] = mcp;
    lm[base + 1] = pip;
    lm[base + 2] = dip;
    lm[base + 3] = tip;
  }

  const r = rng(o.seed ?? 1);
  const tilt = rad(o.tilt ?? 0), roll = rad(o.roll ?? 0);
  const noise = o.noise ?? 0;
  const out = new Array(21);
  for (let i = 0; i < 21; i++) {
    let [x, y, z] = lm[i];
    // Tilt about the lateral (X) axis.
    const y1 = y * Math.cos(tilt) - z * Math.sin(tilt);
    const z1 = y * Math.sin(tilt) + z * Math.cos(tilt);
    // Roll about the viewing (Z) axis.
    const x2 = x * Math.cos(roll) - y1 * Math.sin(roll);
    const y2 = x * Math.sin(roll) + y1 * Math.cos(roll);
    let X = cx + x2 * S, Y = cy + y2 * S, Z = z1 * S;
    if (noise > 0) {
      X += gauss(r) * noise * S;
      Y += gauss(r) * noise * S;
      Z += gauss(r) * noise * S;
    }
    out[i] = { x: X / VW, y: Y / VH, z: Z / VW };
  }
  return out;
}

/* ---------------- classification helpers ---------------- */
function classify(lm, mode = "gojo") {
  const P = E.createPixelBuffer();
  E.buildPixels(lm, VW, VH, P);
  if (!E.isPlausibleHand(lm, P)) return { raw: -1, conf: 0, reason: "implausible", F: null };
  const F = E.createFeatures();
  E.analyzeHand(P, F);
  const out = { raw: 0, conf: 0, reason: "" };
  E.classifyPose(F, mode, out);
  return { raw: out.raw, conf: out.conf, reason: out.reason, F };
}

const failures = [];
let passes = 0;
function expectRaw(label, lm, want, mode = "gojo") {
  const r = classify(lm, mode);
  if (r.raw === want) { passes++; return true; }
  failures.push({ label, want: GNAME[want] ?? want, got: GNAME[r.raw] ?? r.raw, reason: r.reason, F: r.F ? summarize(r.F) : null });
  return false;
}
function summarize(F) {
  return {
    scores: Array.from(F.scores).map(v => +v.toFixed(2)),
    states: Array.from(F.states),
    thumb: +F.thumb.toFixed(2),
    spread: +F.spread.toFixed(2),
    facing: +F.facing.toFixed(2),
    gap: +F.gap.toFixed(2)
  };
}

/* ---------------- 1. Canonical poses (gojo) ---------------- */
const CANON = {
  blue: { curls: [0, CURLED, CURLED, CURLED], thumbCurl: CURLED, want: G.BLUE },
  red: { curls: [CURLED, 0, CURLED, CURLED], thumbCurl: CURLED, want: G.RED },
  purple: { curls: [0, 0, CURLED, CURLED], thumbCurl: CURLED, want: G.PURPLE },
  fist: { curls: [CURLED, CURLED, CURLED, CURLED], thumbCurl: CURLED, want: G.FIST },
  openPalm: { curls: [0, 0, 0, 0], thumbCurl: 0, want: G.OPEN }
};

console.log("\n== 1. Canonical gesture poses (Gojo mode) ==");
for (const [name, p] of Object.entries(CANON)) {
  expectRaw(`canon:${name}`, buildHand({ curls: p.curls, thumbCurl: p.thumbCurl }), p.want);
}

// Index and middle apart (not joined) is RED, reached from Blue by lifting the middle finger. Never PURPLE.
expectRaw("index-middle-apart -> red", buildHand({ curls: [0, 0, CURLED, CURLED], splay: [25, 0, 0, 0], thumbCurl: CURLED }), G.RED);
// Joined but with a visible splay gap of zero must still be purple.
expectRaw("purple-joined-tight", buildHand({ curls: [0, 0, CURLED, CURLED], thumbCurl: CURLED }), G.PURPLE);

/* ---------------- 2. Exhaustive finger-combination test ---------------- */
// 16 extension combinations x 2 thumb states. Expected raw result is fixed by the rule table.
console.log("== 2. Exhaustive finger combinations (both modes) ==");
for (let mask = 0; mask < 16; mask++) {
  for (const thumbExt of [true, false]) {
    const curls = [0, 1, 2, 3].map(k => (mask >> k) & 1 ? 0 : CURLED);
    const thumbCurl = thumbExt ? 0 : CURLED;
    const ext = [0, 1, 2, 3].filter(k => (mask >> k) & 1);
    const lm = buildHand({ curls, thumbCurl });

    // Gojo expectations
    let wantGojo = G.NONE;
    if (mask === 0) wantGojo = G.FIST;
    else if (mask === 15) wantGojo = G.OPEN;
    else if (mask === 1) wantGojo = G.BLUE;          // index only
    else if (mask === 2) wantGojo = G.RED;           // middle only
    else if (mask === 3) wantGojo = G.PURPLE;        // index+middle joined (aligned synthetic fingers)
    expectRaw(`gojo mask=${mask.toString(2).padStart(4, "0")} thumb=${thumbExt}`, lm, wantGojo, "gojo");

    // Shuriken expectations: ONLY open palm with thumb. Single finger must never fire.
    let wantShur = G.NONE;                       // shuriken mode: fists, blue, red, purple never fire
    if (mask === 15 && thumbExt) wantShur = G.SHURIKEN;
    expectRaw(`shuriken mask=${mask.toString(2).padStart(4, "0")} thumb=${thumbExt}`, lm, wantShur, "shuriken");
  }
}

/* ---------------- 3. Partial curls must be ambiguous (NONE) ---------------- */
console.log("== 3. Partial curls (ambiguous -> NONE) ==");
const partials = [
  ["index-partial", [PARTIAL, CURLED, CURLED, CURLED]],
  ["middle-partial", [CURLED, PARTIAL, CURLED, CURLED]],
  ["ring-partial", [0, 0, PARTIAL, CURLED]],
  ["pinky-partial-rest-open", [0, 0, 0, PARTIAL]],
  ["all-partial", [PARTIAL, PARTIAL, PARTIAL, PARTIAL]]
];
for (const [label, curls] of partials) {
  const r = classify(buildHand({ curls, thumbCurl: CURLED }));
  if (r.raw === G.NONE) passes++;
  else failures.push({ label: `partial:${label}`, want: "none", got: GNAME[r.raw], reason: r.reason, F: summarize(r.F) });
}

/* ---------------- 4. Robustness sweeps ---------------- */
console.log("== 4. Robustness: scale, position, roll, handedness, noise ==");
const SWEEP_POSES = [
  { name: "blue", curls: [0, CURLED, CURLED, CURLED], thumbCurl: CURLED, want: G.BLUE, mode: "gojo" },
  { name: "red", curls: [CURLED, 0, CURLED, CURLED], thumbCurl: CURLED, want: G.RED, mode: "gojo" },
  { name: "purple", curls: [0, 0, CURLED, CURLED], thumbCurl: CURLED, want: G.PURPLE, mode: "gojo" },
  { name: "fist", curls: [CURLED, CURLED, CURLED, CURLED], thumbCurl: CURLED, want: G.FIST, mode: "gojo" },
  { name: "openPalm", curls: [0, 0, 0, 0], thumbCurl: 0, want: G.OPEN, mode: "gojo" },
  { name: "shuriken", curls: [0, 0, 0, 0], thumbCurl: 0, want: G.SHURIKEN, mode: "shuriken" }
];
const sweepVariants = [];
for (const S of [70, 110, 160, 240]) sweepVariants.push({ S });
for (const [cx, cy] of [[120, 200], [320, 300], [520, 380]]) sweepVariants.push({ cx, cy });
for (let roll = 0; roll < 360; roll += 30) sweepVariants.push({ roll });
sweepVariants.push({ side: -1 });
sweepVariants.push({ noise: 0.01, seed: 7 }, { noise: 0.02, seed: 9 }, { noise: 0.03, seed: 11 });
sweepVariants.push({ tilt: 25 }, { tilt: 40 });

let sweepTotal = 0, sweepOk = 0;
for (const pose of SWEEP_POSES) {
  for (const v of sweepVariants) {
    sweepTotal++;
    const lm = buildHand({ curls: pose.curls, thumbCurl: pose.thumbCurl, ...v });
    const r = classify(lm, pose.mode);
    if (r.raw === pose.want) { sweepOk++; passes++; }
    else failures.push({ label: `sweep:${pose.name} ${JSON.stringify(v)}`, want: GNAME[pose.want], got: GNAME[r.raw], reason: r.reason, F: r.F ? summarize(r.F) : null });
  }
}
console.log(`   sweep: ${sweepOk}/${sweepTotal} variants correct`);

// Edge-on palm (tilt 75-90) must reject open-palm and shuriken, never activate them.
for (const tilt of [75, 85, 90]) {
  for (const pose of [SWEEP_POSES[4], SWEEP_POSES[5]]) {
    const lm = buildHand({ curls: pose.curls, thumbCurl: pose.thumbCurl, tilt });
    const r = classify(lm, pose.mode);
    if (r.raw === G.NONE) passes++;
    else failures.push({ label: `edge-on tilt=${tilt} ${pose.name}`, want: "none", got: GNAME[r.raw], reason: r.reason, F: summarize(r.F) });
  }
}

/* ---------------- 5. Temporal stabilizer ---------------- */
console.log("== 5. Stabilizer behaviour ==");
const stabFailures = [];
function feed(st, seq) {
  const events = [];
  for (const raw of seq) {
    const prev = st.stable;
    st.push(raw, raw === G.NONE ? 1 : 0.9);
    if (st.changed) events.push(`${GNAME[prev]}->${GNAME[st.stable]}@${st.viaFast ? "fast" : "win"}`);
  }
  return events;
}
{
  // 5a: steady BLUE activates on the fast path after fastStreak frames.
  const st = new E.PoseStabilizer();
  const seq = Array(10).fill(G.BLUE);
  const ev = feed(st, seq);
  const expectFrames = CONFIG.fastStreak;
  if (ev.length === 1 && ev[0].startsWith("none->blue@fast")) passes++;
  else stabFailures.push(`5a steady blue: events=${JSON.stringify(ev)}`);
  console.log(`   activation latency for steady BLUE: ${expectFrames} frames (fastStreak)`);
}
{
  // 5b: one-frame dropout during an active BLUE must not change the stable pose.
  const st = new E.PoseStabilizer();
  feed(st, Array(6).fill(G.BLUE));
  const ev = feed(st, [G.NONE, G.BLUE, G.BLUE, G.BLUE]);
  if (ev.length === 0 && st.stable === G.BLUE) passes++;
  else stabFailures.push(`5b one-frame dropout: events=${JSON.stringify(ev)} stable=${GNAME[st.stable]}`);
}
{
  // 5c: two-frame ambiguous gap during an active gesture must not release it.
  const st = new E.PoseStabilizer();
  feed(st, Array(6).fill(G.FIST));
  const ev = feed(st, [G.NONE, G.NONE]);
  if (ev.length === 0 && st.stable === G.FIST) passes++;
  else stabFailures.push(`5c two-frame gap: events=${JSON.stringify(ev)} stable=${GNAME[st.stable]}`);
}
{
  // 5d: alternating BLUE/RED must not activate either (no flicker switching).
  const st = new E.PoseStabilizer();
  const seq = [];
  for (let i = 0; i < 20; i++) seq.push(i % 2 ? G.RED : G.BLUE);
  const ev = feed(st, seq);
  if (ev.length === 0) passes++;
  else stabFailures.push(`5d alternation flickered: ${JSON.stringify(ev)}`);
}
{
  // 5e: fist held then open palm activates OPEN via fast path with no release gap.
  const st = new E.PoseStabilizer();
  feed(st, Array(10).fill(G.FIST));
  const ev = feed(st, [G.OPEN, G.OPEN, G.OPEN]);
  if (ev.length === 1 && ev[0].startsWith("fist->openPalm@fast")) passes++;
  else stabFailures.push(`5e fist->open: events=${JSON.stringify(ev)}`);
}
{
  // 5f: a real switch between techniques requires a confirmed new pose (no instant jump on one frame).
  const st = new E.PoseStabilizer();
  feed(st, Array(6).fill(G.BLUE));
  const ev = feed(st, [G.RED]);
  if (ev.length === 0 && st.stable === G.BLUE) passes++;
  else stabFailures.push(`5f single-frame challenger switched: ${JSON.stringify(ev)}`);
}
{
  // 5g: a sustained 2-frame gap plus new pose still activates from window logic within enterCount frames.
  const st = new E.PoseStabilizer();
  const ev = feed(st, Array(CONFIG.enterCount + 2).fill(G.PURPLE));
  if (ev.length === 1 && ev[0].startsWith("none->purple")) passes++;
  else stabFailures.push(`5g purple activation: ${JSON.stringify(ev)}`);
}
{
  // 5h: sustained NONE releases an active pose after releaseCount frames.
  const st = new E.PoseStabilizer();
  feed(st, Array(6).fill(G.BLUE));
  const ev = feed(st, Array(8).fill(G.NONE));
  if (ev.some(e => e.startsWith("blue->none")) && st.stable === G.NONE) passes++;
  else stabFailures.push(`5h release: ${JSON.stringify(ev)}`);
}
failures.push(...stabFailures.map(m => ({ label: m, want: "-", got: "-", reason: "", F: null })));

/* ---------------- 6. Blue -> Red -> Blue flow (stabilizer over real synthetic frames) ---------------- */
console.log("== 6. Blue / Red combined flow ==");
{
  const frames = [];
  const blueLm = () => buildHand({ curls: [0, CURLED, CURLED, CURLED], thumbCurl: CURLED });
  const transitionLm = () => buildHand({ curls: [0, PARTIAL, CURLED, CURLED], thumbCurl: CURLED });
  const redLm = () => buildHand({ curls: [0, 0, CURLED, CURLED], splay: [25, 0, 0, 0], thumbCurl: CURLED });
  const st = new E.PoseStabilizer();
  const seen = [];
  const run = (n, mk) => { for (let i = 0; i < n; i++) { const r = classify(mk()); st.push(r.raw, r.conf); if (st.changed) seen.push(GNAME[st.stable]); } };
  run(8, blueLm);
  if (st.stable === G.BLUE) passes++; else failures.push({ label: "flow: index lifted -> blue", want: "blue", got: GNAME[st.stable], reason: "", F: null });
  run(3, transitionLm);
  run(8, redLm);
  if (st.stable === G.RED) passes++; else failures.push({ label: "flow: middle lifted while index up -> red", want: "red", got: GNAME[st.stable], reason: "", F: null });
  run(8, blueLm);
  if (st.stable === G.BLUE) passes++; else failures.push({ label: "flow: middle released -> blue", want: "blue", got: GNAME[st.stable], reason: "", F: null });
  console.log("   transitions observed:", seen.join(" > "));
}

/* ---------------- 7. Shuriken: horizontal palm, second-hand zone, 7-second charge ---------------- */
console.log("== 7. Shuriken two-hand charging ==");
function palmOf(lm) { const P = E.createPixelBuffer(); E.buildPixels(lm, VW, VH, P); return P; }
for (const [roll, want] of [[0, false], [90, true], [75, true], [30, false]]) {
  const P = palmOf(buildHand({ curls: [0, 0, 0, 0], thumbCurl: 0, roll }));
  if (E.isHorizontalPalm(P) === want) passes++;
  else failures.push({ label: `horizontal roll=${roll}`, want: String(want), got: String(!want), reason: "", F: null });
}
const A = { curls: [0, 0, 0, 0], thumbCurl: 0, S: 120, cx: 320, cy: 380, roll: 90 };
const zoneCases = [
  ["second above", { ...A, cy: 152 }, 1],
  ["second below", { ...A, cy: 200, S: 120, cx: 320 }, 2],
  ["second far to side", { ...A, cx: 320, cy: 152 }, 1]
];
{
  const pa = palmOf(buildHand({ ...A }));
  const hpx = 120;
  const above = palmOf(buildHand({ curls: CURLED_ARR(), thumbCurl: CURLED, S: 120, cx: 320, cy: 152 }));
  // Below case: first palm sits higher in frame so the second hand fits below it.
  const paLow = palmOf(buildHand({ ...A, cy: 150 }));
  const below = palmOf(buildHand({ curls: CURLED_ARR(), thumbCurl: CURLED, S: 120, cx: 320, cy: 378 }));
  const side = palmOf(buildHand({ curls: CURLED_ARR(), thumbCurl: CURLED, S: 120, cx: 620, cy: 152 }));
  const z = (p, q) => E.secondHandZone(p, q, hpx);
  const checks = [["above", z(pa, above), 1], ["below", z(paLow, below), 2], ["side (no zone)", z(pa, side), 0]];
  for (const [label, got, want] of checks) {
    if (got === want) passes++;
    else failures.push({ label: `zone ${label}`, want: String(want), got: String(got), reason: "", F: null });
  }
}

// ChargeMeter: exact 7 s of in-zone time after the settle period, dim-to-moderate mapping, interruption.
{
  const m = new E.ChargeMeter();
  let t = 1000;
  m.update(t, true);
  // settle 200 ms, then 7 s of charging
  for (let i = 0; i < 175 + 5; i++) { t += 40; m.update(t, true); }   // 7.2 s in zone (200 ms settle + 7.0 s)
  if (Math.abs(m.progress - 1) < 0.02) passes++;
  else failures.push({ label: "charge reaches full at 7 s (+settle)", want: "~1", got: m.progress.toFixed(3), reason: "", F: null });

  const m2 = new E.ChargeMeter();
  let t2 = 0;
  m2.update(t2, true);
  for (let i = 0; i < 88; i++) { t2 += 40; m2.update(t2, true); } // ~3.5 s
  if (Math.abs(m2.progress - 0.5) < 0.04) passes++;
  else failures.push({ label: "charge half at 3.5 s", want: "~0.5", got: m2.progress.toFixed(3), reason: "", F: null });

  // interruption: hold during grace, then decay
  const p0 = m2.progress;
  let t3 = t2;
  for (let i = 0; i < 20; i++) { t3 += 40; m2.update(t3, false); } // 0.8 s out: inside grace
  if (Math.abs(m2.progress - p0) < 1e-9) passes++;
  else failures.push({ label: "interruption holds progress inside grace", want: p0.toFixed(3), got: m2.progress.toFixed(3), reason: "", F: null });
  for (let i = 0; i < 100; i++) { t3 += 40; m2.update(t3, false); } // 4 s out: past grace, decays
  if (m2.progress < p0 - 0.1) passes++;
  else failures.push({ label: "interruption decays after grace", want: "< " + (p0 - 0.1).toFixed(2), got: m2.progress.toFixed(3), reason: "", F: null });
  // re-entry resumes from the held value (no reset)
  const m3 = new E.ChargeMeter();
  let t4 = 0;
  m3.update(t4, true);
  for (let i = 0; i < 88; i++) { t4 += 40; m3.update(t4, true); }
  const before = m3.progress;
  for (let i = 0; i < 10; i++) { t4 += 40; m3.update(t4, false); }
  for (let i = 0; i < 10; i++) { t4 += 40; m3.update(t4, true); }
  if (m3.progress >= before - 1e-6) passes++;
  else failures.push({ label: "re-entry resumes without reset", want: ">=" + before.toFixed(3), got: m3.progress.toFixed(3), reason: "", F: null });
}

/* ---------------- 8. V4 helpers: pinch, forward tilt, crossed fingers ---------------- */
console.log("== 8. Pinch, forward tilt, crossed fingers ==");
{
  // Pinch: move the thumb tip onto the middle fingertip in a real synthetic hand -> ratio near 0.
  const lm = buildHand({ curls: [0, 0, 0, 0], thumbCurl: 0 });
  const touching = lm.map(p => ({ ...p }));
  touching[4] = { ...touching[12] };
  const P1 = E.createPixelBuffer(); E.buildPixels(touching, VW, VH, P1);
  const P0 = E.createPixelBuffer(); E.buildPixels(lm, VW, VH, P0);
  const rTouch = E.pinchRatio(P1), rOpen = E.pinchRatio(P0);
  if (rTouch < 0.05) passes++; else failures.push({ label: "pinch touching", want: "<0.05", got: rTouch.toFixed(3), reason: "", F: null });
  if (rOpen > 0.6) passes++; else failures.push({ label: "pinch open", want: ">0.6", got: rOpen.toFixed(3), reason: "", F: null });
}
{
  // Forward tilt: tilting the hand toward the camera makes the fingertips closer than the knuckles.
  const P0 = E.createPixelBuffer(); E.buildPixels(buildHand({ curls: [0, 0, CURLED, CURLED], thumbCurl: CURLED, tilt: 0 }), VW, VH, P0);
  const P1 = E.createPixelBuffer(); E.buildPixels(buildHand({ curls: [0, 0, CURLED, CURLED], thumbCurl: CURLED, tilt: 40 }), VW, VH, P1);
  const t0 = E.forwardTilt(P0), t1 = E.forwardTilt(P1);
  if (Math.abs(t0) < 0.1) passes++; else failures.push({ label: "forward tilt flat ~0", want: "|t|<0.1", got: t0.toFixed(3), reason: "", F: null });
  if (t1 < CONFIG.launchTilt) passes++; else failures.push({ label: "forward tilt 40deg passes launch threshold", want: `<${CONFIG.launchTilt}`, got: t1.toFixed(3), reason: "", F: null });
}
{
  // Crossed fingers: index swung across the middle finger -> crossed. Apart or parallel -> not crossed.
  const cases = [
    ["crossed (index -30deg)", { curls: [0, 0, CURLED, CURLED], splay: [-30, 0, 0, 0], thumbCurl: CURLED }, true],
    ["apart (index +25deg)", { curls: [0, 0, CURLED, CURLED], splay: [25, 0, 0, 0], thumbCurl: CURLED }, false],
    ["joined parallel", { curls: [0, 0, CURLED, CURLED], thumbCurl: CURLED }, false],
    ["index only", { curls: [0, CURLED, CURLED, CURLED], splay: [-30, 0, 0, 0], thumbCurl: CURLED }, false]
  ];
  for (const [label, o, want] of cases) {
    for (const side of [1, -1]) {
      const lm = buildHand({ ...o, side });
      const P = E.createPixelBuffer(); E.buildPixels(lm, VW, VH, P);
      const F = E.createFeatures(); E.analyzeHand(P, F);
      const got = E.isCrossedFingers(P, F);
      if (got === want) passes++;
      else failures.push({ label: `crossed ${label} side=${side}`, want: String(want), got: String(got), reason: "", F: summarize(F) });
    }
  }
}

/* ---------------- report ---------------- */
const total = passes + failures.length;
console.log(`\nRESULT: ${passes}/${total} checks passed, ${failures.length} failed`);
if (failures.length) {
  console.log("\nFAILURES (first 40):");
  for (const f of failures.slice(0, 40)) {
    console.log(`  - ${f.label}\n      want=${f.want} got=${f.got} reason=${f.reason}${f.F ? " " + JSON.stringify(f.F) : ""}`);
  }
  process.exitCode = 1;
}
