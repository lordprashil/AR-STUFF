// Unit tests for abilities.js: timing and state logic only (no DOM, no drawing).
// Usage: node tests/abilities.test.mjs   (run from the project root, or pass the abilities path)
import path from "path";
import { fileURLToPath, pathToFileURL } from "url";

const here = path.dirname(fileURLToPath(import.meta.url));
const modPath = process.argv[2] ? path.resolve(process.argv[2]) : path.join(here, "..", "abilities.js");
const A = await import(pathToFileURL(modPath).href);

let passes = 0;
const failures = [];
function ok(label, cond, detail = "") {
  if (cond) passes++;
  else failures.push(`${label}${detail ? "  [" + detail + "]" : ""}`);
}
const near = (a, b, tol) => Math.abs(a - b) <= tol;

/* ---------------- Projectile: exactly 3 seconds ---------------- */
{
  const p = new A.Projectile();
  p.launch(100, 100, 1, 0, 600, 1000);
  const mid = p.update(1000 + 1500);
  ok("projectile halfway at 1.5 s", mid && near(mid.progress, 0.5, 1e-9) && near(mid.x, 400, 1e-6), JSON.stringify(mid));
  const almost = p.update(1000 + 2999);
  ok("projectile still flying at 2.999 s", almost && !almost.arrived);
  const arrive = p.update(1000 + 3000);
  ok("projectile arrives at exactly 3.000 s", arrive && arrive.arrived && near(arrive.x, 700, 1e-6), JSON.stringify(arrive));
  ok("projectile inactive after arrival", p.update(5000) === null && !p.active);
  ok("TRAVEL_MS is 3000", A.TRAVEL_MS === 3000);
}
{
  // Direction is normalised: a diagonal launch covers the requested distance.
  const p = new A.Projectile();
  p.launch(0, 0, 3, 4, 500, 0);
  const end = p.update(A.TRAVEL_MS);
  ok("diagonal launch covers requested distance", end && near(Math.hypot(end.x, end.y), 500, 1e-6), JSON.stringify(end));
}

/* ---------------- Launch detection: forward tilt, prepare, then one launch ---------------- */
{
  const d = new A.LaunchDetector();
  let st = "";
  for (let i = 0; i < 3; i++) st = d.step(true, true);
  ok("tilt prepares after 3 frames", st === "prepare", st);
  for (let i = 0; i < 3; i++) st = d.step(true, true);
  ok("tilt confirms launch after 6 frames", st === "launch", st);
  d.consumeLaunch();
  ok("launch fires once (spent)", d.state === "spent");
  for (let i = 0; i < 20; i++) st = d.step(true, true);
  ok("held tilt does not relaunch", st === "spent", st);
  for (let i = 0; i < 5; i++) st = d.step(true, false);
  ok("releasing the tilt re-arms", st === "idle", st);
}
{
  // Brief tilt that does not hold: no launch.
  const d = new A.LaunchDetector();
  for (let i = 0; i < 4; i++) d.step(true, true);
  d.step(true, false);
  let st = "";
  for (let i = 0; i < 4; i++) st = d.step(true, true);
  ok("interrupted tilt does not launch", st !== "launch", st);
}
{
  // Joined pose lost: state fully reset.
  const d = new A.LaunchDetector();
  for (let i = 0; i < 6; i++) d.step(true, true);
  const st = d.step(false, true);
  ok("losing the joined pose resets the launch", st === "idle", st);
}

/* ---------------- SNAP stages ---------------- */
{
  const m = new A.SnapMachine();
  const fire = { indexOnly: true, fist: false, pinch: 1 };
  ok("index raised -> fireball", m.step(fire, 0) === "fireball");
  ok("index lowered -> idle", m.step({ indexOnly: false, fist: false, pinch: 1 }, 40) === "idle");
}
{
  // Fist -> glow, exact 2 s, then idle.
  const m = new A.SnapMachine();
  m.step({ indexOnly: true, fist: false, pinch: 1 }, 0);
  ok("fist -> glow", m.step({ indexOnly: false, fist: true, pinch: 1 }, 100) === "glow");
  ok("glow progress starts at 0", near(m.glowProgress(100), 0, 1e-9));
  ok("glow still on at 1.999 s", m.step({ indexOnly: false, fist: false, pinch: 1 }, 100 + 1999) === "glow");
  ok("glow ends at exactly 2 s", m.step({ indexOnly: false, fist: false, pinch: 1 }, 100 + 2000) === "idle");
}
{
  // Pinch held 4 frames -> ready; open within 600 ms -> snapped exactly once.
  const m = new A.SnapMachine();
  let st = "";
  let t = 0;
  for (let i = 0; i < 4; i++) { t += 40; st = m.step({ indexOnly: false, fist: false, pinch: 0.1 }, t); }
  ok("held pinch arms snap-ready", st === "ready", st);
  t += 300;
  st = m.step({ indexOnly: false, fist: false, pinch: 0.6 }, t);
  ok("opening within window snaps", st === "snapped" && m.snapped === true, st);
  st = m.step({ indexOnly: false, fist: false, pinch: 0.6 }, t + 40);
  ok("snap event is one frame only", m.snapped === false && st === "idle", st);
}
{
  // Pinch that opens too late is not a snap.
  const m = new A.SnapMachine();
  let t = 0;
  for (let i = 0; i < 4; i++) { t += 40; m.step({ indexOnly: false, fist: false, pinch: 0.1 }, t); }
  const st = m.step({ indexOnly: false, fist: false, pinch: 0.6 }, t + A.SNAP_WINDOW_MS + 100);
  ok("late opening is not a snap", st === "idle" && !m.snapped, st);
}
{
  // A single pinch frame does not arm the snap (no premature trigger).
  const m = new A.SnapMachine();
  const st = m.step({ indexOnly: false, fist: false, pinch: 0.1 }, 0);
  ok("single pinch frame does not arm", st !== "ready", st);
}

/* ---------------- DOMAIN EXPANSION trigger ---------------- */
{
  const d = new A.DomainTrigger();
  let fired = -1;
  for (let i = 0; i < 10; i++) if (d.step(true, i * 40) && fired < 0) fired = i;
  ok("crossed pose confirms after 6 frames", fired === 5, String(fired));
}
{
  const d = new A.DomainTrigger();
  for (let i = 0; i < 5; i++) d.step(true, i * 40);
  d.step(false, 200);
  let fired = false;
  for (let i = 0; i < 5; i++) if (d.step(true, 240 + i * 40)) fired = true;
  ok("broken pose restarts the hold", !fired);
}
{
  const d = new A.DomainTrigger();
  ok("manual request activates", d.request(10000) === true);
  ok("request inside cooldown is refused", d.request(10000 + A.DOMAIN_COOLDOWN_MS - 1) === false);
  ok("request after cooldown activates again", d.request(10000 + A.DOMAIN_COOLDOWN_MS) === true);
  let fired = false;
  for (let i = 0; i < 10; i++) if (d.step(true, 10000 + A.DOMAIN_COOLDOWN_MS + 40 + i * 40)) fired = true;
  ok("gesture is blocked during the cooldown it started", !fired);
}
ok("DOMAIN_MS is 7000", A.DOMAIN_MS === 7000);
{
  const e = new A.DomainEffect();
  ok("domain sequence totals 7000 ms", e.seq.total === 7000, String(e.seq.total));
}

/* ---------------- Voice phrase matching ---------------- */
{
  const yes = [
    "Domain Expansion: Infinity Void",
    "domain expansion infinity void",
    "DOMAIN EXPANSION, INFINITY VOID!",
    "okay domain expansion infinity void now"
  ];
  const no = ["domain", "infinity void", "expansion infinity", "domain expansions infinity voids", ""];
  for (const t of yes) ok(`phrase matches: "${t}"`, A.matchesDomainPhrase(t));
  for (const t of no) ok(`phrase rejected: "${t}"`, !A.matchesDomainPhrase(t));
}

/* ---------------- Pool and Hold ---------------- */
{
  const h = new A.Hold(3);
  ok("hold needs 3 frames", !h.step(true) && !h.step(true) && h.step(true));
  ok("hold breaks on a miss", !h.step(false) && !h.step(true));
  const pool = new A.FxPool(4);
  for (let i = 0; i < 10; i++) pool.spawn(0, 0, 0, 0, 1, 1, "#fff");
  ok("pool reuses fixed slots (no growth)", pool.p.length === 4);
}

console.log(`\nABILITIES: ${passes} passed, ${failures.length} failed`);
if (failures.length) {
  for (const f of failures) console.log("  FAIL " + f);
  process.exitCode = 1;
}
