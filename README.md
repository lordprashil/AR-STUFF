# LORD CURSED ENERGY — V4

A browser-based anime VFX and hand-tracking experience. It uses the device camera and MediaPipe Hand Landmarker to render effects locally in the browser. No camera footage is uploaded or recorded.

## Files

| File | Purpose |
| --- | --- |
| `index.html` | Layout, ability buttons, guide cards, Domain Expansion panel |
| `style.css` | Visual identity, responsive layout, fullscreen rules |
| `app.js` | Camera, MediaPipe tracking, gesture engine, mode controller, Blue/Red, Shuriken, Hollow Purple ultimate, rendering |
| `abilities.js` | Hollow Purple projectile and impact, SNAP stages and effects, DOMAIN EXPANSION trigger, effect and voice listener |
| `tests/engine.test.mjs` | Gesture classifier and stabilizer tests (synthetic hands) |
| `tests/abilities.test.mjs` | Ability timing and state tests |

`app.js` and `abilities.js` must sit in the same folder. `app.js` imports `abilities.js` by relative path.

## Run it

1. Host the repository on GitHub Pages. HTTPS is required for camera and microphone access.
2. Open the deployed page in Chrome (Android or desktop).
3. Tap **Activate Camera** and allow camera permission.
4. Choose an ability mode.

## Ability modes

Only one ability is active at a time. Switching modes cancels the previous ability's effects.

### Blue / Red / Hollow Purple (one mode)
- **Index finger only:** Lapse Blue.
- **Keep the index finger up and lift the middle finger:** Reversal Red. You don't need to lower the index finger first.
- **Lower the middle finger again, index still up:** back to Lapse Blue.
- **Lower both fingers:** the orb fades out.

- **Index and middle fingers joined:** a purple orb sits above the joined tips, along the direction the fingers point, and tracks them.
- **Tilt the joined fingers forward (toward the camera) and hold for a moment:** the orb launches in the direction the fingers point.
- **Projectile:** travels for exactly 3 seconds, then an impact sequence plays: a bounded flash, expanding shockwaves, purple and blue particles, and screen shake.
- **Fist, hold, then open the palm:** the Hollow Purple ultimate. The frame goes greyscale, breaks into glass shards that separate and fade, then returns to colour over the live feed.

### Shuriken
- **Open palm with thumb extended:** a spinning shuriken at the palm.
- **Hold that palm horizontally:** an energy orb appears above it and follows its position and orientation.
- **Bring a second hand above or below the first palm, roughly lined up:** the orb charges over exactly 7 seconds, from dim to a moderate glow. It never reaches full brightness.
- **Move the second hand out of position:** charging pauses. It resumes if the hand returns within 1.2 seconds. After that it decays.
- **Take the first palm out of the shuriken pose:** a charged orb releases with a burst and resets.

### Domain Expansion: Infinity Void
Three ways to activate it:
- **Gesture:** cross your index and middle fingers and hold for a moment. This is an approximation (see limitations).
- **Voice:** tap **ENABLE VOICE**, allow microphone access, then say "Domain Expansion: Infinity Void". Voice needs a browser with speech recognition support (Chrome). Microphone access is requested only when you tap that button.
- **Button:** **DOMAIN EXPANSION: INFINITY VOID** is always available in this mode. It works without a microphone.

The sequence lasts 7 seconds: a brief distortion, a dark veil that never fully covers the camera, expanding purple and blue rings, a starfield with drifting particles, a central sigil, then a fade back to the camera. It has an 8-second cooldown.

### Snap
- **Index finger raised:** a flaming fireball appears near the index fingertip.
- **Close your fist:** the fireball goes away and the palm glows yellow-orange for exactly 2 seconds.
- **Pinch the thumb and middle finger together and hold briefly:** a directional fireball appears, pointing the way the middle finger points.
- **Open the pinch quickly (within about 0.6 seconds):** a fire explosion with a shockwave, flame particles, heat shimmer and screen shake.

This uses the pinch and opening motion as the snap. It does not detect finger-snap sound.

## Controls

- **Flip Camera** switches between front and rear cameras.
- **Fullscreen** expands the camera stage. Entering or leaving fullscreen does not restart the camera. The camera is reopened only if its stream has actually ended.
- **Debug overlay:** press D, add `?debug=1` to the URL, or tap the tracking label. It shows the active ability, projectile and snap state, Domain state, forward tilt, pinch ratio and hand diagnostics.

## Privacy

Camera frames are processed in the browser by MediaPipe. This project does not upload or record camera footage. The MediaPipe runtime and model are loaded from public CDNs. Voice mode, when enabled, uses the browser's speech recognition service, which may process audio according to the browser vendor's policy.

## Known limitations

- Gesture recognition depends on lighting, camera angle and keeping the hand visible. Thresholds were tuned against synthetic hands, not on real footage. Check them on your device with the debug overlay.
- **Crossed-finger detection is an approximation** from a 2D image projection. It can misfire on strong rotations and can miss a crossing viewed edge-on.
- **Forward tilt uses MediaPipe depth,** which is coarser than x and y positions. The launch threshold is approximate.
- **The snap is a pinch-and-open approximation,** not a real finger snap.
- **The Domain Expansion and impact effects are timed visual effects.** Nothing is detected in the real environment and no object collision is involved.
- **Voice recognition** depends on browser support. Safari and Firefox generally don't provide it, so use the button there.
- The purple orb is placed relative to the finger direction. The model tracks hands only, not faces, so there is no head position.
- Some effects (shatter greyscale, heat shimmer) depend on canvas filter and compositing support. Safari may show them in colour or without the shimmer.

## Notes

The ultimate, Domain Expansion and explosion are visual effects. They do not change the camera or the physical environment.
