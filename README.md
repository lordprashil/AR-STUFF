# LORD CURSED ENERGY — V2

A browser-based anime VFX and hand-tracking experiment. Uses the device camera and MediaPipe Hand Landmarker to render effects locally in the browser.

## Run it

1. Host the repository on GitHub Pages (HTTPS is required for camera access).
2. Open the deployed page in a modern browser.
3. Tap **Activate Camera** and allow camera permission.
4. Select Gojo Technique or Shuriken mode.

## Gojo gestures

- **Index finger only:** Lapse Blue.
- **Middle finger only:** Reversal Red.
- **Index + middle fingers close together:** Hollow Purple orb.
- **Make a fist, hold briefly, then open your palm:** charge-and-release Hollow Purple ultimate sequence.

## Shuriken gesture

- **Open palm:** displays the shuriken effect at the palm.
- Other hand poses do not activate the shuriken.

## Controls

- Flip Camera switches between front and rear cameras.
- Fullscreen expands the camera stage; use the same control or browser back/exit gesture to leave fullscreen.

## Privacy

Camera frames are processed in the browser by MediaPipe. This project does not upload or record camera footage. The MediaPipe runtime and model are loaded from their public CDNs.

## Notes

Gesture recognition depends on lighting, camera angle, and keeping the hand visible. The ultimate animation is a visual effect; it does not affect the camera or the physical environment.
