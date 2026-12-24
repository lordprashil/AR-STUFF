# LORD CURSED ENERGY

A browser-based anime VFX hand-tracking experiment. Uses the device camera and MediaPipe Hand Landmarker to render effects over the live preview.

## Run it

Camera access requires a secure origin:
- Deploy the folder to Cloudflare Pages / GitHub Pages / another HTTPS static host, or
- Run locally with a development server such as `python -m http.server 8000` and open `http://localhost:8000`.

Open `index.html`, allow camera permission, and show one hand.

## Controls

### Gojo Technique
- Index finger raised: Blue
- Middle finger raised: Red
- Index and middle fingertips brought together: Hollow Purple
- Other gestures: standby

### Shuriken
Switch to Shuriken mode and show your palm. The effect follows the palm center.

## Notes
- Camera frames are processed locally in the browser; this project does not upload or record video.
- The first launch needs an internet connection to load MediaPipe and its hand-landmark model from their CDNs.
- Best results: bright, even lighting; keep the hand fully visible.
- Gesture recognition is a prototype and may need tuning for different camera angles and hand sizes.
