"""
GestureMouse 2.0 — Windows Hand Tracking Backend
=================================================
Architecture:
  Thread 1  — Webcam capture (queue)
  Thread 2  — MediaPipe detection (queue)
  Thread 3  — Cursor/draw action dispatcher
  Thread 4  — Flask API server (launcher control)

Gestures:
  ✋ Open palm       → Move cursor
  👆 Index only      → Left click (pinch index+thumb)
  ✌️ Index+Middle    → Right click (pinch both+thumb)
  🤙 Fist            → Drag mode
  🖐 All fingers up  → Scroll (move hand up/down)
  ✏️ Drawing mode    → Index finger draws on overlay

Run:  python gesture_mouse.py
      Then open launcher.html in your browser.
"""

import cv2
import mediapipe as mp
import numpy as np
import threading
import queue
import time
import json
import math
import sys
import os
from flask import Flask, jsonify, request, Response
from flask_cors import CORS

# ── Try importing Windows cursor control ──────────────────────────────────────
try:
    import ctypes
    import ctypes.wintypes
    WIN32 = True
except ImportError:
    WIN32 = False

# ── Try pyautogui, fall back to ctypes ────────────────────────────────────────
try:
    import pyautogui
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0
    USE_PYAUTOGUI = True
except ImportError:
    USE_PYAUTOGUI = False

# ─────────────────────────────────────────────────────────────────────────────
#  Windows low-level mouse via ctypes (fastest, no pyautogui needed)
# ─────────────────────────────────────────────────────────────────────────────
if WIN32:
    user32 = ctypes.windll.user32

    def _win_move(x: int, y: int):
        user32.SetCursorPos(x, y)

    def _win_click(button: str = "left"):
        if button == "left":
            user32.mouse_event(0x0002, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTDOWN
            user32.mouse_event(0x0004, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTUP
        elif button == "right":
            user32.mouse_event(0x0008, 0, 0, 0, 0)
            user32.mouse_event(0x0010, 0, 0, 0, 0)

    def _win_scroll(delta: int):
        user32.mouse_event(0x0800, 0, 0, delta * 120, 0)  # MOUSEEVENTF_WHEEL

    def _get_screen_size():
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
else:
    # Stub for non-Windows (dev/testing)
    def _win_move(x, y): pass
    def _win_click(button="left"): pass
    def _win_scroll(delta): pass
    def _get_screen_size(): return 1920, 1080


# ─────────────────────────────────────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────────────────────────────────────
SCREEN_W, SCREEN_H = _get_screen_size()
CAM_W, CAM_H = 640, 480
DETECT_W, DETECT_H = 320, 240        # downscaled detection resolution
SCALE_X = CAM_W / DETECT_W
SCALE_Y = CAM_H / DETECT_H
SMOOTHING_ALPHA = 0.55               # EMA cursor smoothing (0=laggy, 1=raw)
CLICK_COOLDOWN = 0.4                 # seconds between clicks
SCROLL_SENSITIVITY = 3
DRAW_THICKNESS = 3
DRAW_COLOR = (0, 200, 255)           # BGR cyan

# ─────────────────────────────────────────────────────────────────────────────
#  Shared state (thread-safe)
# ─────────────────────────────────────────────────────────────────────────────
class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.mode = "cursor"          # "cursor" | "draw" | "effects"
        self.fps = 0.0
        self.hand_visible = False
        self.gesture_label = "none"
        self.cursor_x = 0
        self.cursor_y = 0
        # Drawing board
        self.draw_canvas = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        self.draw_strokes = []        # list of point lists for undo
        self.current_stroke = []
        # Latest frame (JPEG bytes for streaming)
        self.latest_frame_bytes = b""
        # Landmark data for JS visual effects
        self.landmarks_json = "[]"

    def set(self, **kwargs):
        with self.lock:
            for k, v in kwargs.items():
                setattr(self, k, v)

    def get(self, key):
        with self.lock:
            return getattr(self, key)

state = AppState()

# ─────────────────────────────────────────────────────────────────────────────
#  Kalman-style EMA smoother
# ─────────────────────────────────────────────────────────────────────────────
class EMASmoother:
    def __init__(self, alpha=SMOOTHING_ALPHA):
        self.alpha = alpha
        self.x = None
        self.y = None

    def update(self, x, y):
        if self.x is None:
            self.x, self.y = x, y
        else:
            self.x = self.alpha * x + (1 - self.alpha) * self.x
            self.y = self.alpha * y + (1 - self.alpha) * self.y
        return int(self.x), int(self.y)

# ─────────────────────────────────────────────────────────────────────────────
#  Gesture detector
# ─────────────────────────────────────────────────────────────────────────────
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def fingers_up(lm):
    """Returns list of booleans [thumb, index, middle, ring, pinky]."""
    tips = [4, 8, 12, 16, 20]
    mcp  = [2, 6, 10, 14, 18]
    up = []
    # Thumb: compare x (left/right)
    up.append(lm[4].x < lm[3].x if lm[17].x > lm[5].x else lm[4].x > lm[3].x)
    # Other fingers: tip y < pip y means finger up
    for tip, mc in zip(tips[1:], mcp[1:]):
        up.append(lm[tip].y < lm[mc].y)
    return up

def classify_gesture(lm):
    """Returns gesture string."""
    fu = fingers_up(lm)
    thumb, index, middle, ring, pinky = fu

    pinch_dist = dist(lm[4], lm[8])  # thumb tip ↔ index tip

    if pinch_dist < 0.05 and index and not middle:
        return "left_click"
    if pinch_dist < 0.05 and index and middle:
        return "right_click"
    if not any(fu):
        return "fist"
    if all(fu):
        return "open_palm"
    if index and not middle and not ring and not pinky:
        return "point"
    if index and middle and not ring and not pinky:
        return "scroll"
    return "idle"

# ─────────────────────────────────────────────────────────────────────────────
#  Main tracking loop
# ─────────────────────────────────────────────────────────────────────────────
def open_camera():
    """Try every common camera index and backend until one works."""
    backends = [(cv2.CAP_DSHOW, "DSHOW"), (cv2.CAP_MSMF, "MSMF"), (None, "DEFAULT")]
    for idx in [0, 1, 2]:
        for backend, bname in backends:
            try:
                cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        print(f"  Camera OK: index={idx} backend={bname}")
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
                        cap.set(cv2.CAP_PROP_FPS, 30)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        return cap
                    cap.release()
            except Exception as e:
                print(f"  Camera idx={idx} {bname} failed: {e}")
    return None


def tracking_loop():
    mp_hands = mp.solutions.hands
    hands_model = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.55,
    )

    print("  Opening camera...")
    cap = open_camera()
    if cap is None:
        print("\n  !! ERROR: Could not open any camera !!")
        print("  !! Close Teams / Zoom / OBS then restart !!")
        state.set(running=False, gesture_label="CAM_ERROR")
        return
    print("  Camera ready.")

    smoother = EMASmoother()
    last_click_time = 0
    prev_scroll_y = None
    frame_count = 0
    fps_timer = time.time()
    draw_down = False

    while state.get("running"):
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.005)
            continue

        frame = cv2.flip(frame, 1)  # mirror
        mode = state.get("mode")

        # ── Downscale for detection ──────────────────────────────────────────
        small = cv2.resize(frame, (DETECT_W, DETECT_H))
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb_small.flags.writeable = False
        results = hands_model.process(rgb_small)
        rgb_small.flags.writeable = True

        # ── FPS counter ──────────────────────────────────────────────────────
        frame_count += 1
        now = time.time()
        if now - fps_timer >= 1.0:
            state.set(fps=round(frame_count / (now - fps_timer), 1))
            frame_count = 0
            fps_timer = now

        lm_json_list = []

        if results.multi_hand_landmarks:
            state.set(hand_visible=True)
            lm_list = results.multi_hand_landmarks[0].landmark

            # Scale landmarks back to full frame coords
            full_lm = []
            for lm in lm_list:
                class _LM:
                    pass
                p = _LM()
                p.x = lm.x          # normalized 0-1 (same ratio)
                p.y = lm.y
                p.z = lm.z
                full_lm.append(p)
                lm_json_list.append({"x": lm.x, "y": lm.y, "z": lm.z})

            gesture = classify_gesture(full_lm)
            state.set(gesture_label=gesture)

            # Index fingertip position in screen coords (mapped from center 60% of frame)
            ix = full_lm[8].x
            iy = full_lm[8].y
            # Map normalized cam coords → screen
            sx = int(np.interp(ix, [0.1, 0.9], [0, SCREEN_W]))
            sy = int(np.interp(iy, [0.1, 0.9], [0, SCREEN_H]))
            sx, sy = smoother.update(sx, sy)
            state.set(cursor_x=sx, cursor_y=sy)

            # ── Cursor mode ──────────────────────────────────────────────────
            if mode == "cursor":
                if gesture in ("open_palm", "idle", "point"):
                    _win_move(sx, sy)

                elif gesture == "left_click":
                    if now - last_click_time > CLICK_COOLDOWN:
                        _win_move(sx, sy)
                        _win_click("left")
                        last_click_time = now

                elif gesture == "right_click":
                    if now - last_click_time > CLICK_COOLDOWN:
                        _win_move(sx, sy)
                        _win_click("right")
                        last_click_time = now

                elif gesture == "scroll":
                    if prev_scroll_y is not None:
                        delta = prev_scroll_y - full_lm[8].y
                        if abs(delta) > 0.01:
                            _win_scroll(int(delta * SCROLL_SENSITIVITY * 10))
                    prev_scroll_y = full_lm[8].y

                else:
                    prev_scroll_y = None

            # ── Draw mode ────────────────────────────────────────────────────
            elif mode == "draw":
                canvas = state.draw_canvas
                # px, py = pixel position on canvas
                px = int(full_lm[8].x * CAM_W)
                py = int(full_lm[8].y * CAM_H)
                fu = fingers_up(full_lm)

                if fu[1] and not fu[2]:   # index only → draw
                    if not draw_down:
                        state.current_stroke = [(px, py)]
                        draw_down = True
                    else:
                        state.current_stroke.append((px, py))
                        if len(state.current_stroke) >= 2:
                            cv2.line(canvas,
                                     state.current_stroke[-2],
                                     state.current_stroke[-1],
                                     DRAW_COLOR, DRAW_THICKNESS, cv2.LINE_AA)
                elif fu[1] and fu[2]:     # index+middle → lift pen
                    if draw_down and state.current_stroke:
                        state.draw_strokes.append(list(state.current_stroke))
                        state.current_stroke = []
                    draw_down = False

            # ── Effects mode (just stream landmarks to JS) ────────────────────
            # (Visual effects are rendered entirely in the browser)

            # Draw skeleton on preview frame
            mp.solutions.drawing_utils.draw_landmarks(
                frame, results.multi_hand_landmarks[0],
                mp.solutions.hands.HAND_CONNECTIONS,
                mp.solutions.drawing_utils.DrawingSpec(color=(0,255,180), thickness=2, circle_radius=3),
                mp.solutions.drawing_utils.DrawingSpec(color=(255,100,0), thickness=2),
            )

        else:
            state.set(hand_visible=False, gesture_label="none")
            draw_down = False
            prev_scroll_y = None

        # Update landmarks JSON for effects page
        state.set(landmarks_json=json.dumps(lm_json_list))

        # Overlay drawing canvas
        if mode == "draw":
            canvas = state.draw_canvas
            mask = canvas.astype(bool)
            frame[mask] = cv2.addWeighted(frame, 0.3, canvas, 0.7, 0)[mask]

        # HUD overlay
        cv2.putText(frame, f"Mode: {mode.upper()}  FPS: {state.get('fps')}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)
        cv2.putText(frame, f"Gesture: {state.get('gesture_label')}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)

        # Encode to JPEG for streaming
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        state.set(latest_frame_bytes=buf.tobytes())

    cap.release()
    hands_model.close()
    state.set(latest_frame_bytes=b"")


# ─────────────────────────────────────────────────────────────────────────────
#  Browser → Python landmark processor (used when browser does detection)
# ─────────────────────────────────────────────────────────────────────────────
_browser_smoother = None
_browser_last_click = 0
_browser_prev_scroll_y = None

def _lm_to_obj(lm_list):
    """Convert list of {x,y,z} dicts to simple objects with .x .y .z"""
    class P:
        pass
    result = []
    for d in lm_list:
        p = P()
        p.x = d['x']; p.y = d['y']; p.z = d.get('z', 0)
        result.append(p)
    return result

def _process_landmarks_for_cursor(lm_list):
    global _browser_smoother, _browser_last_click, _browser_prev_scroll_y
    if _browser_smoother is None:
        _browser_smoother = EMASmoother()

    lm = _lm_to_obj(lm_list)
    gesture = classify_gesture(lm)
    state.set(gesture_label=gesture)

    # Map index fingertip (landmark 8) to screen coords
    ix = lm[8].x
    iy = lm[8].y
    sx = int(np.interp(ix, [0.1, 0.9], [0, SCREEN_W]))
    sy = int(np.interp(iy, [0.1, 0.9], [0, SCREEN_H]))
    sx, sy = _browser_smoother.update(sx, sy)
    state.set(cursor_x=sx, cursor_y=sy)

    mode = state.get("mode")
    now  = time.time()

    if mode == "cursor":
        if gesture in ("open_palm", "idle", "point"):
            _win_move(sx, sy)
        elif gesture == "left_click":
            if now - _browser_last_click > CLICK_COOLDOWN:
                _win_move(sx, sy); _win_click("left")
                _browser_last_click = now
        elif gesture == "right_click":
            if now - _browser_last_click > CLICK_COOLDOWN:
                _win_move(sx, sy); _win_click("right")
                _browser_last_click = now
        elif gesture == "scroll":
            if _browser_prev_scroll_y is not None:
                delta = _browser_prev_scroll_y - lm[8].y
                if abs(delta) > 0.01:
                    _win_scroll(int(delta * SCROLL_SENSITIVITY * 10))
            _browser_prev_scroll_y = lm[8].y
        else:
            _browser_prev_scroll_y = None

# ─────────────────────────────────────────────────────────────────────────────
#  Flask API
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

tracking_thread = None

@app.route("/api/status")
def api_status():
    return jsonify({
        "running": state.get("running"),
        "mode": state.get("mode"),
        "fps": state.get("fps"),
        "hand_visible": state.get("hand_visible"),
        "gesture": state.get("gesture_label"),
        "cursor": {"x": state.get("cursor_x"), "y": state.get("cursor_y")},
        "screen": {"w": SCREEN_W, "h": SCREEN_H},
    })

@app.route("/api/cam_test")
def api_cam_test():
    """Quick camera probe — returns which index/backend works."""
    results = []
    backends = [(cv2.CAP_DSHOW, "DSHOW"), (cv2.CAP_MSMF, "MSMF"), (None, "DEFAULT")]
    for idx in [0, 1, 2]:
        for backend, bname in backends:
            try:
                cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
                opened = cap.isOpened()
                readable = False
                if opened:
                    ret, frame = cap.read()
                    readable = ret and frame is not None
                cap.release()
                results.append({"index": idx, "backend": bname, "opened": opened, "readable": readable})
            except Exception as e:
                results.append({"index": idx, "backend": bname, "error": str(e)})
    working = [r for r in results if r.get("readable")]
    return jsonify({"results": results, "working": working, "any_working": len(working) > 0})


@app.route("/api/start", methods=["POST"])
def api_start():
    global tracking_thread
    if not state.get("running"):
        state.set(running=True)
        tracking_thread = threading.Thread(target=tracking_loop, daemon=True)
        tracking_thread.start()
    return jsonify({"ok": True})

@app.route("/api/stop", methods=["POST"])
def api_stop():
    state.set(running=False)
    return jsonify({"ok": True})

@app.route("/api/mode", methods=["POST"])
def api_set_mode():
    data = request.get_json(force=True)
    new_mode = data.get("mode", "cursor")
    if new_mode not in ("cursor", "draw", "effects"):
        return jsonify({"error": "invalid mode"}), 400
    state.set(mode=new_mode)
    return jsonify({"ok": True, "mode": new_mode})

@app.route("/api/draw/clear", methods=["POST"])
def api_draw_clear():
    state.draw_canvas = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    state.draw_strokes = []
    state.current_stroke = []
    return jsonify({"ok": True})

@app.route("/api/draw/undo", methods=["POST"])
def api_draw_undo():
    if state.draw_strokes:
        state.draw_strokes.pop()
        # Redraw canvas from scratch
        canvas = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        for stroke in state.draw_strokes:
            for i in range(1, len(stroke)):
                cv2.line(canvas, stroke[i-1], stroke[i],
                         DRAW_COLOR, DRAW_THICKNESS, cv2.LINE_AA)
        state.draw_canvas = canvas
    return jsonify({"ok": True})

@app.route("/api/landmarks")
def api_landmarks():
    return jsonify({"landmarks": json.loads(state.get("landmarks_json"))})

@app.route("/api/landmarks", methods=["POST"])
def api_landmarks_push():
    """Browser pushes MediaPipe.js landmarks here → Python moves cursor."""
    data = request.get_json(force=True)
    lm = data.get("landmarks", [])
    if lm:
        state.set(landmarks_json=json.dumps(lm), hand_visible=True)
        _process_landmarks_for_cursor(lm)
    else:
        state.set(hand_visible=False, gesture_label="none")
    return jsonify({"ok": True})

# ── Serve HTML files from same origin (fixes camera/MJPEG in browser) ────────
@app.route("/")
@app.route("/launcher")
def serve_launcher():
    """Serve launcher.html from Flask so it shares origin with /video_feed."""
    import os
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "launcher.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read(), 200, {"Content-Type": "text/html"}
    return "launcher.html not found — make sure it is in the same folder as gesture_mouse.py", 404

@app.route("/effects")
def serve_effects():
    """Serve visual_effects.html from Flask."""
    import os
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visual_effects.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read(), 200, {"Content-Type": "text/html"}
    return "visual_effects.html not found — make sure it is in the same folder as gesture_mouse.py", 404

@app.route("/video_feed")
def video_feed():
    """MJPEG stream for the preview in launcher/effects page."""
    def generate():
        while True:
            frame_bytes = state.get("latest_frame_bytes")
            if frame_bytes:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" +
                       frame_bytes + b"\r\n")
            time.sleep(0.016)   # ~60 Hz check
    return Response(generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    print("=" * 55)
    print("  GestureMouse 2.0  —  Backend Starting")
    print("=" * 55)
    print(f"  Screen   : {SCREEN_W} x {SCREEN_H}")
    print(f"  Detect   : {DETECT_W} x {DETECT_H} (upscaled from {CAM_W}x{CAM_H})")
    print(f"  Smoothing: EMA α={SMOOTHING_ALPHA}")
    print(f"  Win32    : {WIN32}")
    print()
    print("  Open  →  http://localhost:5000  in your browser")
    print("  API   →  http://localhost:5000/api/status")
    print()
    print("  *** Do NOT open launcher.html by double-clicking ***")
    print("  *** Always use the URL above so camera works     ***")
    print("=" * 55)
    app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
