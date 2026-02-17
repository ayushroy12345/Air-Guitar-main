import cv2
import numpy as np
import sounddevice as sd
import threading
import time
from cvzone.HandTrackingModule import HandDetector

# ================= AUDIO =================
SAMPLE_RATE = 44100

class GuitarEngine:
    def __init__(self):
        self.active = []
        self.lock = threading.Lock()

    def add(self, sound):
        with self.lock:
            self.active.append([sound, 0])

    def callback(self, outdata, frames, time_info, status):
        mix = np.zeros(frames)
        with self.lock:
            for i in range(len(self.active) - 1, -1, -1):
                sound, idx = self.active[i]
                rem = len(sound) - idx
                if rem > frames:
                    mix += sound[idx:idx + frames]
                    self.active[i][1] += frames
                else:
                    mix[:rem] += sound[idx:]
                    self.active.pop(i)

        outdata[:] = np.tanh(mix).reshape(-1, 1) * 0.5


def string_sound(freq, duration=2.5, decay=0.992):
    n = int(duration * SAMPLE_RATE)
    N = int(SAMPLE_RATE / freq)
    buf = np.random.randn(N)
    out = np.zeros(n)

    for i in range(n):
        out[i] = buf[i % N]
        buf[i % N] = decay * 0.5 * (buf[i % N] + buf[(i + 1) % N])

    return out.astype(np.float32)


STRINGS = [
    {"x": 0.15, "note": "Low E",  "sound": string_sound(82.41)},
    {"x": 0.28, "note": "A",      "sound": string_sound(110.00)},
    {"x": 0.41, "note": "D",      "sound": string_sound(146.83)},
    {"x": 0.54, "note": "G",      "sound": string_sound(196.00)},
    {"x": 0.67, "note": "B",      "sound": string_sound(246.94)},
    {"x": 0.80, "note": "High E", "sound": string_sound(329.63)},
]

# ================= CAMERA =================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

detector = HandDetector(detectionCon=0.7, maxHands=1)

# ================= AUDIO ENGINE =================
engine = GuitarEngine()
stream = sd.OutputStream(
    channels=1,
    samplerate=SAMPLE_RATE,
    blocksize=1024,
    latency="low",
    callback=engine.callback
)
stream.start()

# ================= CONTROLS =================
prev_x = None
prev_t = time.time()

STRUM_SPEED = 1200
STRUM_COOLDOWN = 0.15
last_strum_time = 0

print("🎸 Air Guitar Ready — Press ESC to quit")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        hands, frame = detector.findHands(frame, draw=True)

        # Draw strings
        for s in STRINGS:
            x = int(s["x"] * w)
            cv2.line(frame, (x, 0), (x, h), (60, 60, 60), 1)
            cv2.putText(frame, s["note"], (x - 20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if hands:
            lm = hands[0]["lmList"]
            ix = lm[8][0]
            now = time.time()

            speed = abs(ix - prev_x) / (now - prev_t) if prev_x else 0

            if speed > STRUM_SPEED and (now - last_strum_time) > STRUM_COOLDOWN:
                for s in STRINGS:
                    if abs(ix / w - s["x"]) < 0.035:
                        engine.add(s["sound"])
                        print("🎵", s["note"])
                        last_strum_time = now
                        break

            prev_x = ix
            prev_t = now

        cv2.imshow("Air Guitar", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

except Exception as e:
    print("ERROR:", e)

finally:
    cap.release()
    stream.stop()
    cv2.destroyAllWindows()
