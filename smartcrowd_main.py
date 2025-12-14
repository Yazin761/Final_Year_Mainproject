import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from datetime import datetime
import platform

# --- MongoDB (graceful fallback if not available) ---
collection = None
client = None
try:
    from pymongo import MongoClient
    client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=1000)
    client.admin.command("ping")
    db = client['crowdguardian']
    collection = db['events']
    print("[DB] Connected to MongoDB.")
except Exception as e:
    print(f"[DB] MongoDB not available ({e}). Running without DB logging.")

# --- Sound alert setup ---
IS_WINDOWS = platform.system() == "Windows"
if not IS_WINDOWS:
    try:
        from playsound import playsound
        HAVE_PLAYSOUND = True
    except Exception:
        HAVE_PLAYSOUND = False
else:
    import winsound
    HAVE_PLAYSOUND = True  # winsound available on Windows

# --- Parameters (tweak as you like) ---
LIMIT = 1                 # Max allowed people before alert
ALERT_THRESHOLD = max(1, LIMIT - 1)  # warning color before LIMIT
LINE_POSITION = 300       # Y for exit line (downward crossing = exit)
CAM_INDEX = 0             # webcam index
CONF_THRES = 0.5          # YOLO confidence threshold
CLASS_NAME = "person"     # only track persons

# --- Load YOLO model (COCO) ---
model = YOLO("yolov8n.pt")

# --- DeepSORT tracker ---
tracker = DeepSort(
    max_age=30,                # frames to keep lost tracks
    n_init=2,                  # frames to confirm a track
    nms_max_overlap=1.0,       # generous for single-class detections
    max_cosine_distance=0.4,   # default metric threshold
    embedder="mobilenet",      # fast default; alternatives: "torchreid", etc.
    half=True
)

# --- Video capture ---
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise RuntimeError("Could not open video source. Check camera index/permissions.")

# --- State ---
prev_y_by_id = {}     # track_id -> last y centroid
seen_ids = set()      # to count entries once
entry_count = 0
exit_count = 0
alert_triggered = False

# Flashing alert control
flash_state = True
flash_counter = 0

def safe_db_insert(doc):
    if collection is None:
        return
    try:
        collection.insert_one(doc)
    except Exception as e:
        print(f"[DB] Insert failed: {e}")

def play_alert():
    if not HAVE_PLAYSOUND:
        print("[ALERT] (no sound backend available)")
        return
    try:
        if IS_WINDOWS:
            winsound.Beep(1000, 500)
        else:
            try:
                playsound('alert.mp3')
            except Exception:
                print("[ALERT] alert.mp3 not found or failed; skipping sound.")
    except Exception as e:
        print(f"[ALERT] Sound failed: {e}")

def draw_flashing_text(frame, text, position, color, thickness=2, flash_on=True):
    if flash_on:
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 1, color, thickness)

print("[INFO] Press Q or ESC to quit.")
while True:
    ok, frame = cap.read()
    if not ok:
        break

    H, W = frame.shape[:2]

    # ---------- YOLO detection (persons only) ----------
    results = model.predict(frame, verbose=False, conf=CONF_THRES)
    detections = []  # for DeepSORT: list of ( [x1,y1,x2,y2], conf, class )
    if results and len(results) > 0:
        r = results[0]
        boxes = r.boxes
        if boxes is not None and boxes.xyxy is not None:
            xyxy = boxes.xyxy.cpu().numpy()             # (N,4)
            confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.zeros((0,))
            cls = boxes.cls.cpu().numpy() if boxes.cls is not None else np.zeros((0,))

            for i in range(len(xyxy)):
                c = int(cls[i]) if len(cls) > i else -1
                name = r.names.get(c, str(c))
                if name != CLASS_NAME:
                    continue
                x1, y1, x2, y2 = xyxy[i].tolist()
                conf = float(confs[i]) if len(confs) > i else 0.0
                detections.append(([x1, y1, x2, y2], conf, name))

    # ---------- DeepSORT tracking ----------
    tracks = tracker.update_tracks(detections, frame=frame)
    person_ids = []
    curr_y_by_id = {}

    for track in tracks:
        if not track.is_confirmed():
            continue
        track_id = track.track_id
        l, t, r, b = track.to_ltrb()
        x1, y1, x2, y2 = int(l), int(t), int(r), int(b)

        # Keep IDs for counting
        person_ids.append(track_id)

        # centroid for line crossing
        cy = int((y1 + y2) / 2)
        curr_y_by_id[track_id] = cy

        # ---------- Visualization (box + ID) ----------
        # Colors based on thresholds (computed later, using current count)
        # We'll draw with green first, recolor later if over threshold
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f'ID {track_id}', (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # ---------- Entry detection (first time seen) ----------
    for tid in person_ids:
        if tid not in seen_ids:
            seen_ids.add(tid)
            entry_count += 1
            safe_db_insert({
                "person_id": int(tid),
                "event": "entry",
                "inside_estimate": len(person_ids),
                "time": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })

    # ---------- Exit detection (downward crossing over LINE_POSITION) ----------
    for tid, cy in curr_y_by_id.items():
        prev_y = prev_y_by_id.get(tid, None)
        if prev_y is not None:
            if prev_y < LINE_POSITION <= cy:
                exit_count += 1
                safe_db_insert({
                    "person_id": int(tid),
                    "event": "exit",
                    "inside_estimate": max(len(person_ids) - 1, 0),
                    "time": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                })
        prev_y_by_id[tid] = cy

    # ---------- Counts & status ----------
    person_count = len(person_ids)

    if person_count > LIMIT:
        alert_color = (0, 0, 255)  # Red
    elif person_count >= ALERT_THRESHOLD:
        alert_color = (0, 255, 255)  # Yellow
    else:
        alert_color = (0, 255, 0)  # Green

    # Re-draw the entry/exit line
    cv2.line(frame, (0, LINE_POSITION), (W, LINE_POSITION), (255, 0, 0), 2)

    # Overlay stats
    cv2.putText(frame, f'Total count: {person_count}', (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, alert_color, 2)
    cv2.putText(frame, f'Entry: {entry_count}', (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, alert_color, 2)
    cv2.putText(frame, f'Exit: {exit_count}', (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1, alert_color, 2)

    # Quit hint (UI polish)
    cv2.putText(frame, "Press Q or ESC to quit", (20, H - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Blinking alert if limit exceeded
    if person_count > LIMIT:
        draw_flashing_text(frame, 'ALERT: Limit Exceeded!', (20, 160), alert_color, 3, flash_state)
        if not alert_triggered:
            alert_triggered = True
            play_alert()
    else:
        alert_triggered = False

    # Blink control
    flash_counter += 1
    if flash_counter >= 10:
        flash_state = not flash_state
        flash_counter = 0

    cv2.imshow('SMARTCROWD GUARDIAN (YOLOv8 + DeepSORT)', frame)

    # Quit: q or ESC
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
if client is not None:
    try:
        # Optional: print recent events
        if collection is not None:
            print("\n---- Last 20 Crowd Events (MongoDB) ----")
            for event in collection.find().sort([('_id', -1)]).limit(20):
                print(event)
    except Exception as e:
        print(f"[DB] Fetch failed: {e}")
    finally:
        client.close()  # ✅ Properly close MongoDB connection  