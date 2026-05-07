# ===============================================================
# SMART CANTEEN PPE DETECTOR — v4  (detector + web dashboard)
# ---------------------------------------------------------------
# Runs two things simultaneously:
#   1. OpenCV PPE detector (local display window, press Q to quit)
#   2. Flask web server  ->  http://<your-ip>:5000
#      Login : admin / admin@234
#      Routes:
#        /           -> dashboard (charts, log, images, config)
#        /stream     -> live MJPEG camera feed
#        /console    -> live scrolling console (SSE)
#        /api/log    -> JSON scan log
#        /api/status -> JSON current detector state
#        /api/ts_config (POST)      -> update ThingSpeak write key at runtime
#        /api/ts_read_config (POST)  -> update ThingSpeak channel ID + read key
#        /api/ts_feed                -> proxy ThingSpeak feeds JSON to browser
#        /images/<f> -> serve scan snapshot images
#        /export/csv -> download log.csv
#
# Requirements:
#   pip install mediapipe opencv-python numpy requests flask
#   (RPi only) pip install RPi.GPIO
#
# ThingSpeak setup:
#   Set THINGSPEAK_WRITE_KEY  = your channel's Write API Key  (for posting scans)
#   Set THINGSPEAK_READ_KEY   = your channel's Read API Key   (for the dashboard)
#   Set THINGSPEAK_CHANNEL_ID = your numeric channel ID       (for the dashboard)
#   Or configure all three at runtime via the Config tab in the web dashboard.
#
# Files in same folder:
#   deploy.prototxt
#   res10_300x300_ssd_iter_140000.caffemodel
#   hand_landmarker.task
# ===============================================================

import cv2
import numpy as np
import time, os, csv, io, json, queue, socket, base64, threading
import mediapipe as mp
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from functools import wraps

# ── optional deps ────────────────────────────────────────────
try:
    import requests as _req
    REQUESTS_OK = True
except ImportError:
    print("[WARN] 'requests' not installed — ThingSpeak upload disabled.")
    REQUESTS_OK = False

try:
    import RPi.GPIO as GPIO
    GPIO_OK = True
except (ImportError, RuntimeError):
    GPIO_OK = False

try:
    from flask import (Flask, Response, request, redirect, url_for,
                       session, jsonify, send_from_directory)
    FLASK_OK = True
except ImportError:
    print("[WARN] flask not installed — web dashboard disabled.  pip install flask")
    FLASK_OK = False

# ---------------------------------------------------------------
# USER CONFIGURATION
# ---------------------------------------------------------------
THINGSPEAK_WRITE_KEY    = "YOUR_WRITE_API_KEY"
THINGSPEAK_READ_KEY     = ""           # PPE node Read API Key
THINGSPEAK_CHANNEL_ID   = ""           # PPE node Channel ID (numeric)

# Node 2 — Refrigerator / Hand-Wash combined channel
THINGSPEAK_WRITE_KEY2   = "YOUR_NODE2_WRITE_KEY"  # from refridgeratornode.ino
THINGSPEAK_READ_KEY2    = ""           # fill in Read API Key for node 2
THINGSPEAK_CHANNEL_ID2  = "YOUR_CHANNEL_ID"   # from screenshot / .ino file

THINGSPEAK_URL          = "https://api.thingspeak.com/update"
THINGSPEAK_FEED_URL     = "https://api.thingspeak.com/channels/{channel_id}/feeds.json"

WEB_HOST     = "0.0.0.0"
WEB_PORT     = 5000
WEB_USER     = "YOUR_USERNAME"
WEB_PASS     = "YOUR_PASSWORD"
SECRET_KEY   = "your_secret_key"

GPIO_GREEN     = 17
GPIO_RED       = 27
LED_ON_SECONDS = 4

IMAGE_DIR = "images"
CSV_FILE  = os.path.join(IMAGE_DIR, "log.csv")

SCAN_DURATION      = 2.5
RESULT_DURATION    = 4.0
FACE_LATCH_TIMEOUT = 3.0
# ---------------------------------------------------------------

# ── GPIO init ────────────────────────────────────────────────
if GPIO_OK:
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup(GPIO_GREEN, GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(GPIO_RED,   GPIO.OUT, initial=GPIO.LOW)
else:
    print("[GPIO] RPi.GPIO not available — LED control disabled.")

os.makedirs(IMAGE_DIR, exist_ok=True)
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as _f:
        csv.writer(_f).writerow(["timestamp","status","mask","gloves","image_file"])

# ---------------------------------------------------------------
# SHARED STATE  (written by detector thread, read by web thread)
# ---------------------------------------------------------------
_lock            = threading.Lock()
_latest_frame    = None   # JPEG bytes of the latest annotated frame
_detector_status = {      # live detector info exposed via /api/status
    "state":        "starting",
    "face":         False,
    "hands":        0,
    "mask":         False,
    "gloves":       False,
    "compliant":    None,
    "fps":          0,
    "scan_pct":     0,
    "ts_key":       THINGSPEAK_WRITE_KEY,
    "ts_read_key":  THINGSPEAK_READ_KEY,
    "ts_channel":   THINGSPEAK_CHANNEL_ID,
    "ts_read_key2": THINGSPEAK_READ_KEY2,
    "ts_channel2":  THINGSPEAK_CHANNEL_ID2,
}

# Console log ring-buffer + SSE subscriber queues
_console_log  = []          # last 500 lines
_console_subs = []          # list of queue.Queue, one per connected browser tab
_console_lock = threading.Lock()

def _con(msg: str):
    """Print to terminal AND push to all SSE subscribers."""
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with _console_lock:
        _console_log.append(line)
        if len(_console_log) > 500:
            _console_log.pop(0)
        dead = []
        for q in _console_subs:
            try:
                q.put_nowait(line)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _console_subs.remove(q)

# ---------------------------------------------------------------
# LOGGING HELPERS
# ---------------------------------------------------------------
def _thingspeak_upload(compliant, mask_ok, gloves_ok):
    key = _detector_status["ts_key"]
    if not REQUESTS_OK or key == "YOUR_WRITE_API_KEY_HERE":
        _con("[ThingSpeak] Skipped — key not configured.")
        return
    try:
        payload = {"api_key": key, "field1": int(compliant),
                   "field2": int(mask_ok), "field3": int(gloves_ok)}
        r = _req.get(THINGSPEAK_URL, params=payload, timeout=8)
        if r.status_code == 200 and r.text.strip() != "0":
            _con(f"[ThingSpeak] entry {r.text.strip()} posted  "
                 f"compliant={int(compliant)} mask={int(mask_ok)} gloves={int(gloves_ok)}")
        else:
            _con(f"[ThingSpeak] response: {r.status_code} / {r.text.strip()}")
    except Exception as e:
        _con(f"[ThingSpeak] error: {e}")

def _led_flash(compliant):
    if not GPIO_OK:
        return
    pin_on  = GPIO_GREEN if compliant else GPIO_RED
    pin_off = GPIO_RED   if compliant else GPIO_GREEN
    GPIO.output(pin_off, GPIO.LOW)
    GPIO.output(pin_on,  GPIO.HIGH)
    time.sleep(LED_ON_SECONDS)
    GPIO.output(pin_on, GPIO.LOW)

def log_scan_result(frame_snapshot, compliant, mask_ok, gloves_ok):
    ts     = datetime.now()
    ts_str = ts.strftime("%Y%m%d_%H%M%S")
    ts_iso = ts.isoformat(timespec="seconds")
    status = "COMPLIANT" if compliant else "NON-COMPLIANT"
    img_name = f"{ts_str}_{status}.jpg"
    img_path = os.path.join(IMAGE_DIR, img_name)
    cv2.imwrite(img_path, frame_snapshot)
    _con(f"[Log] Image  -> {img_path}")
    with open(CSV_FILE, "a", newline="") as f:
        csv.writer(f).writerow([ts_iso, status, int(mask_ok), int(gloves_ok), img_name])
    _con(f"[Log] CSV    -> {ts_iso}  {status}  mask={int(mask_ok)}  gloves={int(gloves_ok)}")
    threading.Thread(target=_thingspeak_upload, args=(compliant, mask_ok, gloves_ok), daemon=True).start()
    threading.Thread(target=_led_flash, args=(compliant,), daemon=True).start()

# ---------------------------------------------------------------
# COLOURS / CONSTANTS (OpenCV BGR)
# ---------------------------------------------------------------
C_WHITE  = (240, 240, 240)
C_YELLOW = (0,   220, 255)
C_GREEN  = (50,  230,  80)
C_RED    = (60,   60, 220)
C_CYAN   = (200, 220,   0)
C_DARK   = (30,   30,  40)
C_ACCENT = (0,   180, 255)

ST_WAIT_FACE  = "STEP 1"
ST_WAIT_HANDS = "STEP 2"
ST_SCANNING   = "STEP 3"
ST_RESULT     = "STEP 4"

# ---------------------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------------------
net = cv2.dnn.readNetFromCaffe("deploy.prototxt",
                                "res10_300x300_ssd_iter_140000.caffemodel")
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options, num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5)
hand_detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ---------------------------------------------------------------
# DETECTION FUNCTIONS
# ---------------------------------------------------------------
def detect_face(frame):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame,(300,300)),1.0,(300,300),(104,177,123))
    net.setInput(blob)
    out = net.forward()
    best, best_conf = None, 0
    for i in range(out.shape[2]):
        conf = out[0,0,i,2]
        if conf > 0.45 and conf > best_conf:
            box = out[0,0,i,3:7] * np.array([w,h,w,h])
            x1,y1,x2,y2 = box.astype(int)
            x1,y1 = max(0,x1),max(0,y1)
            x2,y2 = min(w-1,x2),min(h-1,y2)
            best = (x1,y1,x2-x1,y2-y1)
            best_conf = conf
    return best

def detect_mask(frame, face):
    if face is None: return False, 0.0
    x,y,w,h = face
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(4,4)).apply(l)
    frame_eq = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
    lower_roi  = frame_eq[y+int(h*.48):y+h, x:x+w]
    bridge_roi = frame_eq[y+int(h*.32):y+int(h*.52), x:x+w]
    if lower_roi.size==0 or bridge_roi.size==0: return False, 0.0
    def cmap(roi):
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        skin  = cv2.inRange(hsv,np.array([0,18,50]),np.array([22,220,255]))
        skin |= cv2.inRange(hsv,np.array([155,12,60]),np.array([179,220,255]))
        skin_d = cv2.dilate(skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)), iterations=1)
        c  = cv2.inRange(hsv,np.array([88,25,35]),np.array([138,255,255]))
        c |= cv2.inRange(hsv,np.array([0,0,140]),np.array([179,40,255]))
        c |= cv2.inRange(hsv,np.array([0,0,0]),np.array([179,80,70]))
        c |= cv2.inRange(hsv,np.array([140,25,55]),np.array([179,220,230]))
        c |= cv2.inRange(hsv,np.array([72,25,35]),np.array([98,220,210]))
        c |= cv2.inRange(hsv,np.array([18,25,60]),np.array([38,220,230]))
        c = cv2.bitwise_and(c, cv2.bitwise_not(skin_d))
        return cv2.morphologyEx(c, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT,(7,4)))
    lm = cmap(lower_roi);  bm = cmap(bridge_roi)
    lr = np.count_nonzero(lm) / max(lower_roi.shape[0]*lower_roi.shape[1],1)
    br = np.count_nonzero(bm) / max(bridge_roi.shape[0]*bridge_roi.shape[1],1)
    cnts,_ = cv2.findContours(lm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    wide = any(cv2.boundingRect(c)[2] >= w*.35 for c in cnts) if cnts else False
    return (lr>0.15 and br>0.03 and wide), round(lr*.6+br*.4, 3)

def detect_glove(frame, box):
    x,y,w,h = box
    roi = frame[y:y+h, x:x+w]
    if roi.size==0: return False,0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total = roi.shape[0]*roi.shape[1]
    skin  = cv2.inRange(hsv,np.array([0,20,55]),np.array([22,220,255]))
    skin |= cv2.inRange(hsv,np.array([155,12,55]),np.array([179,220,255]))
    if np.count_nonzero(skin)/total > 0.30: return False, 0.05
    c  = cv2.inRange(hsv,np.array([88,35,35]),np.array([138,255,255]))
    c |= cv2.inRange(hsv,np.array([0,0,155]),np.array([179,40,255]))
    c |= cv2.inRange(hsv,np.array([0,0,0]),np.array([179,110,65]))
    c |= cv2.inRange(hsv,np.array([125,30,35]),np.array([155,220,200]))
    c |= cv2.inRange(hsv,np.array([55,30,30]),np.array([90,220,200]))
    c |= cv2.inRange(hsv,np.array([0,20,80]),np.array([18,160,220]))
    ratio = np.count_nonzero(c)/total
    return ratio>0.38, round(ratio,3)

GLOVE_BLOB_MIN_AREA = 2000
GLOVE_BLOB_MAX_AREA = 60000
GLOVE_ASPECT_MIN    = 0.3
GLOVE_ASPECT_MAX    = 3.5

def find_glove_blobs_colour(frame, face_box=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    c  = cv2.inRange(hsv,np.array([88,35,35]),np.array([138,255,255]))
    c |= cv2.inRange(hsv,np.array([0,0,155]),np.array([179,40,255]))
    c |= cv2.inRange(hsv,np.array([0,0,0]),np.array([179,110,65]))
    c |= cv2.inRange(hsv,np.array([125,30,35]),np.array([155,220,200]))
    c |= cv2.inRange(hsv,np.array([55,30,30]),np.array([90,220,200]))
    c |= cv2.inRange(hsv,np.array([0,20,80]),np.array([18,160,220]))
    c = cv2.morphologyEx(c, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    c = cv2.morphologyEx(c, cv2.MORPH_OPEN,  cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    face_excl = None
    if face_box:
        fx,fy,fw,fh = face_box
        mx,my = int(fw*.20),int(fh*.20)
        face_excl = (fx-mx, fy-my, fw+2*mx, fh+2*my)
    cnts,_ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H,W = frame.shape[:2]; boxes=[]
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if not (GLOVE_BLOB_MIN_AREA<=area<=GLOVE_BLOB_MAX_AREA): continue
        bx,by,bw,bh = cv2.boundingRect(cnt)
        if not (GLOVE_ASPECT_MIN<=bw/max(bh,1)<=GLOVE_ASPECT_MAX): continue
        if face_excl:
            ex,ey,ew,eh = face_excl
            cx2,cy2 = bx+bw//2, by+bh//2
            if ex<=cx2<=ex+ew and ey<=cy2<=ey+eh: continue
        pad=8
        boxes.append((max(bx-pad,0),max(by-pad,0),
                       min(bw+2*pad,W-bx),min(bh+2*pad,H-by)))
    return boxes

def merge_hand_boxes(mp_boxes, colour_boxes, iou_thresh=0.25):
    def iou(a,b):
        ax,ay,aw,ah=a; bx,by,bw,bh=b
        ix=max(ax,bx); iy=max(ay,by)
        ix2=min(ax+aw,bx+bw); iy2=min(ay+ah,by+bh)
        if ix2<=ix or iy2<=iy: return 0.0
        inter=(ix2-ix)*(iy2-iy)
        return inter/(aw*ah+bw*bh-inter)
    merged=list(mp_boxes)
    for cb in colour_boxes:
        if not any(iou(cb,mb)>iou_thresh for mb in merged):
            merged.append(cb)
    return merged

# ---------------------------------------------------------------
# DRAWING HELPERS
# ---------------------------------------------------------------
def alpha_rect(img,x1,y1,x2,y2,color,alpha=0.55):
    ov=img.copy(); cv2.rectangle(ov,(x1,y1),(x2,y2),color,-1)
    cv2.addWeighted(ov,alpha,img,1-alpha,0,img)

def corner_rect(img,x,y,w,h,color,t=2,l=18):
    for p in [((x,y+l),(x,y),(x+l,y)),((x+w-l,y),(x+w,y),(x+w,y+l)),
              ((x+w,y+h-l),(x+w,y+h),(x+w-l,y+h)),((x+l,y+h),(x,y+h),(x,y+h-l))]:
        cv2.polylines(img,[np.array(p)],False,color,t,cv2.LINE_AA)

def centered_text(img,text,cy,scale,color,thickness=2,font=cv2.FONT_HERSHEY_DUPLEX):
    W=img.shape[1]; (tw,th),_=cv2.getTextSize(text,font,scale,thickness)
    cv2.putText(img,text,((W-tw)//2,cy+th//2),font,scale,color,thickness,cv2.LINE_AA)

def progress_bar(img,x,y,w,h,ratio,bg=(50,50,60),fg=C_ACCENT):
    cv2.rectangle(img,(x,y),(x+w,y+h),bg,-1)
    fill=int(w*min(ratio,1.0))
    if fill>0: cv2.rectangle(img,(x,y),(x+fill,y+h),fg,-1)
    cv2.rectangle(img,(x,y),(x+w,y+h),C_WHITE,1)

def tick(img,cx,cy,r,color):
    cv2.circle(img,(cx,cy),r,color,-1,cv2.LINE_AA)
    cv2.circle(img,(cx,cy),r,C_WHITE,2,cv2.LINE_AA)
    cv2.line(img,(cx-r//3,cy),(cx-r//10,cy+r//3),C_WHITE,2,cv2.LINE_AA)
    cv2.line(img,(cx-r//10,cy+r//3),(cx+r//3,cy-r//3),C_WHITE,2,cv2.LINE_AA)

def cross(img,cx,cy,r,color):
    cv2.circle(img,(cx,cy),r,color,-1,cv2.LINE_AA)
    cv2.circle(img,(cx,cy),r,C_WHITE,2,cv2.LINE_AA)
    d=r//3
    cv2.line(img,(cx-d,cy-d),(cx+d,cy+d),C_WHITE,2,cv2.LINE_AA)
    cv2.line(img,(cx+d,cy-d),(cx-d,cy+d),C_WHITE,2,cv2.LINE_AA)

# ---------------------------------------------------------------
# WEB DASHBOARD (Flask)
# ---------------------------------------------------------------
def _get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]; s.close(); return ip
    except Exception:
        return "127.0.0.1"

if FLASK_OK:
    app = Flask(__name__, static_folder=None)
    app.secret_key = SECRET_KEY

    def login_required(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if not session.get("logged_in"):
                return redirect(url_for("login"))
            return f(*args, **kwargs)
        return decorated

    # ── login / logout ────────────────────────────────────────
    @app.route("/login", methods=["GET","POST"])
    def login():
        err = ""
        if request.method == "POST":
            if (request.form.get("username") == WEB_USER and
                    request.form.get("password") == WEB_PASS):
                session["logged_in"] = True
                return redirect(url_for("dashboard"))
            err = "Invalid credentials"
        return Response(_LOGIN_HTML.replace("{{ERR}}", err), mimetype="text/html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    # ── main dashboard ────────────────────────────────────────
    @app.route("/")
    @login_required
    def dashboard():
        return Response(_DASHBOARD_HTML, mimetype="text/html")

    # ── MJPEG stream ─────────────────────────────────────────
    @app.route("/stream")
    @login_required
    def stream():
        def gen():
            while True:
                with _lock:
                    jpg = _latest_frame
                if jpg is not None:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.04)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    # ── SSE console ───────────────────────────────────────────
    @app.route("/console")
    @login_required
    def console_stream():
        q = queue.Queue(maxsize=200)
        with _console_lock:
            _console_subs.append(q)
            history = list(_console_log[-100:])
        def gen():
            for line in history:
                yield f"data: {json.dumps(line)}\n\n"
            while True:
                try:
                    line = q.get(timeout=25)
                    yield f"data: {json.dumps(line)}\n\n"
                except queue.Empty:
                    yield ": ping\n\n"
        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

    # ── JSON APIs ─────────────────────────────────────────────
    @app.route("/api/status")
    @login_required
    def api_status():
        with _lock:
            return jsonify(dict(_detector_status))

    @app.route("/api/log")
    @login_required
    def api_log():
        rows = []
        try:
            with open(CSV_FILE, newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
        except FileNotFoundError:
            pass
        return jsonify(rows)

    @app.route("/api/ts_config", methods=["POST"])
    @login_required
    def api_ts_config():
        data = request.get_json(force=True)
        key = (data.get("key") or "").strip()
        if key:
            _detector_status["ts_key"] = key
            _con(f"[Config] ThingSpeak write key updated via web UI")
            return jsonify({"ok": True})
        return jsonify({"ok": False, "error": "empty key"}), 400

    @app.route("/api/ts_read_config", methods=["POST"])
    @login_required
    def api_ts_read_config():
        data = request.get_json(force=True)
        read_key = (data.get("read_key") or "").strip()
        channel  = (data.get("channel")  or "").strip()
        if not read_key and not channel:
            return jsonify({"ok": False, "error": "provide read_key and/or channel"}), 400
        if read_key:
            _detector_status["ts_read_key"] = read_key
        if channel:
            _detector_status["ts_channel"] = channel
        _con(f"[Config] ThingSpeak read config updated: channel={_detector_status['ts_channel']}")
        return jsonify({"ok": True})

    @app.route("/api/ts_feed")
    @login_required
    def api_ts_feed():
        """Proxy ThingSpeak feeds to the browser, adding CORS-safe JSON."""
        channel  = _detector_status.get("ts_channel", "").strip()
        read_key = _detector_status.get("ts_read_key", "").strip()
        if not channel:
            return jsonify({"error": "channel_id not configured"}), 400
        results = request.args.get("results", "8000")
        url = THINGSPEAK_FEED_URL.format(channel_id=channel)
        params = {"results": results}
        if read_key:
            params["api_key"] = read_key
        try:
            r = _req.get(url, params=params, timeout=15)
            return Response(r.content, status=r.status_code, mimetype="application/json")
        except Exception as e:
            return jsonify({"error": str(e)}), 502

    @app.route("/api/ts_read_config2", methods=["POST"])
    @login_required
    def api_ts_read_config2():
        data = request.get_json(force=True)
        read_key = (data.get("read_key") or "").strip()
        channel  = (data.get("channel")  or "").strip()
        if not read_key and not channel:
            return jsonify({"ok": False, "error": "provide read_key and/or channel"}), 400
        if read_key:
            _detector_status["ts_read_key2"] = read_key
        if channel:
            _detector_status["ts_channel2"] = channel
        _con(f"[Config] ThingSpeak node-2 read config updated: channel={_detector_status['ts_channel2']}")
        return jsonify({"ok": True})

    @app.route("/api/ts_feed2")
    @login_required
    def api_ts_feed2():
        """Proxy ThingSpeak node-2 (fridge/handwash) feeds."""
        channel  = _detector_status.get("ts_channel2", "").strip()
        read_key = _detector_status.get("ts_read_key2", "").strip()
        if not channel:
            return jsonify({"error": "node2 channel_id not configured"}), 400
        results = request.args.get("results", "8000")
        url = THINGSPEAK_FEED_URL.format(channel_id=channel)
        params = {"results": results}
        if read_key:
            params["api_key"] = read_key
        try:
            r = _req.get(url, params=params, timeout=15)
            return Response(r.content, status=r.status_code, mimetype="application/json")
        except Exception as e:
            return jsonify({"error": str(e)}), 502

    @app.route("/images/<path:fname>")
    @login_required
    def serve_image(fname):
        return send_from_directory(os.path.abspath(IMAGE_DIR), fname)

    @app.route("/export/csv")
    @login_required
    def export_csv():
        try:
            with open(CSV_FILE, "r") as f:
                data = f.read()
        except FileNotFoundError:
            data = "timestamp,status,mask,gloves,image_file\n"
        return Response(data, mimetype="text/csv",
                        headers={"Content-Disposition":
                                 "attachment; filename=ppe_log.csv"})

    def start_web():
        ip = _get_local_ip()
        _con(f"[Web] Dashboard -> http://{ip}:{WEB_PORT}  (login: {WEB_USER} / {WEB_PASS})")
        import logging; logging.getLogger("werkzeug").setLevel(logging.ERROR)
        app.run(host=WEB_HOST, port=WEB_PORT, threaded=True, use_reloader=False)

# ---------------------------------------------------------------
# HTML TEMPLATES (embedded, no external files needed)
# ---------------------------------------------------------------
_LOGIN_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<title>PPE Dashboard Login</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0f1117;display:flex;align-items:center;justify-content:center;height:100vh;font-family:system-ui,sans-serif}
.box{background:#1a1d27;border:1px solid #2a2d3e;border-radius:12px;padding:2.5rem;width:340px}
h2{color:#e0e0e0;font-size:1.2rem;margin-bottom:0.4rem}
p.sub{color:#666;font-size:.85rem;margin-bottom:1.8rem}
label{display:block;font-size:.8rem;color:#888;margin-bottom:.3rem;margin-top:1rem}
input{width:100%;background:#0f1117;border:1px solid #2a2d3e;border-radius:6px;padding:.6rem .8rem;color:#e0e0e0;font-size:.9rem;outline:none}
input:focus{border-color:#4a9eff}
button{width:100%;margin-top:1.5rem;padding:.7rem;background:#1e6fd9;border:none;border-radius:6px;color:#fff;font-size:.95rem;cursor:pointer}
button:hover{background:#2580f0}
.err{color:#f87171;font-size:.85rem;margin-top:.8rem;text-align:center}
.brand{display:flex;align-items:center;gap:.6rem;margin-bottom:1.5rem}
.dot{width:10px;height:10px;border-radius:50%;background:#1e6fd9}
</style></head><body>
<div class="box">
  <div class="brand"><div class="dot"></div><span style="color:#4a9eff;font-weight:600;font-size:.9rem">SMART CANTEEN PPE</span></div>
  <h2>Admin Dashboard</h2>
  <p class="sub">Sign in to access the control panel</p>
  <form method="POST">
    <label>Username</label><input name="username" placeholder="admin" autofocus>
    <label>Password</label><input name="password" type="password" placeholder="••••••••">
    <button type="submit">Sign in</button>
  </form>
  <div class="err">{{ERR}}</div>
</div></body></html>"""

_DASHBOARD_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Smart Canteen — Control Centre</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{--bg:#0f1117;--bg2:#1a1d27;--bg3:#12151e;--border:#2a2d3e;--text:#c8cdd8;--dim:#666;--acc:#4a9eff;--green:#4ade80;--red:#f87171;--yellow:#facc15;--orange:#fb923c;--purple:#c084fc}
body{background:var(--bg);color:var(--text);font-family:system-ui,sans-serif;font-size:14px}
header{background:var(--bg2);border-bottom:1px solid var(--border);padding:.65rem 1.5rem;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:100}
.brand{display:flex;align-items:center;gap:.5rem;color:var(--acc);font-weight:700;font-size:.95rem;letter-spacing:.02em}
.dot{width:9px;height:9px;border-radius:50%;background:var(--acc)}
nav{display:flex;align-items:center;flex-wrap:wrap;gap:2px}
nav a{color:var(--dim);text-decoration:none;padding:.3rem .75rem;border-radius:5px;font-size:.82rem;transition:background .15s}
nav a:hover{background:var(--bg3);color:var(--text)}
nav a.active{background:#1e3a5f;color:var(--acc);font-weight:600}
.logout{color:var(--red)!important}
main{max-width:1400px;margin:0 auto;padding:1.25rem 1rem}
.pane{display:none}.pane.active{display:block}

/* ── Cards ── */
.card{background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:1rem;margin-bottom:1rem}
.card-title{font-size:.72rem;color:var(--dim);text-transform:uppercase;letter-spacing:.07em;margin-bottom:.8rem;display:flex;align-items:center;gap:.4rem}
.card-title .dot2{width:6px;height:6px;border-radius:50%}

/* ── Grids ── */
.g2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.g3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px}
.g4{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
@media(max-width:900px){.g4{grid-template-columns:repeat(2,1fr)}.g3{grid-template-columns:1fr 1fr}}
@media(max-width:600px){.g2,.g3,.g4{grid-template-columns:1fr}}

/* ── Metric tiles ── */
.metric{background:var(--bg2);border:1px solid var(--border);border-radius:8px;padding:.75rem 1rem}
.metric .lbl{font-size:.72rem;color:var(--dim);margin-bottom:3px}
.metric .val{font-size:1.55rem;font-weight:700;color:#e0e0e0;line-height:1.1}
.metric .sub{font-size:.7rem;color:var(--dim);margin-top:3px}
.metric.g{border-left:3px solid var(--green)}.metric.g .val{color:var(--green)}
.metric.r{border-left:3px solid var(--red)}.metric.r .val{color:var(--red)}
.metric.b{border-left:3px solid var(--acc)}.metric.b .val{color:var(--acc)}
.metric.y{border-left:3px solid var(--yellow)}.metric.y .val{color:var(--yellow)}
.metric.o{border-left:3px solid var(--orange)}.metric.o .val{color:var(--orange)}
.metric.p{border-left:3px solid var(--purple)}.metric.p .val{color:var(--purple)}

/* ── Charts ── */
.chart-wrap{position:relative;width:100%}
.ch200{height:200px}.ch160{height:160px}.ch140{height:140px}

/* ── Status bar ── */
.sbar{display:flex;gap:10px;flex-wrap:wrap;background:var(--bg3);border-radius:6px;padding:.45rem .8rem;margin-bottom:.9rem;font-size:.78rem;border:1px solid var(--border)}
.sbi{display:flex;align-items:center;gap:5px}
.sbi .k{color:#444}.sbi .v{color:var(--text);font-weight:500}

/* ── Badges ── */
.badge{display:inline-block;padding:2px 8px;border-radius:99px;font-size:.7rem;font-weight:700;letter-spacing:.03em}
.ok{background:#14532d;color:var(--green)}.bad{background:#450a0a;color:var(--red)}
.warn{background:#422006;color:var(--orange)}.wait{background:#1e293b;color:#64748b}
.badge-dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:3px}

/* ── Table ── */
table{width:100%;border-collapse:collapse;font-size:.79rem}
th{text-align:left;color:var(--dim);font-weight:500;padding:6px 8px;border-bottom:1px solid var(--border);white-space:nowrap}
td{padding:6px 8px;border-bottom:1px solid #1e2130;color:var(--text);white-space:nowrap}
tr:last-child td{border-bottom:none}
tr:hover td{background:#1a1f2e}

/* ── Stream ── */
.stream-wrap{background:#000;border-radius:8px;overflow:hidden}
.stream-wrap img{width:100%;display:block;max-height:420px;object-fit:contain}

/* ── Inputs / buttons ── */
input[type=text],input[type=password]{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:.4rem .65rem;color:#e0e0e0;font-size:.83rem;outline:none}
input:focus{border-color:var(--acc)}
.btn{background:#1e6fd9;border:none;border-radius:6px;padding:.4rem .95rem;color:#fff;font-size:.82rem;cursor:pointer;white-space:nowrap}
.btn:hover{background:#2580f0}
.btn.sec{background:var(--bg2);border:1px solid var(--border);color:var(--text)}
.btn.sec:hover{background:var(--bg3)}
.btn.sm{padding:.28rem .65rem;font-size:.75rem}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:.7rem}
.lbl-sm{font-size:.77rem;color:var(--dim);white-space:nowrap}

/* ── Console ── */
.console-box{background:#0a0c12;border:1px solid var(--border);border-radius:8px;height:340px;overflow-y:auto;padding:.75rem;font-family:monospace;font-size:.77rem;line-height:1.65}
.console-box p{margin:0;white-space:pre-wrap;word-break:break-all}
.console-box .info{color:#94a3b8}.console-box .warn{color:var(--yellow)}
.console-box .ok{color:var(--green)}.console-box .err{color:var(--red)}

/* ── Images ── */
.img-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:10px}
.img-card{background:var(--bg2);border:1px solid var(--border);border-radius:8px;overflow:hidden;cursor:pointer}
.img-card img{width:100%;height:90px;object-fit:cover;display:block}
.img-meta{padding:5px 8px}
.img-ts{font-size:.67rem;color:var(--dim)}
.img-st{font-size:.74rem;font-weight:600;margin-top:1px}
.img-st.ok-c{color:var(--green)}.img-st.bad-c{color:var(--red)}
.lb-overlay{position:fixed;inset:0;background:rgba(0,0,0,.85);z-index:999;display:flex;align-items:center;justify-content:center}
.lb-overlay img{max-width:92%;max-height:88vh;border-radius:8px}
.lb-close{position:absolute;top:14px;right:18px;color:#fff;font-size:24px;cursor:pointer}

/* ── Section headers ── */
.sec-head{font-size:.78rem;font-weight:600;color:#888;text-transform:uppercase;letter-spacing:.08em;margin:1rem 0 .6rem;display:flex;align-items:center;gap:.5rem}
.sec-head::after{content:'';flex:1;height:1px;background:var(--border)}

/* ── Alert pill ── */
.alert-pill{background:#450a0a;border:1px solid #7f1d1d;color:var(--red);border-radius:6px;padding:.4rem .8rem;font-size:.78rem;margin-bottom:.75rem;display:none}
.alert-pill.show{display:block}

/* ── Node status card ── */
.node-card{background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:.9rem 1rem;display:flex;flex-direction:column;gap:.4rem}
.node-title{font-size:.8rem;font-weight:600;color:#e0e0e0}
.node-sub{font-size:.72rem;color:var(--dim)}
.node-stat{display:flex;justify-content:space-between;font-size:.78rem;margin-top:.3rem}
.node-stat .k{color:var(--dim)}.node-stat .v{font-weight:600}

/* ── Live gauge numbers ── */
.gauge-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(90px,1fr));gap:8px;margin-bottom:.9rem}
.gauge{background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:.5rem .7rem;text-align:center}
.gauge .gv{font-size:1.3rem;font-weight:700;line-height:1.1}
.gauge .gl{font-size:.68rem;color:var(--dim);margin-top:2px}

/* ── Period selector ── */
.period-sel{display:flex;gap:4px;margin-bottom:.75rem}
.period-sel button{background:var(--bg3);border:1px solid var(--border);color:var(--dim);border-radius:4px;padding:.25rem .6rem;font-size:.75rem;cursor:pointer}
.period-sel button.on{background:#1e3a5f;color:var(--acc);border-color:var(--acc)}

/* ── Violation list ── */
.vlist{max-height:220px;overflow-y:auto}
.vitem{display:flex;justify-content:space-between;align-items:center;padding:.35rem .5rem;border-bottom:1px solid var(--border);font-size:.77rem}
.vitem:last-child{border:none}
.vitem .vts{color:var(--dim);font-size:.7rem}
</style></head><body>

<header>
  <div class="brand"><div class="dot"></div>Smart Canteen Control Centre</div>
  <nav>
    <a href="#" class="active" id="nav-overview" onclick="showTab('overview',this)">Overview</a>
    <a href="#" id="nav-live"     onclick="showTab('live',this)">📷 Live PPE</a>
    <a href="#" id="nav-ppe"      onclick="showTab('ppe',this)">🧤 PPE Node</a>
    <a href="#" id="nav-fridge"   onclick="showTab('fridge',this)">🌡️ Fridge Node</a>
    <a href="#" id="nav-handwash" onclick="showTab('handwash',this)">🫧 Hand-Wash Node</a>
    <a href="#" id="nav-log"      onclick="showTab('log',this)">Log</a>
    <a href="#" id="nav-images"   onclick="showTab('images',this)">Images</a>
    <a href="#" id="nav-console"  onclick="showTab('console',this)">Console</a>
    <a href="#" id="nav-config"   onclick="showTab('config',this)">Config</a>
    <a href="/logout" class="logout">Sign out</a>
  </nav>
</header>
<main>

<!-- ═══════════════════════════════════════════════════════════ -->
<!-- OVERVIEW TAB                                               -->
<!-- ═══════════════════════════════════════════════════════════ -->
<div id="pane-overview" class="pane active">
  <div id="ov-alert" class="alert-pill"></div>

  <div class="sec-head">Node Status</div>
  <div class="g3" style="margin-bottom:1rem">
    <div class="node-card">
      <div class="node-title">📷 PPE Detector</div>
      <div class="node-sub">Local camera + ThingSpeak ch. 1</div>
      <div class="node-stat"><span class="k">State</span><span class="v" id="ov-ppe-state">—</span></div>
      <div class="node-stat"><span class="k">Last result</span><span id="ov-ppe-result"></span></div>
      <div class="node-stat"><span class="k">Today scans</span><span class="v" id="ov-ppe-today">—</span></div>
      <div class="node-stat"><span class="k">Compliance rate</span><span class="v" id="ov-ppe-rate">—</span></div>
    </div>
    <div class="node-card">
      <div class="node-title">🌡️ Refrigerator Node</div>
      <div class="node-sub">ESP32 · ch. """ + str(THINGSPEAK_CHANNEL_ID2) + """</div>
      <div class="node-stat"><span class="k">Temperature</span><span class="v" id="ov-fr-temp">—</span></div>
      <div class="node-stat"><span class="k">Humidity</span><span class="v" id="ov-fr-hum">—</span></div>
      <div class="node-stat"><span class="k">Status</span><span id="ov-fr-status"></span></div>
      <div class="node-stat"><span class="k">Violations today</span><span class="v" id="ov-fr-viol">—</span></div>
    </div>
    <div class="node-card">
      <div class="node-title">🫧 Hand-Wash Node</div>
      <div class="node-sub">ESP32 · ch. """ + str(THINGSPEAK_CHANNEL_ID2) + """</div>
      <div class="node-stat"><span class="k">Hand detected</span><span id="ov-hw-det"></span></div>
      <div class="node-stat"><span class="k">Washes today</span><span class="v" id="ov-hw-today">—</span></div>
      <div class="node-stat"><span class="k">Avg duration</span><span class="v" id="ov-hw-avgdur">—</span></div>
      <div class="node-stat"><span class="k">Air quality (MQ135)</span><span class="v" id="ov-hw-mq">—</span></div>
    </div>
  </div>

  <div class="sec-head">Live Sensor Readings</div>
  <div class="gauge-row" id="ov-gauges">
    <div class="gauge"><div class="gv" id="g-temp" style="color:#fb923c">—</div><div class="gl">Temp (°C)</div></div>
    <div class="gauge"><div class="gv" id="g-hum"  style="color:#4a9eff">—</div><div class="gl">Humidity %</div></div>
    <div class="gauge"><div class="gv" id="g-mq135" style="color:#c084fc">—</div><div class="gl">MQ135</div></div>
    <div class="gauge"><div class="gv" id="g-mq136" style="color:#f87171">—</div><div class="gl">MQ136</div></div>
    <div class="gauge"><div class="gv" id="g-mq137" style="color:#facc15">—</div><div class="gl">MQ137</div></div>
    <div class="gauge"><div class="gv" id="g-hwcount" style="color:#4ade80">—</div><div class="gl">Wash Count</div></div>
    <div class="gauge"><div class="gv" id="g-hwdur" style="color:#4ade80">—</div><div class="gl">Wash Dur (s)</div></div>
    <div class="gauge"><div class="gv" id="g-alert" style="color:#f87171">—</div><div class="gl">Fridge Alert</div></div>
  </div>

  <div class="g2">
    <div class="card">
      <div class="card-title"><span class="dot2" style="background:#4ade80"></span>PPE Summary (all time)</div>
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px">
        <div class="metric b"><div class="lbl">Total scans</div><div class="val" id="ov-ps-total">—</div></div>
        <div class="metric g"><div class="lbl">Compliant</div><div class="val" id="ov-ps-ok">—</div><div class="sub" id="ov-ps-rate"></div></div>
        <div class="metric r"><div class="lbl">Violations</div><div class="val" id="ov-ps-bad">—</div></div>
        <div class="metric b"><div class="lbl">Mask pass</div><div class="val" id="ov-ps-mask">—</div></div>
        <div class="metric b"><div class="lbl">Glove pass</div><div class="val" id="ov-ps-glove">—</div></div>
        <div class="metric"><div class="lbl">Last scan</div><div class="val" id="ov-ps-last" style="font-size:.9rem">—</div></div>
      </div>
    </div>
    <div class="card">
      <div class="card-title"><span class="dot2" style="background:#fb923c"></span>Fridge + Hand-Wash Summary</div>
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px">
        <div class="metric o"><div class="lbl">Avg Temp</div><div class="val" id="ov-fr-avgt">—</div></div>
        <div class="metric b"><div class="lbl">Avg Humidity</div><div class="val" id="ov-fr-avgh">—</div></div>
        <div class="metric r"><div class="lbl">Fridge violations</div><div class="val" id="ov-fr-vtotal">—</div></div>
        <div class="metric g"><div class="lbl">Total washes</div><div class="val" id="ov-hw-total">—</div></div>
        <div class="metric b"><div class="lbl">Avg wash dur</div><div class="val" id="ov-hw-avgdur2">—</div></div>
        <div class="metric p"><div class="lbl">Washes today</div><div class="val" id="ov-hw-td">—</div></div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Recent Violations</div>
    <div class="vlist" id="ov-violations"><p style="color:var(--dim);font-size:.8rem">Loading…</p></div>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════ -->
<!-- LIVE PPE TAB                                               -->
<!-- ═══════════════════════════════════════════════════════════ -->
<div id="pane-live" class="pane">
  <div id="status-bar" class="sbar">
    <div class="sbi"><span class="k">State</span><span class="v" id="sb-state">—</span></div>
    <div class="sbi"><span class="k">Face</span><span class="v" id="sb-face">—</span></div>
    <div class="sbi"><span class="k">Hands</span><span class="v" id="sb-hands">—</span></div>
    <div class="sbi"><span class="k">Mask</span><span class="v" id="sb-mask">—</span></div>
    <div class="sbi"><span class="k">Gloves</span><span class="v" id="sb-gloves">—</span></div>
    <div class="sbi"><span class="k">FPS</span><span class="v" id="sb-fps">—</span></div>
    <div class="sbi" style="margin-left:auto"><span id="sb-result"></span></div>
  </div>
  <div class="stream-wrap">
    <img id="camfeed" src="/stream" alt="Live camera feed">
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════ -->
<!-- PPE NODE TAB                                               -->
<!-- ═══════════════════════════════════════════════════════════ -->
<div id="pane-ppe" class="pane">
  <div id="ppe-err" style="display:none;background:#450a0a;color:var(--red);border-radius:6px;padding:.45rem .8rem;margin-bottom:.75rem;font-size:.8rem"></div>
  <div class="sbar">
    <div class="sbi"><span class="k">Channel</span><span class="v" id="ppe-ch-name">—</span></div>
    <div class="sbi"><span class="k">Last entry</span><span class="v" id="ppe-ch-last">—</span></div>
    <div class="sbi" style="margin-left:auto">
      <div class="period-sel">
        <button class="on" onclick="setPpePeriod('day',this)">Day</button>
        <button onclick="setPpePeriod('week',this)">Week</button>
        <button onclick="setPpePeriod('month',this)">Month</button>
        <button onclick="setPpePeriod('all',this)">All</button>
      </div>
      <button class="btn sec sm" onclick="loadPpe()">↻</button>
    </div>
  </div>

  <div class="sec-head">Performance Metrics</div>
  <div class="g4" style="margin-bottom:1rem">
    <div class="metric b"><div class="lbl">Total scans</div><div class="val" id="ppe-total">—</div></div>
    <div class="metric g"><div class="lbl">Compliant</div><div class="val" id="ppe-ok">—</div><div class="sub" id="ppe-rate"></div></div>
    <div class="metric r"><div class="lbl">Violations</div><div class="val" id="ppe-bad">—</div></div>
    <div class="metric b"><div class="lbl">Mask pass rate</div><div class="val" id="ppe-mask">—</div></div>
    <div class="metric b"><div class="lbl">Glove pass rate</div><div class="val" id="ppe-glove">—</div></div>
    <div class="metric y"><div class="lbl">Scans today</div><div class="val" id="ppe-today">—</div></div>
    <div class="metric o"><div class="lbl">Violations today</div><div class="val" id="ppe-bad-today">—</div></div>
    <div class="metric"><div class="lbl">Last scan</div><div class="val" id="ppe-last" style="font-size:.9rem">—</div></div>
  </div>

  <div class="g2">
    <div class="card">
      <div class="card-title">Compliance timeline (last 60 scans)</div>
      <div class="chart-wrap ch200"><canvas id="ppe-chartLine"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title">Mask vs gloves pass rate</div>
      <div class="chart-wrap ch200"><canvas id="ppe-chartPie"></canvas></div>
    </div>
  </div>
  <div class="g2">
    <div class="card">
      <div class="card-title">Scans per hour of day</div>
      <div class="chart-wrap ch160"><canvas id="ppe-chartHour"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title">Violations per day</div>
      <div class="chart-wrap ch160"><canvas id="ppe-chartViolDay"></canvas></div>
    </div>
  </div>

  <div class="sec-head">Scan Log</div>
  <div class="row">
    <input type="text" id="ppe-logFilter" placeholder="filter…" style="width:180px" oninput="filterPpeLog()">
    <a href="/export/csv"><button class="btn sec sm">Export CSV</button></a>
  </div>
  <div style="overflow-x:auto">
    <table><thead><tr><th>#</th><th>Timestamp</th><th>Status</th><th>Mask</th><th>Gloves</th></tr></thead>
    <tbody id="ppe-logBody"></tbody></table>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════ -->
<!-- FRIDGE NODE TAB                                            -->
<!-- ═══════════════════════════════════════════════════════════ -->
<div id="pane-fridge" class="pane">
  <div id="fr-err" style="display:none;background:#450a0a;color:var(--red);border-radius:6px;padding:.45rem .8rem;margin-bottom:.75rem;font-size:.8rem"></div>
  <div class="sbar">
    <div class="sbi"><span class="k">Channel</span><span class="v" id="fr-ch-name">—</span></div>
    <div class="sbi"><span class="k">Last entry</span><span class="v" id="fr-ch-last">—</span></div>
    <div class="sbi" style="margin-left:auto">
      <div class="period-sel">
        <button class="on" onclick="setFrPeriod('day',this)">Day</button>
        <button onclick="setFrPeriod('week',this)">Week</button>
        <button onclick="setFrPeriod('month',this)">Month</button>
        <button onclick="setFrPeriod('all',this)">All</button>
      </div>
      <button class="btn sec sm" onclick="loadFridge()">↻</button>
    </div>
  </div>

  <div class="sec-head">Refrigerator Metrics</div>
  <div class="g4" style="margin-bottom:1rem">
    <div class="metric o"><div class="lbl">Avg Temperature</div><div class="val" id="fr-avgt">—</div></div>
    <div class="metric b"><div class="lbl">Avg Humidity</div><div class="val" id="fr-avgh">—</div></div>
    <div class="metric r"><div class="lbl">Total Violations</div><div class="val" id="fr-vtotal">—</div></div>
    <div class="metric y"><div class="lbl">Violations today</div><div class="val" id="fr-vtoday">—</div></div>
    <div class="metric"><div class="lbl">Min Temp recorded</div><div class="val" id="fr-tmin">—</div></div>
    <div class="metric r"><div class="lbl">Max Temp recorded</div><div class="val" id="fr-tmax">—</div></div>
    <div class="metric b"><div class="lbl">Avg MQ135</div><div class="val" id="fr-amq135">—</div></div>
    <div class="metric"><div class="lbl">Last reading</div><div class="val" id="fr-last" style="font-size:.9rem">—</div></div>
  </div>

  <div class="g2">
    <div class="card">
      <div class="card-title">Temperature over time</div>
      <div class="chart-wrap ch200"><canvas id="fr-chartTemp"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title">Humidity over time</div>
      <div class="chart-wrap ch200"><canvas id="fr-chartHum"></canvas></div>
    </div>
  </div>
  <div class="g2">
    <div class="card">
      <div class="card-title">Gas sensors (MQ135 / MQ136 / MQ137)</div>
      <div class="chart-wrap ch200"><canvas id="fr-chartGas"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title">Violations per day</div>
      <div class="chart-wrap ch200"><canvas id="fr-chartViol"></canvas></div>
    </div>
  </div>

  <div class="sec-head">Violation Log</div>
  <div class="vlist" id="fr-violations"></div>
</div>

<!-- ═══════════════════════════════════════════════════════════ -->
<!-- HAND-WASH NODE TAB                                         -->
<!-- ═══════════════════════════════════════════════════════════ -->
<div id="pane-handwash" class="pane">
  <div id="hw-err" style="display:none;background:#450a0a;color:var(--red);border-radius:6px;padding:.45rem .8rem;margin-bottom:.75rem;font-size:.8rem"></div>
  <div class="sbar">
    <div class="sbi"><span class="k">Channel</span><span class="v" id="hw-ch-name">—</span></div>
    <div class="sbi"><span class="k">Last entry</span><span class="v" id="hw-ch-last">—</span></div>
    <div class="sbi" style="margin-left:auto">
      <div class="period-sel">
        <button class="on" onclick="setHwPeriod('day',this)">Day</button>
        <button onclick="setHwPeriod('week',this)">Week</button>
        <button onclick="setHwPeriod('month',this)">Month</button>
        <button onclick="setHwPeriod('all',this)">All</button>
      </div>
      <button class="btn sec sm" onclick="loadHandwash()">↻</button>
    </div>
  </div>

  <div class="sec-head">Hand-Wash Metrics</div>
  <div class="g4" style="margin-bottom:1rem">
    <div class="metric g"><div class="lbl">Total washes</div><div class="val" id="hw-total">—</div></div>
    <div class="metric b"><div class="lbl">Washes today</div><div class="val" id="hw-today">—</div></div>
    <div class="metric p"><div class="lbl">Washes this hour</div><div class="val" id="hw-hour">—</div></div>
    <div class="metric y"><div class="lbl">Washes this month</div><div class="val" id="hw-month">—</div></div>
    <div class="metric b"><div class="lbl">Avg wash duration</div><div class="val" id="hw-avgdur">—</div><div class="sub">seconds</div></div>
    <div class="metric g"><div class="lbl">Min duration</div><div class="val" id="hw-mindur">—</div></div>
    <div class="metric o"><div class="lbl">Max duration</div><div class="val" id="hw-maxdur">—</div></div>
    <div class="metric r"><div class="lbl">Short washes (&lt;10s)</div><div class="val" id="hw-short">—</div></div>
  </div>

  <div class="g2">
    <div class="card">
      <div class="card-title">Wash duration over time</div>
      <div class="chart-wrap ch200"><canvas id="hw-chartDur"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title">Washes per hour of day</div>
      <div class="chart-wrap ch200"><canvas id="hw-chartHour"></canvas></div>
    </div>
  </div>
  <div class="g2">
    <div class="card">
      <div class="card-title">Washes per day (last 30 days)</div>
      <div class="chart-wrap ch200"><canvas id="hw-chartDay"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title">Air quality — MQ135 during washes</div>
      <div class="chart-wrap ch200"><canvas id="hw-chartMq"></canvas></div>
    </div>
  </div>

  <div class="sec-head">Wash Session Log</div>
  <div style="overflow-x:auto">
    <table><thead><tr><th>#</th><th>Timestamp</th><th>Duration (s)</th><th>MQ135</th><th>Note</th></tr></thead>
    <tbody id="hw-logBody"></tbody></table>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════ -->
<!-- LOG TAB (PPE raw)                                          -->
<!-- ═══════════════════════════════════════════════════════════ -->
<div id="pane-log" class="pane">
  <div class="row">
    <input type="text" id="logFilter" placeholder="filter…" style="width:200px" oninput="filterLog()">
    <a href="/export/csv"><button class="btn sec sm">Export CSV</button></a>
    <button class="btn sec sm" onclick="loadLog()">Refresh</button>
  </div>
  <div style="overflow-x:auto">
    <table><thead><tr><th>#</th><th>Timestamp</th><th>Status</th><th>Mask</th><th>Gloves</th><th>Source</th></tr></thead>
    <tbody id="logBody"></tbody></table>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════ -->
<!-- IMAGES TAB                                                 -->
<!-- ═══════════════════════════════════════════════════════════ -->
<div id="pane-images" class="pane">
  <div class="row"><button class="btn sec sm" onclick="loadImages()">Refresh</button></div>
  <div class="img-grid" id="imgGrid"></div>
</div>

<!-- ═══════════════════════════════════════════════════════════ -->
<!-- CONSOLE TAB                                                -->
<!-- ═══════════════════════════════════════════════════════════ -->
<div id="pane-console" class="pane">
  <div class="row">
    <button class="btn sec sm" onclick="clearConsole()">Clear</button>
    <label style="font-size:.8rem;color:var(--dim);display:flex;align-items:center;gap:5px">
      <input type="checkbox" id="autoScroll" checked> Auto-scroll
    </label>
  </div>
  <div class="console-box" id="consoleBox"></div>
</div>

<!-- ═══════════════════════════════════════════════════════════ -->
<!-- CONFIG TAB                                                 -->
<!-- ═══════════════════════════════════════════════════════════ -->
<div id="pane-config" class="pane">
  <div class="g2">
    <div>
      <div class="card" style="margin-bottom:1rem">
        <div class="card-title">Node 1 — PPE Detector (ThingSpeak)</div>
        <div class="lbl-sm" style="margin-bottom:.3rem">Channel ID</div>
        <div class="row"><input type="text" id="tsChannel" placeholder="numeric channel ID" style="flex:1"></div>
        <div class="lbl-sm" style="margin:.5rem 0 .3rem">Read API Key</div>
        <div class="row">
          <input type="text" id="tsReadKey" placeholder="XXXXXXXXXXXXXXXX" style="flex:1">
          <button class="btn sm" onclick="saveTSRead()">Save</button>
        </div>
        <div id="tsReadMsg" style="font-size:.77rem;margin-top:.3rem;color:var(--green)"></div>
        <div class="lbl-sm" style="margin:.5rem 0 .3rem">Write API Key (detector→upload)</div>
        <div class="row">
          <input type="text" id="tsKey" placeholder="XXXXXXXXXXXXXXXX" style="flex:1">
          <button class="btn sm" onclick="saveTS()">Save</button>
        </div>
        <div id="tsMsg" style="font-size:.77rem;margin-top:.3rem;color:var(--green)"></div>
        <p style="font-size:.73rem;color:#444;margin-top:.6rem">field1=compliant · field2=mask · field3=gloves</p>
      </div>
    </div>
    <div>
      <div class="card" style="margin-bottom:1rem">
        <div class="card-title">Node 2 — Fridge / Hand-Wash (ThingSpeak)</div>
        <div class="lbl-sm" style="margin-bottom:.3rem">Channel ID</div>
        <div class="row"><input type="text" id="tsChannel2" placeholder="e.g. 3336061" value=\"""" + str(THINGSPEAK_CHANNEL_ID2) + """\" style="flex:1"></div>
        <div class="lbl-sm" style="margin:.5rem 0 .3rem">Read API Key</div>
        <div class="row">
          <input type="text" id="tsReadKey2" placeholder="XXXXXXXXXXXXXXXX" style="flex:1">
          <button class="btn sm" onclick="saveTSRead2()">Save</button>
        </div>
        <div id="tsReadMsg2" style="font-size:.77rem;margin-top:.3rem;color:var(--green)"></div>
        <p style="font-size:.73rem;color:#444;margin-top:.6rem">
          field1=Temp · field2=Humidity · field3=MQ135<br>
          field4=Hand(0/1) or MQ136 · field5=WashTime or MQ137 · field6=WashCount or Alert
        </p>
      </div>
      <div class="card">
        <div class="card-title">System info</div>
        <table>
          <tr><td style="color:var(--dim)">Web port</td><td>""" + str(WEB_PORT) + """</td></tr>
          <tr><td style="color:var(--dim)">Image dir</td><td>""" + IMAGE_DIR + """</td></tr>
          <tr><td style="color:var(--dim)">CSV log</td><td>""" + CSV_FILE + """</td></tr>
        </table>
      </div>
    </div>
  </div>
</div>

</main>
<!-- Lightbox -->
<div id="lb" style="display:none" onclick="closeLb()">
  <div class="lb-overlay"><span class="lb-close">&#x2715;</span><img id="lbImg" src="" alt="scan"></div>
</div>

<script>
// ═══════════════════════════════════════════════════════════
// TAB ROUTING
// ═══════════════════════════════════════════════════════════
const TAB_LOADERS = {
  overview: loadOverview,
  ppe:      loadPpe,
  fridge:   loadFridge,
  handwash: loadHandwash,
  log:      loadLog,
  images:   loadImages,
};
let activeTab = 'overview';
function showTab(name, el){
  document.querySelectorAll('.pane').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('nav a').forEach(a=>a.classList.remove('active'));
  document.getElementById('pane-'+name).classList.add('active');
  if(el) el.classList.add('active');
  else {const n=document.getElementById('nav-'+name);if(n)n.classList.add('active');}
  activeTab = name;
  if(TAB_LOADERS[name]) TAB_LOADERS[name]();
}

// ═══════════════════════════════════════════════════════════
// CHART REGISTRY
// ═══════════════════════════════════════════════════════════
const CH = {};
function dc(id){if(CH[id]){CH[id].destroy();delete CH[id];}}
const DEFAULTS = {responsive:true,maintainAspectRatio:false,
  plugins:{legend:{display:false}},
  scales:{
    x:{ticks:{color:'#555',font:{size:10}},grid:{color:'#1e2130'}},
    y:{ticks:{color:'#555',font:{size:10}},grid:{color:'#1e2130'}}
  }};
function lineChart(id,labels,datasets,opts={}){
  dc(id);
  CH[id]=new Chart(document.getElementById(id).getContext('2d'),{
    type:'line',
    data:{labels,datasets},
    options:{...DEFAULTS,...opts,responsive:true,maintainAspectRatio:false,
      plugins:{...DEFAULTS.plugins,...(opts.plugins||{})},
      scales:{...DEFAULTS.scales,...(opts.scales||{})}}
  });
}
function barChart(id,labels,datasets,opts={}){
  dc(id);
  CH[id]=new Chart(document.getElementById(id).getContext('2d'),{
    type:'bar',
    data:{labels,datasets},
    options:{...DEFAULTS,...opts,responsive:true,maintainAspectRatio:false,
      plugins:{...DEFAULTS.plugins,...(opts.plugins||{})},
      scales:{...DEFAULTS.scales,...(opts.scales||{})}}
  });
}
function pieChart(id,labels,data,colors){
  dc(id);
  CH[id]=new Chart(document.getElementById(id).getContext('2d'),{
    type:'doughnut',
    data:{labels,datasets:[{data,backgroundColor:colors,borderWidth:1,borderColor:'#1a1d27'}]},
    options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{position:'right',labels:{font:{size:11},color:'#888',boxWidth:12}}}}
  });
}

// ═══════════════════════════════════════════════════════════
// THINGSPEAK FETCH HELPERS
// ═══════════════════════════════════════════════════════════
async function fetchFeed(node, results=8000){
  const url = node===1 ? `/api/ts_feed?results=${results}` : `/api/ts_feed2?results=${results}`;
  const r = await fetch(url);
  if(!r.ok) throw new Error('HTTP '+r.status+' — configure channel in Config tab');
  const d = await r.json();
  if(d.error) throw new Error(d.error);
  return d;
}

// period filter: 'day' | 'week' | 'month' | 'all'
function filterByPeriod(feeds, period){
  if(period==='all') return feeds;
  const now=new Date(), ms={day:86400000,week:604800000,month:2592000000};
  const cutoff=new Date(now-ms[period]);
  return feeds.filter(f=>new Date(f.created_at)>=cutoff);
}

function fv(f,i){return parseFloat(f['field'+i])||0;}
function fvr(f,i){const v=f['field'+i];return v!==null&&v!==undefined&&v!==''?parseFloat(v):null;}
function ts(f){return (f.created_at||'').replace('T',' ').slice(0,16);}
function today(f){return (f.created_at||'').slice(0,10)===new Date().toISOString().slice(0,10);}
function thisHour(f){
  const now=new Date(), fh=new Date(f.created_at);
  return fh.getFullYear()===now.getFullYear()&&fh.getMonth()===now.getMonth()&&
    fh.getDate()===now.getDate()&&fh.getHours()===now.getHours();
}
function thisMonth(f){
  const now=new Date(), fd=new Date(f.created_at);
  return fd.getFullYear()===now.getFullYear()&&fd.getMonth()===now.getMonth();
}
function avg(arr){return arr.length?arr.reduce((a,b)=>a+b,0)/arr.length:0;}
function setEl(id,v){const e=document.getElementById(id);if(e)e.textContent=v;}
function setHtml(id,v){const e=document.getElementById(id);if(e)e.innerHTML=v;}

// ═══════════════════════════════════════════════════════════
// LIVE PPE STATUS POLLING
// ═══════════════════════════════════════════════════════════
function pollStatus(){
  fetch('/api/status').then(r=>r.json()).then(d=>{
    setEl('sb-state', d.state||'—');
    setEl('sb-face',  d.face?'Yes':'No');
    setEl('sb-hands', (d.hands||0)+'/2');
    setEl('sb-mask',  d.mask?'Yes':'No');
    setEl('sb-gloves',d.gloves?'Yes':'No');
    setEl('sb-fps',   Math.round(d.fps||0));
    const rb=document.getElementById('sb-result');
    if(rb){
      if(d.compliant===true)rb.innerHTML='<span class="badge ok">COMPLIANT</span>';
      else if(d.compliant===false)rb.innerHTML='<span class="badge bad">NON-COMPLIANT</span>';
      else rb.innerHTML='<span class="badge wait">Scanning…</span>';
    }
    // mirror to overview
    setEl('ov-ppe-state', d.state||'—');
    const or2=document.getElementById('ov-ppe-result');
    if(or2){
      if(d.compliant===true)or2.innerHTML='<span class="badge ok">COMPLIANT</span>';
      else if(d.compliant===false)or2.innerHTML='<span class="badge bad">NON-COMPLIANT</span>';
      else or2.innerHTML='<span class="badge wait">—</span>';
    }
  }).catch(()=>{});
}
setInterval(pollStatus,1500); pollStatus();

// ═══════════════════════════════════════════════════════════
// PPE NODE  (ThingSpeak ch1: f1=compliant, f2=mask, f3=gloves)
// ═══════════════════════════════════════════════════════════
let ppePeriod='day', ppeAllFeeds=[], ppeAllRows=[];

function setPpePeriod(p,btn){
  ppePeriod=p;
  document.querySelectorAll('#pane-ppe .period-sel button').forEach(b=>b.classList.remove('on'));
  btn.classList.add('on');
  renderPpe();
}

function ppeFeedToRows(feeds){
  return feeds.filter(f=>f.field1!==null).map(f=>({
    ts: f.created_at||'',
    ok: f.field1==='1',
    mask: f.field2==='1',
    gloves: f.field3==='1',
  }));
}

async function loadPpe(){
  document.getElementById('ppe-err').style.display='none';
  try{
    const data=await fetchFeed(1,8000);
    ppeAllFeeds=data.feeds||[];
    if(data.channel){
      setEl('ppe-ch-name', data.channel.name||'—');
      setEl('ppe-ch-last', data.channel.last_entry_id||'—');
    }
    ppeAllRows=ppeFeedToRows(ppeAllFeeds);
    renderPpe();
    renderPpeLog();
  }catch(e){
    const el=document.getElementById('ppe-err');
    el.textContent='ThingSpeak error: '+e.message; el.style.display='block';
  }
}

function renderPpe(){
  const feeds=filterByPeriod(ppeAllFeeds, ppePeriod);
  const rows=ppeFeedToRows(feeds);
  const total=rows.length, ok=rows.filter(r=>r.ok).length, bad=total-ok;
  const mo=rows.filter(r=>r.mask).length, go=rows.filter(r=>r.gloves).length;
  const td=rows.filter(r=>today({created_at:r.ts}));
  const tdOk=td.filter(r=>r.ok).length;
  setEl('ppe-total', total);
  setEl('ppe-ok',    ok);
  setEl('ppe-bad',   bad);
  setEl('ppe-rate',  total?Math.round(ok/total*100)+'% rate':'');
  setEl('ppe-mask',  total?Math.round(mo/total*100)+'%':'—');
  setEl('ppe-glove', total?Math.round(go/total*100)+'%':'—');
  setEl('ppe-today', td.length);
  setEl('ppe-bad-today', td.length-tdOk);
  setEl('ppe-last',  rows.length?rows[rows.length-1].ts.replace('T',' ').slice(0,16):'—');

  // Charts
  const sl=rows.slice(-60);
  barChart('ppe-chartLine',
    sl.map(r=>r.ts.slice(11,16)),
    [{label:'Compliant',data:sl.map(r=>r.ok?1:0),backgroundColor:'#16a34a',stack:'a'},
     {label:'Violation',data:sl.map(r=>r.ok?0:1),backgroundColor:'#dc2626',stack:'a'}],
    {scales:{x:{stacked:true,ticks:{color:'#555',font:{size:9}}},y:{stacked:true,max:1,ticks:{display:false}}}});

  pieChart('ppe-chartPie',
    ['Mask ✓','Mask ✗','Gloves ✓','Gloves ✗'],
    [mo,total-mo,go,total-go],
    ['#16a34a','#dc2626','#15803d','#b91c1c']);

  const h=Array(24).fill(0);
  rows.forEach(r=>{const d=new Date(r.ts);if(!isNaN(d))h[d.getHours()]++;});
  barChart('ppe-chartHour',
    Array.from({length:24},(_,i)=>i+':00'), [{label:'Scans',data:h,backgroundColor:'#1e6fd9'}],
    {scales:{x:{ticks:{autoSkip:false,maxRotation:45,color:'#555',font:{size:9}}},y:{ticks:{color:'#555',font:{size:10}}}}});

  // violations per day
  const vmap={};
  rows.filter(r=>!r.ok).forEach(r=>{const d=r.ts.slice(0,10);vmap[d]=(vmap[d]||0)+1;});
  const vdays=Object.keys(vmap).sort().slice(-30);
  barChart('ppe-chartViolDay',
    vdays,[{label:'Violations',data:vdays.map(d=>vmap[d]),backgroundColor:'#dc2626'}]);
}

function renderPpeLog(){
  const q=(document.getElementById('ppe-logFilter').value||'').toLowerCase();
  const shown=q?ppeAllRows.filter(r=>JSON.stringify(r).toLowerCase().includes(q)):[...ppeAllRows].reverse();
  const tbody=document.getElementById('ppe-logBody');
  if(!tbody)return; tbody.innerHTML='';
  shown.slice(0,200).forEach((r,i)=>{
    const tr=document.createElement('tr');
    tr.innerHTML=`<td>${i+1}</td><td>${r.ts.replace('T',' ').slice(0,16)}</td>
      <td><span class="badge ${r.ok?'ok':'bad'}">${r.ok?'COMPLIANT':'NON-COMPLIANT'}</span></td>
      <td>${r.mask?'✔ Pass':'✘ Fail'}</td><td>${r.gloves?'✔ Pass':'✘ Fail'}</td>`;
    tbody.appendChild(tr);
  });
}
function filterPpeLog(){renderPpeLog();}

// ═══════════════════════════════════════════════════════════
// FRIDGE + HAND-WASH NODE  (ThingSpeak ch2)
// ch2 fields from .ino: f1=Temp, f2=Hum, f3=MQ135, f4=MQ136, f5=MQ137, f6=Alert
// ch2 fields from screenshot: f1=Temp, f2=Hum, f3=MQ135, f4=HandDet, f5=WashTime, f6=WashCount
// Both share the same channel — we render what's available.
// ═══════════════════════════════════════════════════════════
let frPeriod='day', hwPeriod='day', node2AllFeeds=[], node2Data=null;

async function fetchNode2(){
  if(node2Data && Date.now()-node2Data._ts < 30000) return node2Data;
  const data=await fetchFeed(2,8000);
  data._ts=Date.now();
  node2AllFeeds=data.feeds||[];
  node2Data=data;
  return data;
}

// ── FRIDGE ──
function setFrPeriod(p,btn){
  frPeriod=p;
  document.querySelectorAll('#pane-fridge .period-sel button').forEach(b=>b.classList.remove('on'));
  btn.classList.add('on');
  renderFridge(node2AllFeeds);
}

async function loadFridge(){
  document.getElementById('fr-err').style.display='none';
  try{
    const data=await fetchNode2();
    if(data.channel){
      setEl('fr-ch-name', data.channel.name||'—');
      setEl('fr-ch-last', data.channel.last_entry_id||'—');
    }
    renderFridge(data.feeds||[]);
  }catch(e){
    const el=document.getElementById('fr-err');
    el.textContent='ThingSpeak error: '+e.message; el.style.display='block';
  }
}

function renderFridge(allFeeds){
  const feeds=filterByPeriod(allFeeds,frPeriod).filter(f=>f.field1!==null);
  const temps=feeds.map(f=>fvr(f,1)).filter(v=>v!==null);
  const hums =feeds.map(f=>fvr(f,2)).filter(v=>v!==null);
  const mq135=feeds.map(f=>fvr(f,3)).filter(v=>v!==null);
  const mq136=feeds.map(f=>fvr(f,4)).filter(v=>v!==null);
  const mq137=feeds.map(f=>fvr(f,5)).filter(v=>v!==null);
  const alerts=feeds.filter(f=>f.field6==='1'||f.field6===1);
  const todayAlerts=alerts.filter(f=>today(f));
  const todayFeeds=feeds.filter(f=>today(f));

  setEl('fr-avgt',   temps.length?avg(temps).toFixed(1)+'°C':'—');
  setEl('fr-avgh',   hums.length?avg(hums).toFixed(1)+'%':'—');
  setEl('fr-vtotal', alerts.length);
  setEl('fr-vtoday', todayAlerts.length);
  setEl('fr-tmin',   temps.length?Math.min(...temps).toFixed(1)+'°C':'—');
  setEl('fr-tmax',   temps.length?Math.max(...temps).toFixed(1)+'°C':'—');
  setEl('fr-amq135', mq135.length?Math.round(avg(mq135)):'—');
  setEl('fr-last',   feeds.length?ts(feeds[feeds.length-1]):'—');

  const sl=feeds.slice(-80), slTs=sl.map(f=>ts(f));

  lineChart('fr-chartTemp', slTs,
    [{label:'Temp °C',data:sl.map(f=>fvr(f,1)),borderColor:'#fb923c',backgroundColor:'rgba(251,146,60,.12)',fill:true,tension:.3,pointRadius:2}],
    {plugins:{legend:{display:false}},scales:{x:{ticks:{autoSkip:true,maxTicksLimit:8,color:'#555',font:{size:9}}},y:{ticks:{color:'#555'}}}});

  lineChart('fr-chartHum', slTs,
    [{label:'Humidity %',data:sl.map(f=>fvr(f,2)),borderColor:'#4a9eff',backgroundColor:'rgba(74,158,255,.1)',fill:true,tension:.3,pointRadius:2}],
    {plugins:{legend:{display:false}},scales:{x:{ticks:{autoSkip:true,maxTicksLimit:8,color:'#555',font:{size:9}}},y:{ticks:{color:'#555'}}}});

  lineChart('fr-chartGas', slTs,
    [{label:'MQ135',data:sl.map(f=>fvr(f,3)),borderColor:'#c084fc',tension:.3,pointRadius:1},
     {label:'MQ136',data:sl.map(f=>fvr(f,4)),borderColor:'#f87171',tension:.3,pointRadius:1},
     {label:'MQ137',data:sl.map(f=>fvr(f,5)),borderColor:'#facc15',tension:.3,pointRadius:1}],
    {plugins:{legend:{display:true,labels:{color:'#888',boxWidth:10,font:{size:10}}}},
     scales:{x:{ticks:{autoSkip:true,maxTicksLimit:8,color:'#555',font:{size:9}}},y:{ticks:{color:'#555'}}}});

  // violations per day
  const vmap={};
  alerts.forEach(f=>{const d=(f.created_at||'').slice(0,10);vmap[d]=(vmap[d]||0)+1;});
  const vdays=Object.keys(vmap).sort().slice(-30);
  barChart('fr-chartViol', vdays,
    [{label:'Violations',data:vdays.map(d=>vmap[d]),backgroundColor:'rgba(220,38,38,.8)'}]);

  // violation list
  const vlist=document.getElementById('fr-violations');
  if(vlist){
    vlist.innerHTML='';
    if(!alerts.length){vlist.innerHTML='<p style="color:var(--dim);font-size:.8rem;padding:.5rem">No violations in selected period.</p>';return;}
    [...alerts].reverse().slice(0,50).forEach(f=>{
      const t=parseFloat(f.field1)||0, h=parseFloat(f.field2)||0;
      const div=document.createElement('div'); div.className='vitem';
      div.innerHTML=`<span><span class="badge bad">ALERT</span> Temp: <b style="color:var(--orange)">${t.toFixed(1)}°C</b>&nbsp; Hum: ${h.toFixed(0)}%</span><span class="vts">${ts(f)}</span>`;
      vlist.appendChild(div);
    });
  }
}

// ── HAND-WASH ──
function setHwPeriod(p,btn){
  hwPeriod=p;
  document.querySelectorAll('#pane-handwash .period-sel button').forEach(b=>b.classList.remove('on'));
  btn.classList.add('on');
  renderHandwash(node2AllFeeds);
}
async function loadHandwash(){

    const errBox = document.getElementById("hw-err");

    try{
        if(errBox) errBox.style.display="none";

        const r = await fetch('/api/ts_feed2?results=8000');
        const data = await r.json();

        if(!data || !data.feeds){
            throw new Error("No feeds");
        }

        let rows = [];

        for(const f of data.feeds){

            // primary new mapping field7, fallback old field5
            let dur = parseFloat(f.field7);

            if(isNaN(dur) || dur <= 0){
                dur = parseFloat(f.field5);
            }

            let cnt = parseInt(f.field8 || 0);

            if(isNaN(dur)) continue;
            if(dur <= 0 || dur > 120) continue;

            rows.push({
                time:new Date(f.created_at),
                dur:dur,
                cnt:cnt
            });
        }

        const total = rows.length;
        const now = new Date();

        let today = 0, hour = 0, month = 0;
        let arr = rows.map(x=>x.dur);

        rows.forEach(x=>{
            if(x.time.toDateString() === now.toDateString()) today++;

            if(
                x.time.toDateString() === now.toDateString() &&
                x.time.getHours() === now.getHours()
            ) hour++;

            if(
                x.time.getMonth() === now.getMonth() &&
                x.time.getFullYear() === now.getFullYear()
            ) month++;
        });

        const avg = arr.length ? (arr.reduce((a,b)=>a+b,0)/arr.length).toFixed(1) : "0";
        const min = arr.length ? Math.min(...arr).toFixed(1) : "0";
        const max = arr.length ? Math.max(...arr).toFixed(1) : "0";
        const shortw = arr.filter(x=>x<10).length;

        const set=(id,val)=>{
            let el=document.getElementById(id);
            if(el) el.innerText=val;
        };

        set("hw-total", total);
        set("hw-today", today);
        set("hw-hour", hour);
        set("hw-month", month);
        set("hw-avgdur", avg);
        set("hw-mindur", min);
        set("hw-maxdur", max);
        set("hw-short", shortw);
        set("hw-ch-name","3336061");

        if(rows.length){
            set("hw-ch-last", rows[rows.length-1].time.toLocaleString());
        }

        // -------------------------------------------------
        // TABLE
        // -------------------------------------------------
        let body = document.getElementById("hw-logBody");

        if(body){
            body.innerHTML = "";

            rows.slice().reverse().forEach((x,i)=>{
                body.innerHTML += `
                <tr>
                    <td>${i+1}</td>
                    <td>${x.time.toLocaleString()}</td>
                    <td>${x.dur}</td>
                    <td>-</td>
                    <td>${x.dur<10 ? "SHORT WASH":"OK"}</td>
                </tr>`;
            });
        }

        // -------------------------------------------------
        // CHART 1 : Duration Over Time
        // -------------------------------------------------
        if(window.hwChartDur) window.hwChartDur.destroy();

        let c1 = document.getElementById("hw-chartDur");

        if(c1){
            window.hwChartDur = new Chart(c1,{
                type:"line",
                data:{
                    labels: rows.slice(-30).map(x=>x.time.toLocaleTimeString()),
                    datasets:[{
                        label:"Wash Duration (s)",
                        data: rows.slice(-30).map(x=>x.dur),
                        tension:0.3,
                        borderWidth:2,
                        fill:false
                    }]
                },
                options:{
                    responsive:true,
                    maintainAspectRatio:false
                }
            });
        }

        // -------------------------------------------------
        // CHART 2 : Washes Per Hour
        // -------------------------------------------------
        if(window.hwChartHour) window.hwChartHour.destroy();

        let hourArr = Array(24).fill(0);

        rows.forEach(x=>{
            hourArr[x.time.getHours()]++;
        });

        let c2 = document.getElementById("hw-chartHour");

        if(c2){
            window.hwChartHour = new Chart(c2,{
                type:"bar",
                data:{
                    labels:[...Array(24).keys()],
                    datasets:[{
                        label:"Washes",
                        data:hourArr
                    }]
                },
                options:{
                    responsive:true,
                    maintainAspectRatio:false
                }
            });
        }

        // -------------------------------------------------
        // CHART 3 : Washes Per Day
        // -------------------------------------------------
        if(window.hwChartDay) window.hwChartDay.destroy();

        let daily = {};

        rows.forEach(x=>{
            let d = x.time.toISOString().slice(0,10);
            if(!daily[d]) daily[d]=0;
            daily[d]++;
        });

        let labels = Object.keys(daily).slice(-30);

        let c3 = document.getElementById("hw-chartDay");

        if(c3){
            window.hwChartDay = new Chart(c3,{
                type:"bar",
                data:{
                    labels:labels,
                    datasets:[{
                        label:"Daily Washes",
                        data:labels.map(k=>daily[k])
                    }]
                },
                options:{
                    responsive:true,
                    maintainAspectRatio:false
                }
            });
        }

        // hide old MQ chart
        let mq = document.getElementById("hw-chartMq");
        if(mq && mq.parentElement && mq.parentElement.parentElement){
            mq.parentElement.parentElement.style.display="none";
        }

    }catch(e){
        console.log(e);

        if(errBox){
            errBox.style.display="block";
            errBox.innerText="Failed loading handwash data: " + e.message;
        }
    }
}

// ═══════════════════════════════════════════════════════════
// OVERVIEW
// ═══════════════════════════════════════════════════════════
async function loadOverview(){
  // PPE channel
  try{
    const d1=await fetchFeed(1,8000);
    const rows=ppeFeedToRows(d1.feeds||[]);
    const total=rows.length, ok=rows.filter(r=>r.ok).length;
    const mo=rows.filter(r=>r.mask).length, go=rows.filter(r=>r.gloves).length;
    const td=rows.filter(r=>today({created_at:r.ts}));
    setEl('ov-ps-total', total);
    setEl('ov-ps-ok',    ok);
    setEl('ov-ps-bad',   total-ok);
    setEl('ov-ps-rate',  total?Math.round(ok/total*100)+'% compliant':'');
    setEl('ov-ps-mask',  total?Math.round(mo/total*100)+'%':'—');
    setEl('ov-ps-glove', total?Math.round(go/total*100)+'%':'—');
    setEl('ov-ps-last',  rows.length?rows[rows.length-1].ts.replace('T',' ').slice(0,16):'—');
    setEl('ov-ppe-today', td.length);
    setEl('ov-ppe-rate',  total?Math.round(ok/total*100)+'%':'—');
    ppeAllFeeds=d1.feeds||[]; ppeAllRows=rows;
  }catch(e){console.warn('PPE ch1 overview:',e.message);}

  // Node 2
  try{
    const d2=await fetchNode2();
    const feeds=d2.feeds||[];
    if(d2.channel){
      setEl('fr-ch-name', d2.channel.name||'—');
      setEl('hw-ch-name', d2.channel.name||'—');
    }

    const temps=feeds.map(f=>fvr(f,1)).filter(v=>v!==null);
    const hums=feeds.map(f=>fvr(f,2)).filter(v=>v!==null);
    const mq135=feeds.map(f=>fvr(f,3)).filter(v=>v!==null);
    const alerts=feeds.filter(f=>f.field6==='1');
    const todayAlerts=alerts.filter(f=>today(f));

    setEl('ov-fr-avgt',   temps.length?avg(temps).toFixed(1)+'°C':'—');
    setEl('ov-fr-avgh',   hums.length?avg(hums).toFixed(1)+'%':'—');
    setEl('ov-fr-vtotal', alerts.length);
    setEl('ov-fr-viol',   todayAlerts.length);

    // gauges — latest reading
    const last=feeds[feeds.length-1];
    if(last){
      setEl('g-temp',  fvr(last,1)!==null?parseFloat(last.field1).toFixed(1):'—');
      setEl('g-hum',   fvr(last,2)!==null?parseFloat(last.field2).toFixed(0)+'%':'—');
      setEl('g-mq135', fvr(last,3)!==null?Math.round(fvr(last,3)):'—');
      setEl('g-mq136', fvr(last,4)!==null?Math.round(fvr(last,4)):'—');
      setEl('g-mq137', fvr(last,5)!==null?Math.round(fvr(last,5)):'—');
      setEl('g-alert', last.field6==='1'?'⚠ YES':'OK');
      const frSt=document.getElementById('ov-fr-status');
      if(frSt) frSt.innerHTML=last.field6==='1'?'<span class="badge bad">ALERT</span>':'<span class="badge ok">Normal</span>';
      // hand wash
      setEl('g-hwcount', fvr(last,6)!==null?Math.round(fvr(last,6)):'—');
      setEl('g-hwdur',   fvr(last,5)!==null?parseFloat(last.field5).toFixed(1):'—');
      const hwDet=document.getElementById('ov-hw-det');
      if(hwDet) hwDet.innerHTML=last.field4==='1'?'<span class="badge ok">Yes</span>':'<span class="badge wait">No</span>';
    }

    // hand-wash stats
    const washes=feeds.filter(f=>parseFloat(f.field5)>0);
    const durs=washes.map(f=>parseFloat(f.field5)).filter(v=>v>0);
    const todayW=washes.filter(f=>today(f));
    setEl('ov-hw-total',  washes.length);
    setEl('ov-hw-td',     todayW.length);
    setEl('ov-hw-today',  todayW.length);
    setEl('ov-hw-avgdur', durs.length?avg(durs).toFixed(1)+'s':'—');
    setEl('ov-hw-avgdur2',durs.length?avg(durs).toFixed(1)+'s':'—');
    setEl('ov-hw-mq',     mq135.length?Math.round(avg(mq135)):'—');

    // Recent violations list
    const vlist=document.getElementById('ov-violations');
    if(vlist){
      vlist.innerHTML='';
      const viols=[...alerts].reverse().slice(0,20);
      if(!viols.length){vlist.innerHTML='<p style="color:var(--dim);font-size:.8rem;padding:.5rem">No violations recorded.</p>';}
      viols.forEach(f=>{
        const t=parseFloat(f.field1)||0;
        const div=document.createElement('div'); div.className='vitem';
        div.innerHTML=`<span><span class="badge bad">Fridge Alert</span> Temp <b style="color:var(--orange)">${t.toFixed(1)}°C</b></span><span class="vts">${ts(f)}</span>`;
        vlist.appendChild(div);
      });
    }

    // alert banner
    const pill=document.getElementById('ov-alert');
    if(alerts.length && todayAlerts.length>0){
      pill.textContent='⚠ '+todayAlerts.length+' fridge violation(s) today — check Fridge Node tab';
      pill.classList.add('show');
    }

  }catch(e){console.warn('Node2 overview:',e.message);}
}

// ═══════════════════════════════════════════════════════════
// LOG / IMAGES / CONSOLE
// ═══════════════════════════════════════════════════════════
let allRows=[];
function loadLog(){
  fetch('/api/ts_feed?results=8000')
    .then(r=>r.ok?r.json():Promise.reject('HTTP '+r.status))
    .then(data=>{
      if(data.error) throw new Error(data.error);
      allRows=[...ppeFeedToRows(data.feeds||[])].reverse();
      filterLog();
    }).catch(e=>{
      document.getElementById('logBody').innerHTML=
        `<tr><td colspan="6" style="color:var(--red);text-align:center">ThingSpeak error: ${e}<br><small>Configure Channel ID in Config tab</small></td></tr>`;
    });
}
function filterLog(){
  const q=(document.getElementById('logFilter').value||'').toLowerCase();
  const shown=q?allRows.filter(r=>JSON.stringify(r).toLowerCase().includes(q)):allRows;
  const tbody=document.getElementById('logBody'); tbody.innerHTML='';
  shown.slice(0,300).forEach((r,i)=>{
    const tr=document.createElement('tr');
    tr.innerHTML=`<td>${i+1}</td><td>${r.ts.replace('T',' ').slice(0,16)}</td>
      <td><span class="badge ${r.ok?'ok':'bad'}">${r.ok?'COMPLIANT':'NON-COMPLIANT'}</span></td>
      <td>${r.mask?'Pass':'Fail'}</td><td>${r.gloves?'Pass':'Fail'}</td>
      <td style="font-size:.7rem;color:var(--dim)">ThingSpeak</td>`;
    tbody.appendChild(tr);
  });
}

function loadImages(){
  fetch('/api/log').then(r=>r.json()).then(rows=>{
    const g=document.getElementById('imgGrid');
    const imgs=rows.filter(r=>r.image_file).reverse();
    if(!imgs.length){g.innerHTML='<p style="color:var(--dim);font-size:.85rem">No images yet.</p>';return;}
    g.innerHTML='';
    imgs.forEach(r=>{
      const ok=r.status==='COMPLIANT';
      const d=document.createElement('div'); d.className='img-card';
      d.onclick=()=>openLb('/images/'+r.image_file);
      d.innerHTML=`<img src="/images/${r.image_file}" alt="${r.status}" onerror="this.style.display='none'">
        <div class="img-meta"><div class="img-ts">${(r.timestamp||'').replace('T',' ')}</div>
        <div class="img-st ${ok?'ok-c':'bad-c'}">${r.status}</div></div>`;
      g.appendChild(d);
    });
  });
}
function openLb(src){document.getElementById('lbImg').src=src;document.getElementById('lb').style.display='flex';}
function closeLb(){document.getElementById('lb').style.display='none';}

const cbox=document.getElementById('consoleBox');
function colorLine(l){
  if(l.includes('COMPLIANT')&&!l.includes('NON')) return 'ok';
  if(l.includes('NON-COMPLIANT')||l.includes('error')||l.includes('Error')) return 'err';
  if(l.includes('WARN')||l.includes('Skipped')) return 'warn';
  return 'info';
}
function appendConsole(line){
  const p=document.createElement('p'); p.className=colorLine(line); p.textContent=line;
  cbox.appendChild(p);
  while(cbox.children.length>600) cbox.removeChild(cbox.firstChild);
  if(document.getElementById('autoScroll').checked) cbox.scrollTop=cbox.scrollHeight;
}
function clearConsole(){cbox.innerHTML='';}
const es=new EventSource('/console');
es.onmessage=e=>appendConsole(JSON.parse(e.data));

// ═══════════════════════════════════════════════════════════
// CONFIG
// ═══════════════════════════════════════════════════════════
function saveTS(){
  const key=document.getElementById('tsKey').value.trim();
  fetch('/api/ts_config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({key})})
  .then(r=>r.json()).then(d=>{
    const m=document.getElementById('tsMsg');
    m.textContent=d.ok?'Write key saved!':'Error: '+d.error; m.style.color=d.ok?'#4ade80':'#f87171';
    setTimeout(()=>m.textContent='',3000);
  });
}
function saveTSRead(){
  const read_key=document.getElementById('tsReadKey').value.trim();
  const channel=document.getElementById('tsChannel').value.trim();
  fetch('/api/ts_read_config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({read_key,channel})})
  .then(r=>r.json()).then(d=>{
    const m=document.getElementById('tsReadMsg');
    m.textContent=d.ok?'Saved! Refresh Dashboard.':'Error: '+d.error; m.style.color=d.ok?'#4ade80':'#f87171';
    setTimeout(()=>m.textContent='',4000);
  });
}
function saveTSRead2(){
  const read_key=document.getElementById('tsReadKey2').value.trim();
  const channel=document.getElementById('tsChannel2').value.trim();
  fetch('/api/ts_read_config2',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({read_key,channel})})
  .then(r=>r.json()).then(d=>{
    const m=document.getElementById('tsReadMsg2');
    m.textContent=d.ok?'Saved! Refresh Fridge/Handwash tabs.':'Error: '+d.error; m.style.color=d.ok?'#4ade80':'#f87171';
    setTimeout(()=>m.textContent='',4000);
  });
}

// ── Auto-refresh overview every 60s ──
setInterval(()=>{if(activeTab==='overview')loadOverview();},60000);

// Boot
loadOverview();
</script>
</body></html>"""

# ---------------------------------------------------------------
# DETECTOR — MAIN LOOP
# ---------------------------------------------------------------
state        = ST_WAIT_FACE
state_ts     = time.time()
scan_start   = None
result_ok    = False
scan_mask    = False
scan_gloves  = False
scan_logged  = False
fps_prev     = time.time()

latched_face      = None
latched_face_time = 0.0
scan_frame        = None
scan_snap_boxes   = None

# start web server in background thread
if FLASK_OK:
    threading.Thread(target=start_web, daemon=True).start()
else:
    _con("[Web] Flask not available — web dashboard disabled.")

_con("Smart Canteen PPE Detector  |  Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    H, W = frame.shape[:2]
    now  = time.time()

    fps = 1.0 / max(now - fps_prev, 1e-6)
    fps_prev = now

    # ── face detection + latch ────────────────────────────────
    face   = detect_face(frame)
    person = face is not None
    if face is not None:
        latched_face = face; latched_face_time = now; person_latched = True
    else:
        age = now - latched_face_time
        person_latched = age < FACE_LATCH_TIMEOUT
        if not person_latched: latched_face = None
    active_face = latched_face if latched_face is not None else face

    # ── hands ─────────────────────────────────────────────────
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hand_detector.detect(mp_img)
    mp_boxes = []
    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            xs=[int(p.x*W) for p in hand]; ys=[int(p.y*H) for p in hand]
            x1=max(min(xs)-10,0); y1=max(min(ys)-10,0)
            x2=min(max(xs)+10,W-1); y2=min(max(ys)+10,H-1)
            mp_boxes.append((x1,y1,x2-x1,y2-y1))
    colour_boxes = find_glove_blobs_colour(frame, face_box=active_face)
    hand_boxes   = merge_hand_boxes(mp_boxes, colour_boxes)
    both_hands   = len(hand_boxes) >= 2

    # ── state machine ─────────────────────────────────────────
    if state == ST_WAIT_FACE:
        if person_latched:
            state = ST_WAIT_HANDS; state_ts = now

    elif state == ST_WAIT_HANDS:
        if not person_latched:
            state = ST_WAIT_FACE; state_ts = now
        elif both_hands:
            scan_frame = frame.copy(); scan_snap_boxes = list(hand_boxes)
            state = ST_SCANNING; scan_start = now; state_ts = now

    elif state == ST_SCANNING:
        if not person_latched:
            state = ST_WAIT_FACE; scan_start = None; scan_frame = None; state_ts = now
        else:
            elapsed = now - scan_start
            if elapsed >= SCAN_DURATION:
                ef = scan_frame if scan_frame is not None else frame
                eb = scan_snap_boxes if scan_snap_boxes else hand_boxes
                mask_ok,_  = detect_mask(ef, active_face)
                gloves_ok  = sum(1 for b in eb if detect_glove(ef,b)[0]) >= 2
                scan_mask  = mask_ok; scan_gloves = gloves_ok
                result_ok  = mask_ok and gloves_ok
                state = ST_RESULT; state_ts = now; scan_logged = False
                _con(f"[Scan] {'COMPLIANT' if result_ok else 'NON-COMPLIANT'}  "
                     f"mask={mask_ok} gloves={gloves_ok}")

    elif state == ST_RESULT:
        if not scan_logged:
            log_scan_result(frame.copy(), result_ok, scan_mask, scan_gloves)
            scan_logged = True
        if now - state_ts >= RESULT_DURATION:
            state = ST_WAIT_FACE; state_ts = now; scan_logged = False

    # ── update shared status for web ─────────────────────────
    scan_pct = 0
    if state == ST_SCANNING and scan_start:
        scan_pct = min(int((now - scan_start) / SCAN_DURATION * 100), 99)
    with _lock:
        _detector_status.update({
            "state":     state,
            "face":      person_latched,
            "hands":     len(hand_boxes),
            "mask":      scan_mask,
            "gloves":    scan_gloves,
            "compliant": result_ok if state == ST_RESULT else None,
            "fps":       round(fps, 1),
            "scan_pct":  scan_pct,
        })

    # ── draw ──────────────────────────────────────────────────
    display = frame.copy()
    dark = np.zeros_like(display, dtype=np.uint8)
    cv2.addWeighted(dark, 0.25, display, 0.75, 0, display)

    if active_face:
        x,y,w,h = active_face
        col = C_GREEN if state in (ST_SCANNING,ST_RESULT) else (C_YELLOW if face else (140,140,60))
        corner_rect(display,x,y,w,h,col,t=2,l=20)
        if face is None and person_latched:
            rem = max(0, FACE_LATCH_TIMEOUT-(now-latched_face_time))
            cv2.putText(display,f"FACE OK ({rem:.1f}s)",(x,y-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.45,(140,200,140),1,cv2.LINE_AA)
    for box in hand_boxes:
        x,y,w,h = box
        corner_rect(display,x,y,w,h,C_GREEN if state in (ST_SCANNING,ST_RESULT) else C_CYAN,t=2,l=14)

    panel_h = 160; panel_y = H - panel_h
    alpha_rect(display,0,panel_y,W,H,C_DARK,alpha=0.75)
    cv2.line(display,(0,panel_y),(W,panel_y),C_ACCENT,1)
    cv2.putText(display,f"FPS {fps:.0f}",(W-80,25),cv2.FONT_HERSHEY_SIMPLEX,0.5,(120,120,120),1,cv2.LINE_AA)

    if state == ST_WAIT_FACE:
        centered_text(display,"SMART CANTEEN PPE SCANNER",panel_y+30,0.7,C_ACCENT,1)
        centered_text(display,"Please step in front of the camera",panel_y+65,0.6,C_WHITE,1)
        dots="."*(1+int(now*2)%3)
        centered_text(display,f"Detecting person{dots}",panel_y+100,0.55,C_YELLOW,1)
        cv2.circle(display,(W//2,H//2-60),30,C_YELLOW,1,cv2.LINE_AA)
        cv2.line(display,(W//2,H//2-30),(W//2,H//2+10),C_YELLOW,1,cv2.LINE_AA)

    elif state == ST_WAIT_HANDS:
        centered_text(display,"FACE DETECTED  [OK]",panel_y+28,0.65,C_GREEN,1)
        col_h = C_GREEN if both_hands else C_YELLOW
        centered_text(display,f"Hands visible: {len(hand_boxes)} / 2",panel_y+62,0.65,col_h,1)
        centered_text(display,"Please raise both gloved hands in front of camera",panel_y+96,0.5,C_WHITE,1)
        for ox in (-70,70):
            cx2=W//2+ox; cy2=H//2-40
            col_i=C_GREEN if len(hand_boxes)>=(2 if ox>0 else 1) else C_YELLOW
            cv2.rectangle(display,(cx2-18,cy2-10),(cx2+18,cy2+28),col_i,1)
            for fx2 in range(-12,20,12):
                cv2.rectangle(display,(cx2+fx2,cy2-30),(cx2+fx2+9,cy2-10),col_i,1)

    elif state == ST_SCANNING:
        elapsed = now - scan_start; progress = elapsed / SCAN_DURATION
        centered_text(display,"SCANNING PPE ...",panel_y+28,0.7,C_ACCENT,2)
        bar_w=int(W*.6); bar_x=(W-bar_w)//2
        progress_bar(display,bar_x,panel_y+50,bar_w,18,progress,fg=C_ACCENT)
        centered_text(display,f"{int(progress*100)}%",panel_y+90,0.55,C_WHITE,1)
        centered_text(display,"Hold still - checking mask & gloves",panel_y+120,0.5,(160,160,160),1)
        if face:
            fx2,fy2,fw2,fh2=face
            sv=fy2+int(fh2*(progress%1.0))
            cv2.line(display,(fx2,sv),(fx2+fw2,sv),C_ACCENT,1)

    elif state == ST_RESULT:
        elapsed = now - state_ts
        big_col = C_GREEN if result_ok else C_RED
        label   = "COMPLIANT" if result_ok else "NON-COMPLIANT"
        sub     = "Entry Permitted" if result_ok else "Please wear mask & gloves"
        if elapsed < 0.4: alpha_rect(display,0,0,W,H,big_col,alpha=0.18)
        centered_text(display,label,panel_y+35,0.9,big_col,2)
        centered_text(display,sub,panel_y+72,0.55,C_WHITE,1)
        icon_cx,icon_cy = W//2, panel_y-45
        (tick if result_ok else cross)(display,icon_cx,icon_cy,32,big_col)
        for idx2,(name,ok2) in enumerate([("MASK",scan_mask),("GLOVES",scan_gloves)]):
            spacing=110; start_x=W//2-(1)*spacing//2
            cxi=start_x+idx2*spacing; cyi=panel_y+108
            ci=C_GREEN if ok2 else C_RED; sym="OK" if ok2 else "NO"
            cv2.circle(display,(cxi,cyi),20,ci,-1,cv2.LINE_AA)
            cv2.circle(display,(cxi,cyi),20,C_WHITE,1,cv2.LINE_AA)
            cv2.putText(display,sym,(cxi-13,cyi+5),cv2.FONT_HERSHEY_SIMPLEX,0.45,C_WHITE,1,cv2.LINE_AA)
            cv2.putText(display,name,(cxi-18,cyi+38),cv2.FONT_HERSHEY_SIMPLEX,0.45,ci,1,cv2.LINE_AA)
        bar_w=int(W*.5); bar_x=(W-bar_w)//2
        progress_bar(display,bar_x,panel_y+145,bar_w,6,1.0-(elapsed/RESULT_DURATION),fg=(80,80,80))

    step_labels={ST_WAIT_FACE:("1/3","Detect Face"),ST_WAIT_HANDS:("2/3","Show Hands"),
                 ST_SCANNING:("3/3","Scanning"),ST_RESULT:("OK","Result")}
    s_num,s_name=step_labels[state]
    alpha_rect(display,8,8,180,55,C_DARK,alpha=0.7)
    cv2.putText(display,f"STEP {s_num}",(16,30),cv2.FONT_HERSHEY_SIMPLEX,0.55,C_ACCENT,1,cv2.LINE_AA)
    cv2.putText(display,s_name,(16,50),cv2.FONT_HERSHEY_SIMPLEX,0.45,C_WHITE,1,cv2.LINE_AA)

    # ── encode JPEG for web stream ────────────────────────────
    ok2, jpg = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if ok2:
        with _lock:
            _latest_frame = jpg.tobytes()

    cv2.imshow("Smart Canteen PPE Detector", display)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
if GPIO_OK:
    GPIO.output(GPIO_GREEN, GPIO.LOW)
    GPIO.output(GPIO_RED,   GPIO.LOW)
    GPIO.cleanup()
    _con("[GPIO] Cleaned up.")
_con("[Done] Detector stopped.")
