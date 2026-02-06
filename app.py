# lpr.py — self-contained LPR (vehicle → plate → OCR) with motion gating + frame-skip + optional live GUI

import os
import cv2
import csv
import math
import numpy as np
import requests
from datetime import datetime
from collections import defaultdict
from itertools import combinations
from ultralytics import YOLO
import logging as log
import time
from dotenv import load_dotenv

cv2.setNumThreads(1)

load_dotenv()

log_level = os.getenv("LOG_LEVEL", "INFO").upper()
log.basicConfig(level=log_level, format="%(asctime)s [%(levelname)s] %(message)s")




BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------------
# CONFIGURATION (env-overridable)
# -----------------------------
OUTPUT_ROOT = os.getenv("OUTPUT_ROOT", "./lnpr_outputs")
CROP_PLATE_DIR = os.path.join(OUTPUT_ROOT, "cropped_plates")
CROP_VEHICLE_DIR = os.path.join(OUTPUT_ROOT, "cropped_vehicles")

VEHICLE_MODEL = os.path.join(BASE_DIR, "yolov8n.pt")
LP_CFG = os.path.join(BASE_DIR, "lp_detection", "anprox_oloyin_tribus_minima.cfg")
LP_WEIGHTS = os.path.join(BASE_DIR, "lp_detection", "anprox_oloyin_tribus_minima.weights")
OCR_MODEL = os.path.join(BASE_DIR, "ocr", "best.pt")                         # YOLOv8 OCR detector

LP_CONF_THRESHOLD = float(os.getenv("LP_CONF_THRESHOLD", 0.6))
OCR_CONF_THRESHOLD = float(os.getenv("OCR_CONF_THRESHOLD", 0.7))
NMS_THRESHOLD = float(os.getenv("NMS_THRESHOLD", 0.7))
FRAME_SKIP = int(os.getenv("FRAME_SKIP", 10))
MAX_CHAR_DIFF = int(os.getenv("MAX_CHAR_DIFF", 2))
MOTION_THRESHOLD = float(os.getenv("MOTION_THRESHOLD", 0.01))

OCR_CLASSES = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"

# API configuration
API_URL = os.getenv("API_URL", "https://kato-bms-api.surveillant.tech/api/v1/vehicle_entries")
API_KEY = os.getenv("API_KEY", "fe1558bc8037fecae995db31718f6661")

CAMERA_ID = os.getenv("CAMERA_ID", "83dde245-5df6-4211-aa4d-cef91be9e9d1")

os.makedirs(OUTPUT_ROOT, exist_ok=True)
os.makedirs(CROP_PLATE_DIR, exist_ok=True)
os.makedirs(CROP_VEHICLE_DIR, exist_ok=True)

# -----------------------------
# LOAD MODELS
# -----------------------------
_vehicle_model = YOLO(VEHICLE_MODEL)
_vehicle_model.to("cpu")

_lp_net = cv2.dnn.readNetFromDarknet(LP_CFG, LP_WEIGHTS)

_ocr_net = YOLO(OCR_MODEL)
_ocr_net.to("cpu")

_motion = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=40, detectShadows=True)





# Map YOLO labels to API-compatible vehicle_type
VEHICLE_TYPE_MAP = {
    "car": "unknown",
    "truck": "unknown",
    "bus": "unknown",
    "motorbike": "unknown"
}


# -----------------------------
# HELPERS
# -----------------------------


import pytz
from datetime import datetime

# -----------------------------
# Helper to get current IST time
# -----------------------------
def get_indian_time():
    ist = pytz.timezone("Asia/Kolkata")
    now = datetime.now(ist)
    return now.strftime("%Y-%m-%d %H:%M:%S.%f %z")  # includes microseconds + timezone offset




def is_close_match(a: str, b: str, max_differences: int = 2) -> bool:
    if not a or not b:
        return False
    a, b = a.lower(), b.lower()
    if abs(len(a) - len(b)) > 1:
        return False
    diffs = sum(1 for x, y in zip(a, b) if x != y)
    diffs += abs(len(a) - len(b))
    return diffs <= max_differences

def safe_crop(image, box):
    if image is None or box is None:
        return None
    xmin = int(box.get("xmin", 0))
    ymin = int(box.get("ymin", 0))
    xmax = int(box.get("xmax", 0))
    ymax = int(box.get("ymax", 0))
    H, W = image.shape[:2]
    xmin = max(0, min(xmin, W))
    xmax = max(0, min(xmax, W))
    ymin = max(0, min(ymin, H))
    ymax = max(0, min(ymax, H))
    if xmax <= xmin or ymax <= ymin:
        return None
    crop = image[ymin:ymax, xmin:xmax]
    if crop is None or crop.size == 0:
        return None
    return crop

def _get_output_layers(net):
    layer_names = net.getLayerNames()
    return [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

def _detect_yolov3(net, frame, conf_threshold=None):
    if frame is None or frame.size == 0:
        return []
    threshold = conf_threshold if conf_threshold is not None else LP_CONF_THRESHOLD
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(_get_output_layers(net))

    height, width = frame.shape[:2]
    boxes, confidences, class_ids = [], [], []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            if scores.size == 0:
                continue
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence > threshold:
                center_x, center_y = int(detection[0] * width), int(detection[1] * height)
                w, h = int(detection[2] * width), int(detection[3] * height)
                x, y = int(center_x - w / 2), int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(confidence)
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, threshold, NMS_THRESHOLD)
    results = []
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            results.append({
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
                "confidence": float(confidences[i]),
                "class_id": int(class_ids[i]),
            })
    return results

def _bb_iou(a, b):
    x_a, y_a = max(a["x"], b["x"]), max(a["y"], b["y"])
    x_b, y_b = min(a["x"] + a["width"], b["x"] + b["width"]), min(a["y"] + a["height"], b["y"] + b["height"])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    area_a, area_b = a["width"] * a["height"], b["width"] * b["height"]
    denom = max(area_a + area_b - inter, 1e-6)
    return inter / float(denom)

def _clean_objs(objects, threshold=0.1):
    for o1, o2 in combinations(objects, 2):
        if _bb_iou(o1, o2) <= threshold:
            continue
        if o1["confidence"] >= o2["confidence"]:
            o2["remove"] = True
        else:
            o1["remove"] = True
    return [x for x in objects if "remove" not in x]

def _inside(a, b):
    return (
        a["x"] > b["x"] and a["y"] > b["y"] and
        a["x"] + a["width"] < b["x"] + b["width"] and
        a["y"] + a["height"] < b["y"] + b["height"]
    )

def _remove_nested(objects):
    res = []
    for obj in objects:
        if any(_inside(obj, other) for other in objects if other is not obj and obj["confidence"] < other["confidence"]):
            continue
        res.append(obj)
    return res

def _pad_box(b, img_shape):
    H, W = img_shape[:2]
    pad_x = int(max(0, b["width"] * (0.3 * math.exp(-10 * b["width"] / max(W, 1)))))
    pad_y = int(max(0, b["height"] * (0.3 * math.exp(-10 * b["height"] / max(H, 1)))))
    b["x"] = max(0, b["x"] - pad_x)
    b["y"] = max(0, b["y"] - pad_y)
    b["width"]  = min(W - b["x"], b["width"]  + 2 * pad_x)
    b["height"] = min(H - b["y"], b["height"] + 2 * pad_y)
    return b

def _motion_ratio_inside(mask, box):
    if mask is None or mask.size == 0 or box is None:
        return 0.0
    x1, y1 = int(box["xmin"]), int(box["ymin"])
    x2, y2 = int(box["xmax"]), int(box["ymax"])
    H, W = mask.shape[:2]
    x1 = max(0, min(x1, W)); x2 = max(0, min(x2, W))
    y1 = max(0, min(y1, H)); y2 = max(0, min(y2, H))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = mask[y1:y2, x1:x2]
    total = roi.size
    if total == 0:
        return 0.0
    active = int(cv2.countNonZero(roi))
    return active / float(total)

# -----------------------------
# API SENDER
# -----------------------------
def send_to_api(plate, vehicle_type="normal", plate_crop_file=None, camera_id=CAMERA_ID, timestamp=None):
    """
    Send vehicle entry to API in the expected 'vehicle_entries[...]' nested form format.
    """
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f %z")  # like Postman example

    data = {
        "vehicle_entries[camera_id]": camera_id,
        "vehicle_entries[detected_time]": timestamp,
        # "vehicle_entries[vehicle_type]": vehicle_type,
        "vehicle_entries[number_plate]": plate,
        "vehicle_entries[offline_entry]": True,
    }

    files = {}
    if plate_crop_file and os.path.exists(plate_crop_file):
        files["vehicle_entries[number_plate_image]"] = open(plate_crop_file, "rb")

    headers = {"Authorization": f"API_KEY {API_KEY}"}

    print(data,headers)
    print(files)

    try:
        resp = requests.post(API_URL, data=data, files=files, headers=headers, timeout=10)
        if resp.status_code == 200 or resp.status_code == 201:
            print(f"[API] Sent plate {plate} successfully")
            print(f"[API] Response: {resp.status_code} {resp.text}")
        else:
            print(f"[API] Failed to send plate {plate}: {resp.status_code} {resp.text}")
    except Exception as e:
        print(f"[API] Error sending plate {plate}: {e}")
    finally:
        for f in files.values():
            f.close()


def open_capture(RTSP_URL: str):
    log.info(f"[RTSP] Attempting to open stream: {RTSP_URL}")

    # ---------- FFmpeg low-latency options (ffplay equivalent) ----------
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        "rtsp_transport;tcp|"
        # "fflags;nobuffer|"
        # "flags;low_delay|"
        # "analyzeduration;0|"
        # "probesize;32"
    )

    # ---------- Local webcam fallback ----------
    if RTSP_URL in ["0", None, ""]:
        log.info("[RTSP] Opening local webcam (0)")
        cap = cv2.VideoCapture(0)
        return cap if cap.isOpened() else None

    # ---------- HTTP / recordings ----------
    if RTSP_URL.startswith(("http://", "https://")) or ("recordings" in RTSP_URL):
        log.info("[RTSP] Opening HTTP/HTTPS stream")
        cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
        return cap if cap.isOpened() else None

    url = RTSP_URL
    cap = None

    # ---------- Try FFmpeg backend (3 attempts) ----------
    for attempt in range(1, 4):
        log.info(f"[RTSP] Open attempt {attempt}/3 using FFmpeg backend...")
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

        if cap.isOpened():
            break

        log.warning("[RTSP] FFmpeg backend failed, retrying...")
        cap.release()
        time.sleep(2)

    # ---------- Fallback ----------
    if not cap or not cap.isOpened():
        log.warning("[RTSP] Falling back to CAP_ANY backend...")
        cap = cv2.VideoCapture(url, cv2.CAP_ANY)

    if not cap.isOpened():
        log.error("[RTSP] FAILED to open RTSP stream with OpenCV.")
        cap.release()
        return None

    # ---------- Low-latency tuning ----------
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Optional timeout support (depends on OpenCV build)
    try:
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000)
    except Exception as e:
        log.debug(f"[RTSP] Timeout props not supported: {e}")

    # ---------- Stream info ----------
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps_str = f"{fps:.1f}" if fps and fps > 0 else "unknown"

    log.info(f"[RTSP] SUCCESS! Stream opened: {w}x{h} @ {fps_str} FPS")

    return cap

# -----------------------------
# CORE: process_video
# -----------------------------
def process_video(video_path: str, show_gui: bool = False):
    print(f"🎥 Starting LPR on {video_path}")
    created_files = []

    # if not os.path.exists(video_path) and video_path != 0:
    #     print(f"[ERROR] Video file not found: {video_path}")
    #     return created_files, []

    cap = open_capture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        return created_files, []

    today = datetime.now().strftime("%Y-%m-%d")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    csv_file = os.path.join(OUTPUT_ROOT, f"final_results_{today}.csv")

    votes = defaultdict(lambda: {
        "count": 0,
        "best_conf": 0.0,
        "best_frame": None,
        "best_box": None,
        "vehicle_box": None,
        "vehicle_type": None,
        "frame_id": None
    })

    frame_id = 0
    while True:
        grabbed = cap.grab()
        if not grabbed:
            break
        frame_id += 1

        if FRAME_SKIP > 1 and (frame_id % FRAME_SKIP != 0):
            continue

        ok, frame = cap.retrieve()
        if not ok or frame is None:
            continue

        fg_mask = _motion.apply(frame)

        # ---------------- Vehicle Detection ----------------
        v_results = _vehicle_model.predict(frame, verbose=False, conf=0.4, iou=0.5, max_det=50)
        if not v_results or len(v_results[0].boxes) == 0:
            continue

        for box in v_results[0].boxes:
            cls = int(box.cls[0])
            label = _vehicle_model.names.get(cls, str(cls))
            if label not in ["car", "truck", "bus", "motorbike"]:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            H, W = frame.shape[:2]
            x1, x2 = max(0, min(x1, W)), max(0, min(x2, W))
            y1, y2 = max(0, min(y1, H)), max(0, min(y2, H))
            if x2 <= x1 or y2 <= y1:
                continue

            vehicle_box_xyxy = {"xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2}
            vehicle_crop = frame[y1:y2, x1:x2]
            if vehicle_crop is None or vehicle_crop.size == 0:
                continue

            motion_ratio = _motion_ratio_inside(fg_mask, vehicle_box_xyxy)
            if motion_ratio < MOTION_THRESHOLD:
                continue

            # ---------------- Plate Detection ----------------
            lp_detections = _detect_yolov3(_lp_net, vehicle_crop, LP_CONF_THRESHOLD)
            lp_detections = _clean_objs(lp_detections)
            lp_detections = _remove_nested(lp_detections)
            if not lp_detections:
                continue

            for lp in lp_detections:
                lp = _pad_box(lp, vehicle_crop.shape)
                lx, ly, lw, lh = lp["x"], lp["y"], lp["width"], lp["height"]
                gx1, gy1 = x1 + lx, y1 + ly
                gx2, gy2 = gx1 + lw, gy1 + lh
                gx1, gx2 = max(0, min(gx1, W)), max(0, min(gx2, W))
                gy1, gy2 = max(0, min(gy1, H)), max(0, min(gy2, H))
                if gx2 <= gx1 or gy2 <= gy1:
                    continue

                lp_crop = frame[gy1:gy2, gx1:gx2]
                if lp_crop is None or lp_crop.size == 0:
                    continue

                # ---------------- OCR Detection ----------------
                ocr_results = _ocr_net.predict(lp_crop, verbose=False, conf=OCR_CONF_THRESHOLD, max_det=100)
                ocr_dets = []
                if ocr_results and len(ocr_results[0].boxes) > 0:
                    for box in ocr_results[0].boxes:
                        x1_, y1_, x2_, y2_ = map(int, box.xyxy[0])
                        cid = int(box.cls[0])
                        conf = float(box.conf[0])
                        ocr_dets.append({
                            "x": x1_,
                            "y": y1_,
                            "width": x2_ - x1_,
                            "height": y2_ - y1_,
                            "confidence": conf,
                            "class_id": cid,
                        })
                ocr_dets = _clean_objs(ocr_dets)
                ocr_dets = sorted(ocr_dets, key=lambda d: d["x"])

                ocr_text = "".join(OCR_CLASSES[d["class_id"]] for d in ocr_dets if 0 <= d["class_id"] < len(OCR_CLASSES))
                if not ocr_text.strip():
                    continue

                # Map YOLO vehicle label to API-compatible vehicle_type
                api_vehicle_type = VEHICLE_TYPE_MAP.get(label.lower(), "normal")

                # Save plate crop temporarily
                plate_file = os.path.join(CROP_PLATE_DIR, f"{ocr_text}_frame{frame_id}.jpg")
                if lp_crop is not None and lp_crop.size > 0:
                    cv2.imwrite(plate_file, lp_crop)
                    created_files.append(plate_file)

                # Send to API immediately
                send_to_api(
                    plate=ocr_text,
                    vehicle_type=api_vehicle_type,
                    plate_crop_file=plate_file,
                    camera_id=CAMERA_ID,
                    timestamp=get_indian_time()
                    # timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f %z")
                )

                # Draw boxes & text live
                if show_gui:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # vehicle
                    cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (0, 0, 255), 2)  # plate
                    cv2.putText(frame, ocr_text, (gx1, gy1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (255, 255, 0), 2, cv2.LINE_AA)

                # Aggregate vote (optional, for CSV + best frame)
                matched_key = next((p for p in votes if is_close_match(p, ocr_text, MAX_CHAR_DIFF)), None)
                canonical_plate = matched_key if matched_key else ocr_text
                entry = votes[canonical_plate]
                entry["count"] += 1
                lp_conf = float(lp.get("confidence", 0.0))
                if lp_conf > entry["best_conf"]:
                    entry.update({
                        "best_conf": lp_conf,
                        "best_frame": frame.copy(),
                        "best_box": {"xmin": gx1, "ymin": gy1, "xmax": gx2, "ymax": gy2},
                        "vehicle_box": vehicle_box_xyxy,
                        "vehicle_type": label,
                        "frame_id": frame_id
                    })


        if show_gui:
            cv2.imshow("LPR Live", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        print(f"[Frame {frame_id}] Processed ({len(votes)} active plates)")

    cap.release()
    if show_gui:
        cv2.destroyAllWindows()

    # ---------------- Aggregate + Write outputs ----------------
    results = []
    for plate, info in votes.items():
        if info["best_frame"] is None:
            continue

        frame = info["best_frame"]
        plate_crop = safe_crop(frame, info["best_box"])
        vehicle_crop = safe_crop(frame, info["vehicle_box"])

        plate_file = os.path.join(CROP_PLATE_DIR, f"{plate}_frame{info['frame_id']}.jpg")
        vehicle_file = ""

        if plate_crop is not None and plate_crop.size > 0:
            cv2.imwrite(plate_file, plate_crop)
            created_files.append(plate_file)

        if vehicle_crop is not None and vehicle_crop.size > 0:
            vehicle_file = os.path.join(CROP_VEHICLE_DIR, f"{plate}_frame{info['frame_id']}_vehicle.jpg")
            cv2.imwrite(vehicle_file, vehicle_crop)
            created_files.append(vehicle_file)

        results.append({
            "timestamp": timestamp,
            "frame_id": info["frame_id"],
            "plate": plate,
            "votes": info["count"],
            "confidence": info["best_conf"],
            "vehicle_type": info.get("vehicle_type", "unknown"),
            "plate_crop": plate_file,
            "vehicle_crop": vehicle_file,
            "plate_crop_data": plate_crop if plate_crop is not None else None,
            "vehicle_crop_data": vehicle_crop if vehicle_crop is not None else None
        })

        # # Send to API
        # send_to_api(
        #     plate,
        #     vehicle_type=info.get("vehicle_type", "unknown"),
        #     plate_crop_file=plate_file,
        #     camera_id=CAMERA_ID,
        #     timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f %z")
        # )

    # CSV output
    file_exists = os.path.isfile(csv_file)
    with open(csv_file, "a", newline="") as csvfile:
        fieldnames = ["timestamp", "frame_id", "plate", "votes", "confidence",
                      "vehicle_type", "plate_crop", "vehicle_crop"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction='ignore')
        if not file_exists:
            writer.writeheader()
        writer.writerows(results)

    print(f"✅ Done. Crops + CSV saved in {OUTPUT_ROOT}")
    return created_files, results

# -----------------------------
# USAGE EXAMPLE
# -----------------------------
if __name__ == "__main__":
    # video_path = 0  # webcam, or path like "video.mp4"
    RTSP_URL = os.getenv("RTSP_URL", "")
    show_gui = os.getenv("SHOW_LPR_WINDOW", "False").lower() in ["1", "true", "yes"]
    created_files, results = process_video(RTSP_URL, show_gui=show_gui)

    print(f"Created files: {len(created_files)}")
    print(f"Results found: {len(results)}")
    for result in results:
        print(f"  - Plate: {result['plate']}, Confidence: {result['confidence']:.2f}, Votes: {result['votes']}")