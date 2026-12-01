"""Local Road Watch: YOLO vehicle counting, YOLO plate detection, and OCR."""
import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import easyocr
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck
DEFAULT_VEHICLE_MODEL = PROJECT_DIR / "yolo26n.pt"
DEFAULT_PLATE_MODEL = PROJECT_DIR / "models" / "alpr_26n.pt"
PLATE_MODEL_REPO = "ishaqinu/yolo26n-license-plate-detection"
PLATE_MODEL_FILE = "alpr_26n.pt"
OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def ensure_plate_model(model_path):
    """Use the bundled plate weights; fetch them from HF if the file is missing."""
    model_path = Path(model_path)
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        hf_hub_download(
            repo_id=PLATE_MODEL_REPO,
            filename=PLATE_MODEL_FILE,
            local_dir=str(model_path.parent),
        )
    )


def read_plate(reader, crop):
    """Read plate characters from a crop and return (text, OCR confidence)."""
    if crop is None or crop.size == 0:
        return "", 0.0

    height, width = crop.shape[:2]
    scale = max(2, min(4, 320 // max(width, 1)))
    crop = cv2.resize(crop, (width * scale, height * scale), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    try:
        candidates = reader.readtext(
            gray,
            detail=1,
            paragraph=False,
            allowlist=OCR_ALLOWLIST,
            batch_size=1,
        )
    except Exception:
        return "", 0.0

    if not candidates:
        return "", 0.0
    _, raw_text, confidence = max(candidates, key=lambda item: float(item[2]))
    text = re.sub(r"[^A-Z0-9]", "", str(raw_text).upper())
    confidence = float(confidence)
    return (text if len(text) >= 4 else ""), confidence


class VehicleMonitor:
    def __init__(self, source, vehicle_weights, plate_weights, line_fraction=0.62):
        self.source = source
        self.vehicle_weights = Path(vehicle_weights)
        self.plate_weights = Path(plate_weights)
        self.line_fraction = line_fraction
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.latest_jpeg = None
        self.count = 0
        self.running = False
        self.state = "Loading YOLO and OCR models…"
        self.error = None
        self.recent_plates = []
        self.pass_log = []
        self.pass_by_vehicle_id = {}
        self.plate_by_vehicle_id = {}
        self.plates_in_frame = 0
        self.thread = threading.Thread(target=self._process_video, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)

    def snapshot(self):
        with self.lock:
            return self.latest_jpeg, self._status_unlocked()

    def _status_unlocked(self):
        source_name = f"Webcam {self.source}" if isinstance(self.source, int) else Path(self.source).name
        return {
            "vehicle_count": self.count,
            "running": self.running,
            "state": self.state,
            "source": source_name,
            "error": self.error,
            "plates_in_frame": self.plates_in_frame,
            "recent_plates": list(self.recent_plates),
            "plate_passes": [
                {key: value for key, value in item.items() if not key.startswith("_")}
                for item in self.pass_log
            ],
        }

    def status(self):
        with self.lock:
            return self._status_unlocked()

    def _set_state(self, state, running=None, error=None):
        with self.lock:
            self.state = state
            if running is not None:
                self.running = running
            if error is not None:
                self.error = error

    def _record_plate(self, text, plate_confidence, ocr_confidence, vehicle_track_id=None):
        record = {
            "text": text,
            "plate_confidence": round(float(plate_confidence), 3),
            "ocr_confidence": round(float(ocr_confidence), 3),
            "seen_at": time.strftime("%H:%M:%S"),
        }
        with self.lock:
            self.recent_plates = [
                record,
                *[old for old in self.recent_plates if old["text"] != text],
            ][:8]
            if vehicle_track_id is not None:
                self.plate_by_vehicle_id[vehicle_track_id] = record
                pass_record = self.pass_by_vehicle_id.get(vehicle_track_id)
                if pass_record is not None:
                    pass_record.update({
                        "plate_number": text,
                        "plate_status": "Read",
                        "plate_confidence": record["plate_confidence"],
                        "ocr_confidence": record["ocr_confidence"],
                    })

    def _process_video(self):
        cap = None
        try:
            if not self.vehicle_weights.exists():
                raise FileNotFoundError(f"Vehicle YOLO weights not found: {self.vehicle_weights}")

            plate_weights = ensure_plate_model(self.plate_weights)
            vehicle_model = YOLO(str(self.vehicle_weights))
            plate_model = YOLO(str(plate_weights), task="detect")
            ocr_dir = PROJECT_DIR / "models" / "easyocr"
            ocr_dir.mkdir(parents=True, exist_ok=True)
            reader = easyocr.Reader(
                ["en"],
                gpu=False,
                model_storage_directory=str(ocr_dir),
                user_network_directory=str(ocr_dir / "user_network"),
                verbose=False,
            )

            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video source: {self.source}")

            with self.lock:
                self.running = True
                self.state = "OpenCV, YOLO plate detector, and OCR connected"

            last_y_by_id = {}
            counted_ids = set()
            plate_ocr_cache = {}
            frame_number = 0
            plate_detection_every = 3
            source_fps = cap.get(cv2.CAP_PROP_FPS)
            frame_interval = 1.0 / source_fps if source_fps and source_fps > 0 else 0.04

            while not self.stop_event.is_set():
                frame_started = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    if isinstance(self.source, int):
                        self._set_state("Camera feed stopped", running=False)
                    else:
                        self._set_state("Video finished · count held", running=False)
                    break

                frame_number += 1
                height, width = frame.shape[:2]
                line_y = max(1, min(height - 1, int(height * self.line_fraction)))

                vehicle_result = vehicle_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=VEHICLE_CLASSES,
                    conf=0.25,
                    imgsz=640,
                    verbose=False,
                )[0]
                vehicle_boxes = vehicle_result.boxes
                vehicle_draw = []
                if vehicle_boxes is not None and vehicle_boxes.id is not None:
                    coordinates = vehicle_boxes.xyxy.cpu().numpy().astype(int)
                    track_ids = vehicle_boxes.id.int().cpu().tolist()
                    class_ids = vehicle_boxes.cls.int().cpu().tolist()
                    confidences = vehicle_boxes.conf.cpu().tolist()
                    for (x1, y1, x2, y2), track_id, class_id, confidence in zip(
                        coordinates, track_ids, class_ids, confidences
                    ):
                        vehicle_name = vehicle_model.names.get(class_id, "vehicle")
                        center_y = (y1 + y2) // 2
                        previous_y = last_y_by_id.get(track_id)
                        crossed = previous_y is not None and (
                            (previous_y < line_y <= center_y)
                            or (previous_y > line_y >= center_y)
                        )
                        if track_id not in counted_ids and crossed:
                            with self.lock:
                                self.count += 1
                                plate_record = self.plate_by_vehicle_id.get(track_id)
                                pass_record = {
                                    "pass_number": self.count,
                                    "plate_number": plate_record["text"] if plate_record else "",
                                    "plate_status": "Read" if plate_record else "Not readable yet",
                                    "plate_confidence": plate_record["plate_confidence"] if plate_record else 0,
                                    "ocr_confidence": plate_record["ocr_confidence"] if plate_record else 0,
                                    "vehicle_type": vehicle_name,
                                    "seen_at": time.strftime("%H:%M:%S"),
                                    "_vehicle_track_id": track_id,
                                }
                                self.pass_log.insert(0, pass_record)
                                self.pass_by_vehicle_id[track_id] = pass_record
                            counted_ids.add(track_id)
                        last_y_by_id[track_id] = center_y
                        vehicle_draw.append((x1, y1, x2, y2, track_id, vehicle_name, confidence))

                plate_draw = []
                run_plate_detection = frame_number % plate_detection_every == 1
                if run_plate_detection:
                    plate_result = plate_model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        conf=0.25,
                        imgsz=640,
                        verbose=False,
                    )[0]
                    plate_boxes = plate_result.boxes
                    if plate_boxes is not None and len(plate_boxes) > 0:
                        coordinates = plate_boxes.xyxy.cpu().numpy().astype(int)
                        confidences = plate_boxes.conf.cpu().tolist()
                        track_ids = (
                            plate_boxes.id.int().cpu().tolist()
                            if plate_boxes.id is not None
                            else list(range(len(coordinates)))
                        )
                        for (x1, y1, x2, y2), track_id, plate_confidence in zip(
                            coordinates, track_ids, confidences
                        ):
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(width, x2), min(height, y2)
                            plate_center_x = (x1 + x2) // 2
                            plate_center_y = (y1 + y2) // 2
                            containing_vehicles = [
                                (vehicle[4], (vehicle[2] - vehicle[0]) * (vehicle[3] - vehicle[1]))
                                for vehicle in vehicle_draw
                                if vehicle[0] <= plate_center_x <= vehicle[2]
                                and vehicle[1] <= plate_center_y <= vehicle[3]
                            ]
                            vehicle_track_id = (
                                min(containing_vehicles, key=lambda match: match[1])[0]
                                if containing_vehicles else None
                            )
                            cached = plate_ocr_cache.get(track_id)
                            should_read = (
                                cached is None
                                or frame_number - cached["last_seen"] > 90
                                or (
                                    cached["ocr_confidence"] < 0.35
                                    and frame_number - cached["last_ocr"] >= 12
                                )
                            )
                            if should_read:
                                text, ocr_confidence = read_plate(reader, frame[y1:y2, x1:x2])
                                plate_ocr_cache[track_id] = {
                                    "text": text,
                                    "ocr_confidence": ocr_confidence,
                                    "last_ocr": frame_number,
                                    "last_seen": frame_number,
                                }
                            else:
                                text = cached["text"]
                                ocr_confidence = cached["ocr_confidence"]
                                cached["last_seen"] = frame_number

                            if text and ocr_confidence >= 0.20:
                                self._record_plate(
                                    text, plate_confidence, ocr_confidence, vehicle_track_id
                                )
                                label = f"{text} · OCR {ocr_confidence:.2f}"
                            else:
                                label = "Plate detected · reading unclear"
                            plate_draw.append((x1, y1, x2, y2, label))

                with self.lock:
                    if run_plate_detection:
                        self.plates_in_frame = len(plate_draw)
                    total = self.count

                # Draw after OCR so boxes and labels do not contaminate plate crops.
                for x1, y1, x2, y2, track_id, name, confidence in vehicle_draw:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 170), 2)
                    cv2.putText(
                        frame,
                        f"{name} {confidence:.2f} · ID {track_id}",
                        (x1, max(y1 - 9, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 210, 170),
                        2,
                    )
                for x1, y1, x2, y2, label in plate_draw:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 165, 255), 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, min(y2 + 20, height - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (30, 165, 255),
                        2,
                    )

                cv2.line(frame, (0, line_y), (width - 1, line_y), (35, 235, 155), 3)
                cv2.rectangle(frame, (10, 10), (350, 58), (18, 34, 40), -1)
                cv2.putText(
                    frame,
                    f"VEHICLE PASSES: {total}",
                    (21, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                )
                encoded, buffer = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                )
                if encoded:
                    with self.lock:
                        self.latest_jpeg = buffer.tobytes()
                        self.state = "Detecting plates and counting vehicle passes"

                if not isinstance(self.source, int):
                    remaining = frame_interval - (time.monotonic() - frame_started)
                    if remaining > 0:
                        self.stop_event.wait(remaining)

        except Exception as exc:
            self._set_state("YOLO / OCR could not start", running=False, error=str(exc))
        finally:
            if cap is not None:
                cap.release()
            with self.lock:
                self.running = False


def make_handler(monitor):
    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "RoadWatch/1.0"

        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/api/status":
                body = json.dumps(monitor.status()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if route == "/video_feed":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    first_frame_deadline = time.monotonic() + 60
                    while True:
                        frame, status = monitor.snapshot()
                        if frame:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                            self.wfile.write(frame + b"\r\n")
                            self.wfile.flush()
                            if not status["running"]:
                                time.sleep(0.5)
                                continue
                        elif status["error"] or time.monotonic() >= first_frame_deadline:
                            break
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            if route in ("/", "/index.html", "/weather.html"):
                page_name = "weather.html" if route == "/weather.html" else "index.html"
                page = PROJECT_DIR / page_name
                if page.exists():
                    body = page.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404, f"Dashboard page {page_name} was not found")
                return

            self.send_error(404, "Not found")

        def log_message(self, fmt, *args):
            print("[dashboard] " + fmt % args)

    return DashboardHandler


def parse_source(value):
    if value.isdigit():
        return int(value)
    path = Path(value).expanduser()
    resolved = path if path.is_absolute() else PROJECT_DIR / path
    return str(resolved)


def main():
    parser = argparse.ArgumentParser(description="Run Road Watch with vehicle counting and plate OCR.")
    parser.add_argument("--source", default="video.mp4", help="Video path (default: video.mp4) or camera index, e.g. 0")
    parser.add_argument("--model", default=str(DEFAULT_VEHICLE_MODEL), help="Vehicle YOLO weights")
    parser.add_argument("--plate-model", default=str(DEFAULT_PLATE_MODEL), help="License-plate YOLO weights")
    parser.add_argument("--host", default="127.0.0.1", help="Local web host")
    parser.add_argument("--port", type=int, default=8000, help="Dashboard port")
    parser.add_argument("--line", type=float, default=0.62, help="Counting line position as a frame-height fraction")
    args = parser.parse_args()

    vehicle_model_path = Path(args.model).expanduser()
    if not vehicle_model_path.is_absolute():
        vehicle_model_path = PROJECT_DIR / vehicle_model_path
    plate_model_path = Path(args.plate_model).expanduser()
    if not plate_model_path.is_absolute():
        plate_model_path = PROJECT_DIR / plate_model_path

    monitor = VehicleMonitor(
        parse_source(args.source), vehicle_model_path, plate_model_path, args.line
    )
    monitor.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(monitor))
    print(f"Road Watch dashboard: http://{args.host}:{args.port}")
    print(f"Source: {args.source} | Vehicle model: {vehicle_model_path}")
    print(f"Plate model: {plate_model_path} | OCR: EasyOCR English (local)")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping Road Watch…")
    finally:
        server.server_close()
        monitor.stop()


if __name__ == "__main__":
    main()
