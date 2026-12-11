"""One folder per survey, with one indexed observation per scheduled second."""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent / "recordings"


def read(fetch, path):
    try:
        data, headers = fetch(path, timeout=0.85)
        return data, headers, time.time(), None
    except Exception as exc:
        return None, {}, time.time(), str(exc)


def capture(fetch, pool, folder, idx, scheduled):
    image_task = pool.submit(read, fetch, "/frame.jpg")
    state_task = pool.submit(read, fetch, "/state.json")
    raw, _, at, state_error = state_task.result()
    image, headers, image_at, frame_error = image_task.result()
    state = json.loads(raw) if raw else {}
    ages = state.get("age", {})
    row = dict(index=idx, scheduled_unix_s=scheduled, state_read_unix_s=at,
               age_s=ages, photo=None, issues={}, telemetry={})
    if state_error:
        row["issues"]["state"] = state_error
    for key in ("odom", "map_pose", "imu", "wifi", "state", "joints", "cloud", "map"):
        age = ages.get(key)
        row["telemetry"][key] = state.get(key)
        if key in ("odom", "map_pose", "imu", "wifi"):
            limit = 4 if key == "wifi" else 1
            if (state.get(key) is None or age is None or not 0 <= age <= limit
                    or abs(at - age - scheduled) > limit):
                row["telemetry"][key] = None
                row["issues"][key] = "missing_or_stale"
    if row["telemetry"]["odom"] is None:
        row["telemetry"]["map_pose"] = None
        row["issues"]["map_pose"] = "no_fresh_odometry"
    try:
        age = float(headers.get("X-Frame-Age", "nan"))
    except ValueError:
        age = float("nan")
    if image and image.startswith(b'\xff\xd8') and 0 <= age <= 1 and abs(image_at-age-scheduled)<=1:
        name = f"{idx:06}.jpg"
        (folder / name).write_bytes(image)
        row.update(photo=name, frame_unix_s_estimate=image_at-age)
        if headers.get("X-Sensor-Meta"):
            row["backpack_camera"] = json.loads(headers["X-Sensor-Meta"])
    else:
        row["issues"]["photo"] = frame_error or "missing_or_stale"
    return row


class Recorder:
    def __init__(self, fetch, root=ROOT, cloud_fetch=None):
        self.cloud_fetch = cloud_fetch
        root = Path(os.environ.get("GO2_RECORDINGS_DIR", root))
        self.fetch, self.root = fetch, root
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.name, self.count, self.error = "", 0, ""
        self.quality = {}

    def status(self):
        with self.lock:
            return dict(running=bool(self.thread and self.thread.is_alive()),
                        name=self.name, count=self.count, error=self.error, quality=self.quality.copy())

    def toggle(self, active):
        with self.lock:
            if self.thread and self.thread.is_alive():
                if not active:
                    self.stop_event.set()
                return
            if not active:
                return
            name = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:6]
            folder = self.root / name
            folder.mkdir(parents=True)
            self.name, self.count, self.error = name, 0, ""
            self.quality = dict(photo=0, odom=0, wifi=0)
            self.stop_event.clear()
            self.thread = threading.Thread(target=self.run, args=(folder,), daemon=True)
            self.thread.start()

    def read_cloud(self):
        data, headers = self.cloud_fetch()
        return data, json.loads(headers["X-Sensor-Meta"]), time.time() - float(headers["X-Frame-Age"])

    def run(self, folder):
        start, wall, idx = time.monotonic(), time.time(), 0
        try:
            with (folder / "samples.jsonl").open("a", buffering=1) as log, ThreadPoolExecutor(3) as pool:
                while not self.stop_event.wait(max(0, start + idx - time.monotonic())):
                    if time.monotonic() - start - idx >= 1:
                        row = dict(index=idx, scheduled_unix_s=wall+idx, photo=None,
                                   telemetry={}, issues={"tick": "missed_deadline"})
                    else:
                        cloud_job = pool.submit(self.read_cloud) if self.cloud_fetch else None
                        row = capture(self.fetch, pool, folder, idx, wall+idx)
                        if cloud_job:
                            try:
                                data, meta, received = cloud_job.result()
                                if abs(received - (wall + idx)) > 1:
                                    raise ValueError("missing_or_stale")
                                name = f"{idx:06}_cloud.bin"
                                (folder / name).write_bytes(data)
                                row["backpack_lidar"] = dict(meta, file=name, received_unix_s_estimate=received)
                            except (OSError, ValueError) as error:
                                row["issues"]["backpack_lidar"] = str(error)
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    idx += 1
                    with self.lock:
                        self.count = idx
                        for key in self.quality:
                            value = row.get("photo") if key == "photo" else row["telemetry"].get(key)
                            self.quality[key] += int(value is not None)
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
