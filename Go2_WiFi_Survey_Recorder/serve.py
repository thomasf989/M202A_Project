"""Local Mac frontend for the Go2 survey console. Uses only Python's standard library."""
import datetime
import io
import json
import math
import re
from recorder import Recorder
import sys
import time
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import os
BASE = os.environ.get("GO2_BACKEND", "http://192.168.64.2:8080").rstrip("/")
PORT = 8766
PAGE = Path(__file__).with_name("index.html")


def upstream(path, payload=None, timeout=4):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(), response.headers


BACKPACK = os.environ.get("GO2_BACKPACK_URL", "")


def sensor(kind, timeout=1):
    with urllib.request.urlopen(BACKPACK + "/" + kind, timeout=timeout) as response:
        return response.read(), response.headers


def survey_fetch(path, timeout=4):
    if BACKPACK and path == "/frame.jpg":
        return sensor("image", timeout)
    return upstream(path, timeout=timeout)


recorder = Recorder(survey_fetch, cloud_fetch=(lambda: sensor("cloud")) if BACKPACK else None)
DIRECTIONS = {"up": [.3, 0, 0], "down": [-.3, 0, 0], "left": [0, .2, 0],
              "right": [0, -.2, 0], "ccw": [0, 0, .6], "cw": [0, 0, -.6]}


def state():
    return json.loads(upstream("/state.json", timeout=10)[0], parse_constant=lambda _: None)


def photo():
    image, headers = survey_fetch("/frame.jpg")
    at = time.time()
    age = float(headers["X-Frame-Age"])
    if not math.isfinite(age) or not 0 <= age <= 1:
        raise ValueError("The camera frame is stale.")
    snapshot = state()
    read_at = time.time()
    ages = snapshot["age"]
    fresh = lambda key, limit: 0 <= ages.get(key, 99999) <= limit
    recent = read_at - at + age <= 1
    meta = {
        "frame_received_unix_s_estimate": at - age,
        "state_read_unix_s": read_at,
        "association": "Nearby latest samples by host receipt time; robot body pose",
        "odometry": snapshot.get("odom") if recent and fresh("odom", 1) else None,
        "map_body_pose": snapshot.get("map_pose") if recent and fresh("odom", 1) and fresh("map_pose", 1) else None,
        "wifi": snapshot.get("wifi") if recent and fresh("wifi", 4) else None,
        "age_s": {k: ages.get(k) for k in ("camera", "odom", "map_pose", "wifi")},
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("photo.jpg", image)
        if BACKPACK:
            meta["backpack_camera"] = json.loads(headers["X-Sensor-Meta"])
            try:
                cloud, info = sensor("cloud")
                if abs(time.time() - float(info["X-Frame-Age"]) - (at - age)) > 1:
                    raise ValueError("The point cloud and photo timestamps differ by more than one second.")
                meta["backpack_lidar"] = dict(json.loads(info["X-Sensor-Meta"]), file="cloud.bin")
                z.writestr("cloud.bin", cloud)
            except (OSError, ValueError) as exc:
                meta["backpack_lidar_error"] = str(exc)
        z.writestr("sample.json", json.dumps(meta, ensure_ascii=False, indent=2))
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind, status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", 'attachment; filename="' + filename + '"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.send_error(403)
        p = self.path.split("?")[0]
        try:
            if p == "/":
                return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if p == "/session":
                return self.send(json.dumps(dict(recorder.status(), backpack_url=BACKPACK, edition="go2-english-submit")).encode(), "application/json")
            if p == "/control":
                return self.send(upstream("/control")[0], "application/json")
            if p == "/state":
                s = state()
                fields = ("wifi", "age", "map_pose", "odom", "rec")
                view = {k: s.get(k) for k in fields}
                if BACKPACK:
                    view["backpack"] = True
                    try:
                        ages = json.loads(sensor("status")[0])
                        view["age"]["camera"] = ages.get("image")
                        view["backpack_cloud_age"] = ages.get("cloud")
                        view["camera_error"] = ages.get("camera_error")
                    except OSError:
                        view["age"]["camera"] = None
                return self.send(json.dumps(view).encode(), "application/json")
            if p == "/preview":
                return self.send((sensor("image") if BACKPACK else upstream("/camera.jpg"))[0], "image/jpeg")
            if p == "/photo":
                name = datetime.datetime.now().strftime("room_%Y%m%d_%H%M%S_%f.zip")
                return self.send(photo(), "application/zip", filename=name)
            return self.send_error(404)
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.send(str(error).encode(), "text/plain; charset=utf-8", 503)

    def do_POST(self):
        if self.path not in ("/record", "/drive"):
            return self.send_error(404)
        if self.headers.get("Origin") != "http://" + str(self.headers.get("Host")) or self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length < 128:
                return self.send_error(400)
            body = json.loads(self.rfile.read(length))
            if self.path == "/drive":
                client, key = body["client"], body["key"]
                if not re.fullmatch("[a-z0-9]{8,40}", client) or key not in (*DIRECTIONS, "stop", "stand"):
                    return self.send_error(400)
                cmd = {"move": DIRECTIONS[key]} if key in DIRECTIONS else {"action": key}
                upstream("/cmd", dict(cmd, client=client, console=True), timeout=.45)
                return self.send(b"{}", "application/json")
            active = body["record"]
            if type(active) is not bool:
                return self.send_error(400)
            recorder.toggle(active)
            self.send(b"{}", "application/json")
        except urllib.error.HTTPError as error:
            self.send(str(error).encode(), "text/plain", error.code)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.send(str(error).encode(), "text/plain", 503)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    if len(sys.argv) > 1:
        PORT = int(sys.argv[1])
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
