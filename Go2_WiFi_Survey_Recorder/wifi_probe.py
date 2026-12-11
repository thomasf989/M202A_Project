"""Run on a Linux radio travelling with the robot: python3 wifi_probe.py wlan0 http://HOST:8080"""
import argparse
import json
import os
import shutil
import re
import subprocess
import time
import urllib.request


def read_link(output):
    patterns = {"bssid": r"Connected to ([0-9a-fA-F:]{17})",
                "ssid": r"^\s*SSID: (.*)$", "rssi_dbm": r"signal:\s*(-?\d+) dBm",
                "frequency_mhz": r"freq:\s*(\d+)"}
    matches = {k: re.search(v, output, re.MULTILINE) for k, v in patterns.items()}
    if not all(matches.values()):
        raise ValueError("No associated Wi-Fi link with RSSI")
    values = {k: m.group(1) for k, m in matches.items()}
    for key in ("rssi_dbm", "frequency_mhz"):
        values[key] = int(values[key])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface")
    parser.add_argument("console")
    args = parser.parse_args()
    search_path = os.pathsep.join([os.environ.get("PATH", ""), "/usr/sbin", "/sbin"])
    iw = shutil.which("iw", path=search_path)
    if not iw:
        parser.exit(1, "Cannot find iw in PATH, /usr/sbin or /sbin.\n")
    while True:
        try:
            result = subprocess.run([iw, "dev", args.interface, "link"], check=True,
                                    capture_output=True, text=True, timeout=3)
            sample = read_link(result.stdout)
            sample["sensor_unix_s"] = time.time()
            request = urllib.request.Request(args.console.rstrip("/") + "/wifi",
                                             data=json.dumps(sample).encode(),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=2) as response:
                print(sample["rssi_dbm"], response.read().decode(), flush=True)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(error, flush=True)
        time.sleep(1)


if __name__ == "__main__":
    main()
