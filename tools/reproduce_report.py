#!/usr/bin/env python3
"""Recompute saved photo statistics and replay the two Go2 Wi-Fi survey pools."""

import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "artifacts" / "replay"
POOL_NAMES = ("first_route", "combined_routes")
BLOCK_SECONDS = 30
BUFFER_SECONDS = 5
RADIUS_METERS = 1.5
NEIGHBORS = 8


@dataclass(frozen=True)
class Reading:
    route: int
    time: float
    position: tuple[float, float, float]
    signal: float


def read_json(filename):
    return json.loads((DATA / filename).read_text())


def desktop_metrics():
    data = read_json("desktop-polycam-batch.json")
    queries = data["queries"]
    results = {}
    for condition, version in zip(("before", "after"), data["versions"]):
        times = [row[f"seconds_{condition}"] for row in queries]
        results[version] = {
            "queries": len(queries),
            "localized": sum(row[f"localized_{condition}"] for row in queries),
            "passed_10cm_5deg": sum(row[f"passed_{condition}"] for row in queries),
            "median_seconds": statistics.median(times),
            "p90_seconds": statistics.quantiles(times, n=10, method="inclusive")[8],
        }
    return results


def pose_metrics():
    queries = read_json("go2-pose-replay.json")
    results = {}
    for condition in POOL_NAMES:
        accepted = [row[condition] for row in queries if row[condition]["accepted"]]
        results[condition] = {
            "accepted": len(accepted),
            "queries": len(queries),
            "median_accepted_translation_m": statistics.median(row["m"] for row in accepted),
        }
    return results


def estimate(position, training):
    neighbors = []
    for sample in training:
        distance = math.dist(position, sample.position)
        if distance <= RADIUS_METERS:
            neighbors.append((distance, sample.signal))
    neighbors.sort(key=lambda neighbor: neighbor[0])
    neighbors = neighbors[:NEIGHBORS]
    if not neighbors:
        return None
    if neighbors[0][0] < 0.01:
        return neighbors[0][1]
    weights = [1.0 / max(distance * distance, 0.0001) for distance, _ in neighbors]
    return sum(weight * signal for weight, (_, signal) in zip(weights, neighbors)) / sum(weights)


def replay_wifi():
    pools = {name: [] for name in POOL_NAMES}
    with (DATA / "go2-wifi-samples.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            pools[row["pool"]].append(Reading(
                route=int(row["route"]),
                time=float(row["seconds_from_start"]),
                position=(float(row["x_m"]), float(row["y_m"]), float(row["z_m"])),
                signal=float(row["rssi_dbm"]),
            ))

    queries = pools["combined_routes"]
    start_times = {route: min(row.time for row in queries if row.route == route) for route in (1, 2)}
    coverage = {name: 0 for name in pools}
    errors = {name: [] for name in pools}
    for query in queries:
        origin = start_times[query.route]
        block_start = origin + BLOCK_SECONDS * math.floor((query.time - origin) / BLOCK_SECONDS)
        left = block_start - BUFFER_SECONDS
        right = block_start + BLOCK_SECONDS + BUFFER_SECONDS
        predictions = {}
        for name, samples in pools.items():
            training = (row for row in samples if row.time < left or row.time >= right)
            predicted = estimate(query.position, training)
            if predicted is not None:
                coverage[name] += 1
                predictions[name] = predicted
        if len(predictions) == len(pools):
            for name, predicted in predictions.items():
                errors[name].append(abs(predicted - query.signal))

    return {
        "queries": len(queries),
        "coverage": coverage,
        "shared_count": len(errors["first_route"]),
        "shared_mae_db": {name: statistics.mean(values) for name, values in errors.items()},
    }


def physical_capture_summary():
    with (DATA / "go2-later-route-trace.csv").open(newline="") as source:
        frames = list(csv.DictReader(source))
    samples = {}
    for row in frames:
        if row["wifi_elapsed_s"]:
            samples.setdefault(row["wifi_elapsed_s"], int(row["rssi_dbm"]))
    values = samples.values()
    return {
        "frames": len(frames),
        "distinct_readings": len(samples),
        "frequency_mhz": sorted({int(row["frequency_mhz"]) for row in frames if row["frequency_mhz"]}),
        "minimum_dbm": min(values),
        "maximum_dbm": max(values),
        "spread_db": max(values) - min(values),
    }


def main():
    print(json.dumps(
        {
            "desktop_polycam_saved_timings": desktop_metrics(),
            "go2_later_physical_capture": physical_capture_summary(),
            "go2_saved_pose_replay": pose_metrics(),
            "go2_wifi_recorded_report": read_json("go2-wifi-reported.json"),
            "go2_wifi_replay_from_published_samples": replay_wifi(),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
