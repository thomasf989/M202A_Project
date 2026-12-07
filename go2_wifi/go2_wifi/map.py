"""Fuse a NESL ROS 2 bag with RSSI observations from the Wi-Fi dashboard."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from heatmap import graph
from reference import registration, points
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation, Slerp


def cloud_xyz(m):
    """Decode XYZ including padding between points or rows."""
    fields = {f.name: f for f in m.fields}
    axes = [fields[k] for k in "xyz"]
    if any(f.datatype != 7 or f.count != 1 for f in axes):
        raise ValueError("Expected NESL float32 XYZ fields")
    dt = np.dtype(dict(names=list("xyz"), formats=[(">f4" if m.is_bigendian else "<f4")]*3,
                       offsets=[f.offset for f in axes], itemsize=m.point_step))
    arr = np.ndarray((m.height, m.width), dtype=dt, buffer=m.data,
                     strides=(m.row_step, m.point_step))
    xyz = np.column_stack([arr[k].ravel() for k in "xyz"])
    return xyz[np.isfinite(xyz).all(axis=1)]


def load_bag(path):
    poses, cells = {}, {}
    with AnyReader([path], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as bag:
        channels = [c for c in bag.connections if c.topic in ("/odom", "/point_cloud2")]
        if len({c.topic for c in channels}) != 2:
            raise ValueError("Record both Lidar and Robot pose in the dashboard")
        for c, _, raw in bag.messages(connections=channels):
            m = bag.deserialize(raw, c.msgtype)
            if m.header.frame_id.strip("/") != "odom":
                raise ValueError(f"Expected odom-frame {c.topic}, got {m.header.frame_id}")
            if c.topic == "/odom":
                if m.child_frame_id.strip("/") != "base_link":
                    raise ValueError("Expected single-robot base_link")
                s = m.header.stamp
                p, q = m.pose.pose.position, m.pose.pose.orientation
                poses[s.sec + s.nanosec * 1e-9] = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
            else:
                xyz = cloud_xyz(m)
                keys = np.floor(xyz / 0.08).astype(np.int64)
                _, first = np.unique(keys, axis=0, return_index=True)
                for i in first:
                    cells.setdefault(tuple(keys[i]), xyz[i].tolist())
    if len(poses) < 2 or not cells:
        raise ValueError("Recording has insufficient poses or no valid LiDAR geometry")
    times = np.array(sorted(poses))
    return times, np.array([poses[t] for t in times]), np.array(list(cells.values()))


def locate(times, poses, t, offset, max_gap):
    if t < times[0] or t > times[-1]:
        return None
    i = min(np.searchsorted(times, t, side="right") - 1, len(times)-2)
    bounds = times[i:i+2]
    if bounds[1] - bounds[0] > max_gap:
        return None
    a = (t - bounds[0]) / (bounds[1] - bounds[0])
    pos = (1-a)*poses[i,:3] + a*poses[i+1,:3]
    rot = Slerp(bounds, Rotation.from_quat(poses[i:i+2,3:]))([t])[0]
    return pos + rot.apply(offset)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bag", "csv", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--antenna", type=float, nargs=3, required=True, metavar=("X","Y","Z"))
    p.add_argument("--max-gap", type=float, default=0.75)
    p.add_argument("--radius", type=float, default=1.5, help="Wi-Fi interpolation radius in meters")
    p.add_argument("--floor-z", type=float, help="Floor elevation in odom meters; default: fifth percentile of scan Z")
    p.add_argument("--reference", type=Path, help="Metric Z-up PLY or XYZ NPZ room")
    p.add_argument("--landmarks", type=Path, help="Paired odom/map landmarks from this walk")
    p.add_argument("--max-check-error", type=float, default=.20)
    p.add_argument("--max-query-motion", type=float, default=.12,
                   help="Maximum antenna displacement between query endpoints, meters")
    a = p.parse_args()
    if bool(a.reference) != bool(a.landmarks):
        p.error("Supply --reference and --landmarks together")
    if not all(np.isfinite(v) and v > 0 for v in (a.max_check_error,a.max_query_motion,a.max_gap)):
        p.error("Thresholds must be finite and positive")
    if not np.isfinite(a.radius) or a.radius <= 0:
        p.error("Radius must be finite and positive")
    times, poses, room = load_bag(a.bag)
    rot, shift = np.eye(3), np.zeros(3)
    alignment = None
    if a.reference:
        rot, shift, errors = registration(a.landmarks)
        if errors.max() > a.max_check_error:
            p.error(f"Held-out landmark error {errors.max():.3f} m exceeds tolerance")
        room = points(a.reference)
        alignment = dict(reference=a.reference.name, rotation=rot.tolist(), translation=shift.tolist(),
                         check_errors_m=errors.tolist())
    samples, skipped = [], 0
    with a.csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len({(r["radio"],r["interface"],r["bssid"]) for r in rows}) != 1:
        p.error("Expected one receiver, interface and BSSID in a nonempty CSV")
    for row in rows:
        xyz = locate(times, poses, float(row["host_unix_s"]), a.antenna, a.max_gap)
        if xyz is None:
            skipped += 1
            continue
        if row["label"] == "walk":
            t, half = float(row["host_unix_s"]), float(row["query_s"])/2
            endpoints = [locate(times, poses, u, a.antenna, a.max_gap) for u in (t-half,t+half)]
            if any(v is None for v in endpoints) or np.linalg.norm(endpoints[1]-endpoints[0]) > a.max_query_motion:
                skipped += 1
                continue
        samples.append(dict(label=row["label"], odom_xyz_m=xyz.tolist(), xyz_m=(rot @ xyz+shift).tolist(), dbm=float(row["rssi_dbm"]),
                            unix_s=float(row["host_unix_s"]), query_s=float(row["query_s"])))
    if not samples:
        p.error("No matching observations. Check survey session, timestamps and odometry gaps.")
    a.out.mkdir(parents=True, exist_ok=False)
    payload = dict(frame="reference" if alignment else "odom", alignment=alignment, bag=a.bag.name, units="meters", bssid=rows[0]["bssid"],
                   receiver=rows[0]["radio"], interface=rows[0]["interface"],
                   antenna_in_base_m=a.antenna, skipped=skipped, samples=samples)
    (a.out/"wifi_points.json").write_text(json.dumps(payload, indent=2))
    floor = np.percentile(room[:,2], 5) if a.floor_z is None else a.floor_z
    fig = graph(room, samples, a.radius, floor)
    print(f"Floor elevation {floor:.2f} m; interpolation radius {a.radius:.2f} m")
    path = poses[:,:3] @ rot.T + shift
    fig.add_scatter3d(x=path[:,0], y=path[:,1], z=path[:,2], mode="lines",
                      name="Robot odometry", line=dict(color="#586379",width=3))
    np.savez_compressed(a.out/"room_geometry.npz", xyz=room)
    fig.write_html(a.out/"room_wifi.html", include_plotlyjs=True)
    print(f"{len(room)} geometry points, {len(samples)} RSSI samples, {skipped} unmatched")


if __name__ == "__main__":
    main()
