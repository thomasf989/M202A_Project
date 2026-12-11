"""Export a RoomLocate Go2 multiview database, recording-frame lidar and measured survey."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("work", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--name", required=True)
args = parser.parse_args()
data, db = args.work / "data", args.work / "database"
meta = json.loads((db / "database.json").read_text())
assert meta["descriptor"] == "aliked"
out = args.output
out.mkdir(parents=True, exist_ok=True)
cloud = trimesh.load_scene(data / "room.glb").dump()[0].vertices
map_id = sha256((meta["capture_fingerprint"] + meta["pipeline_id"]).encode()).hexdigest()
def save(name, value):
    (out/name).write_text(json.dumps(value, separators=(",", ":"), allow_nan=False))
save("summary.json", dict(mapID=map_id, name=args.name))
save("room.json", dict(mapID=map_id, name=args.name, vertices=cloud.round(4).tolist(), triangles=[]))
survey = json.loads((data/"go2_room.json").read_text())["samples"]
network = {(s["ssid"],s["bssid"]) for s in survey}
if len(network) != 1:
    raise ValueError("Select a single access point before packaging.")
save("survey.json", dict(mapID=map_id, network=" / ".join(next(iter(network))), radius=1.5,
    samples=[dict(position=s["position_m"],dbm=s["rssi_dbm"],
        measuredAt=datetime.fromtimestamp(s["time"],timezone.utc).isoformat()) for s in survey]))
fs=cv2.FileStorage(str(out/"features.json"), cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_FORMAT_JSON | cv2.FILE_STORAGE_BASE64)
fs.write("version",2)
fs.write("nfeatures",256)
refs=[]
vectors=[]
for rid in meta["reference_ids"]:
    d=np.load(db/"features"/(rid+".npz"))
    good=np.flatnonzero(d["valid"])
    if len(good)<8 or len(d["desc"])<256:
        continue
    def subset(indices,count):
        return indices[np.linspace(0,len(indices)-1,count,dtype=int)]
    chosen=subset(good,min(256,len(good)))
    chosen=np.concatenate([chosen,subset(np.flatnonzero(~d["valid"]),256-len(chosen))])
    v=d["desc"].mean(axis=0)
    vectors.append(v/max(np.linalg.norm(v),1e-8))
    i=len(refs)
    refs.append(rid)
    fs.write(f"desc_{i}", d["desc"][chosen].astype("f"))
    fs.write(f"xy_{i}", ((d["detector_xy"][chosen]-d["size"]/2)/(d["size"].max()/2)).astype("f"))
    fs.write(f"xyz_{i}", np.nan_to_num(d["xyz"][chosen]).astype("f"))
    fs.write(f"valid_{i}", d["valid"][chosen].astype("uint8").reshape(-1,1))
fs.write("count",len(refs))
fs.write("vectors",np.array(vectors,dtype="f"))
fs.release()
if len(refs)<4:raise ValueError("Insufficient mapped references")
print(len(refs), "usable references", len(cloud), "lidar points", len(survey), "measurements")
