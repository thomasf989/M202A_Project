"""Prepare a registered RGB PLY as small oriented surfaces for the iOS room renderer."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("ply", type=Path)
parser.add_argument("transform", type=Path, help="4x4 rigid transform from recorder odometry to PLY coordinates (.npy)")
parser.add_argument("output", type=Path, help="DetailedScan directory inside the selected room")
args = parser.parse_args()
T = np.load(args.transform)
assert T.shape == (4, 4) and np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3)) and np.linalg.det(T[:3,:3]) > 0
cloud = trimesh.load(args.ply)
points = (cloud.vertices - T[:3,3]) @ T[:3,:3]
points = points[:,[0,2,1]].copy()
points[:,2] *= -1
# Sort into spatial blocks for view culling and exact surface picking on the phone.
cells = np.floor(points / 1.0).astype(int)
order = np.lexsort(cells.T)
cells = cells[order]
points = points[order].astype('f')
rgb = np.asarray(cloud.colors)[order,:3]
bounds = np.r_[0,np.where(np.any(np.diff(cells,axis=0),axis=1))[0]+1,len(points)]
tree = cKDTree(points)
out = args.output
out.mkdir(parents=True, exist_ok=True)
width = 2048
rows = (len(points)+width-1)//width
atlas = np.zeros((rows,width,3),np.uint8)
atlas.reshape(-1,3)[:len(rgb)] = rgb
# Mirroring avoids dependence on the texture loader's image-origin convention.
Image.fromarray(np.concatenate([atlas,atlas[::-1]])).save(out/"colors.png")
blocks = []
with (out/"surfaces.bin").open("wb") as f:
    for start, end in zip(bounds[:-1],bounds[1:]):
        p = points[start:end]
        d, idx = tree.query(p,k=12)
        neighbors = points[idx]
        centered = neighbors-neighbors.mean(1,keepdims=True)
        _, axes = np.linalg.eigh(centered.transpose(0,2,1) @ centered)
        u,v = axes[:,:,1],axes[:,:,2]
        radius=np.clip(d[:,6]*.72,.012,.032)[:,None]
        vertices=np.empty((len(p),3,5),dtype='<f4')
        for i,(a,b) in enumerate([(1,0),(-.5,.8660254),(-.5,-.8660254)]):
            vertices[:,i,:3]=p+radius*(a*u+b*v)
        ids=np.arange(start,end)
        vertices[:,:,3]=((ids%width+.5)/width)[:,None]
        vertices[:,:,4]=((ids//width+.5)/(2*rows))[:,None]
        vertices.tofile(f)
        xyz=vertices[:,:,:3].reshape(-1,3)
        blocks.append(dict(first=int(start*3),count=int(len(p)*3),low=xyz.min(0).tolist(),high=xyz.max(0).tolist()))
(out/"blocks.json").write_text(json.dumps(blocks,separators=(',',':')))
print(len(points),"RGB scan points,",len(blocks),"spatial blocks")
