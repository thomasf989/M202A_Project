"""Survey-height RSSI projected onto the scanned floor of a single-level room."""
from collections import defaultdict

import numpy as np
import plotly.graph_objects as go
from scipy.spatial import cKDTree

SCALE = [[0, "#d82a20"], [.25, "#ff9226"], [.5, "#ffec36"],
         [.72, "#78ea27"], [.84, "#18d99b"], [1, "#13bffe"]]


def floor_values(room, samples, radius, floor):
    groups = defaultdict(list)
    for s in samples:
        key = tuple(np.floor(np.asarray(s["xyz_m"][:2]) / .25).astype(int)) if s["label"] == "walk" else s["label"]
        groups[key].append([*s["xyz_m"][:2], s["dbm"]])
    stations = np.array([np.median(v, axis=0) for v in groups.values()])
    idx = np.flatnonzero(np.abs(room[:, 2] - floor) <= .15)
    dist, ids = cKDTree(stations[:, :2]).query(room[idx, :2], k=list(range(1, min(6,len(stations))+1)))
    weights = np.where(dist <= radius, 1 / np.maximum(dist, .03)**2, 0)
    keep = weights.sum(axis=1) > 0
    values = (weights[keep] * stations[ids[keep], 2]).sum(axis=1) / weights[keep].sum(axis=1)
    return idx[keep], values


def graph(room, samples, radius, floor, title="Go2 Wi-Fi survey"):
    idx, values = floor_values(room, samples, radius, floor)
    gray = np.ones(len(room), dtype=bool)
    gray[idx] = False
    fig = go.Figure()
    def dots(points, **opts):
        fig.add_scatter3d(x=points[:,0], y=points[:,1], z=points[:,2], mode="markers", **opts)
    dots(room[gray], name="Room geometry", marker=dict(color="#a4abb2", size=1.6, opacity=.48),
         hoverinfo="skip")
    colors = dict(colorscale=SCALE, cmin=-90, cmax=-35)
    dots(room[idx], name="Estimated Wi-Fi on floor", marker=dict(size=3, color=values, **colors),
         customdata=values, hovertemplate="Estimated %{customdata:.1f} dBm<extra></extra>")
    dots(np.array([s["xyz_m"] for s in samples]), name="Measured at antenna",
         text=[s["label"] for s in samples], customdata=[s["dbm"] for s in samples],
         marker=dict(size=7, symbol="diamond", color=[s["dbm"] for s in samples],
                     showscale=True, colorbar=dict(title="RSSI (dBm)"), **colors),
         hovertemplate="%{text} · measured %{customdata} dBm<br>XYZ %{x:.2f}, %{y:.2f}, %{z:.2f} m<extra></extra>")
    top = dict(eye=dict(x=0,y=0,z=2.3),up=dict(x=0,y=1,z=0),projection=dict(type="orthographic"))
    orbit = dict(eye=dict(x=1.4,y=-1.6,z=1.2),up=dict(x=0,y=0,z=1),projection=dict(type="perspective"))
    fig.update_layout(title=title, scene=dict(aspectmode="data", camera=top, xaxis_title="X (m)",
                      yaxis_title="Y (m)", zaxis_title="Z (m)"), legend=dict(orientation="h",y=-.06),
                      updatemenus=[dict(type="buttons", x=1,xanchor="right",y=1.13, buttons=[
                      dict(label=name, method="relayout", args=[{"scene.camera": cam}])
                      for name,cam in [("Top view",top),("3D view",orbit)]])])
    return fig
