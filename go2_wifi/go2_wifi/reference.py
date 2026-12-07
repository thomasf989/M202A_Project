"""Rigidly register odom to a metric Z-up reference using surveyed landmark pairs."""
import csv
import numpy as np


def registration(path):
    with open(path, newline='') as file:
        rows = list(csv.DictReader(file))
    def fit_points(role):
        chosen = [r for r in rows if r['role'] == role]
        return [np.array([[float(r[f'{frame}_{axis}']) for axis in 'xyz'] for r in chosen])
                for frame in ('odom', 'map')]
    src, dst = fit_points('fit')
    check_src, check_dst = fit_points('check')
    if len(check_src) == 0 or len(src) < 3:
        raise ValueError("Provide at least three fit landmarks and an independent check landmark")
    a, b = src-src.mean(axis=0), dst-dst.mean(axis=0)
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < 2:
        raise ValueError("Use noncollinear landmarks in both frames")
    u, _, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1,1,sign]) @ u.T
    shift = dst.mean(axis=0) - rot @ src.mean(axis=0)
    errors = np.linalg.norm(check_src @ rot.T + shift - check_dst, axis=1)
    return rot, shift, errors


def points(path):
    if path.suffix.lower() == '.ply':
        from plyfile import PlyData
        vertices = PlyData.read(str(path))['vertex']
        xyz = np.column_stack([vertices[k] for k in 'xyz'])
    else:
        with np.load(path, allow_pickle=False) as f:
            xyz = f['xyz']
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Expected finite XYZ reference geometry in meters")
    return xyz
