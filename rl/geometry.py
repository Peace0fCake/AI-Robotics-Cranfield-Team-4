"""2D geometry on the floor plane: footprints as convex polygons (N x 2 arrays, any winding),
overlap by the separating-axis test, and the gap between two polygons.

All obstacles are vertical (box walls, paper sheets), so collisions and clearances are
checked in the floor plane only.
"""

import math

import numpy as np


def rect(cx, cy, yaw, half_len, half_wid):
    """Corners of a rectangle centred at (cx, cy), long axis along `yaw`."""
    c, s = math.cos(yaw), math.sin(yaw)
    ax, ay = np.array([c, s]) * half_len, np.array([-s, c]) * half_wid
    ctr = np.array([cx, cy])
    return np.array([ctr + ax + ay, ctr - ax + ay, ctr - ax - ay, ctr + ax - ay])


def _axes(p):
    e = np.roll(p, -1, axis=0) - p
    n = np.stack([-e[:, 1], e[:, 0]], 1)
    ln = np.linalg.norm(n, axis=1)
    return n[ln > 1e-9] / ln[ln > 1e-9, None]


def overlap(a, b):
    """True if convex polygons a and b overlap (touching counts)."""
    for ax in np.vstack([_axes(a), _axes(b)]):
        pa, pb = a @ ax, b @ ax
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False
    return True


def _seg_point_dist(p, a, b):
    """Distance from points p (N x 2) to segment a-b."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def gap(a, b):
    """Shortest distance between convex polygons a and b; 0 if they overlap."""
    if overlap(a, b):
        return 0.0
    d = np.inf
    for p, q in ((a, b), (b, a)):
        for i in range(len(q)):
            d = min(d, _seg_point_dist(p, q[i], q[(i + 1) % len(q)]).min())
    return float(d)


def convex_hull(pts):
    """Convex hull of 2D points (monotone chain), counter-clockwise."""
    pts = sorted(map(tuple, np.asarray(pts, float)))
    if len(pts) <= 2:
        return np.array(pts)

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h

    lo, hi = half(pts), half(reversed(pts))
    return np.array(lo[:-1] + hi[:-1])


def radius(p):
    """Centre and bounding-circle radius, for a cheap distance pre-check."""
    c = p.mean(0)
    return c, float(np.linalg.norm(p - c, axis=1).max())
