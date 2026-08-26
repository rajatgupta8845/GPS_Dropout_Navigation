"""
Very lightweight map-matching for the ground-navigation demo.

We do not have a real road-network graph in this simulation-only project,
so "the map" here is simply the polyline of the vehicle's own true route
(as a stand-in for a known road centerline). This module snaps an estimated
position onto the nearest point of that polyline, which is a common final
step in real map-matching pipelines (project the noisy fix onto the known
road geometry) even though a real system would use OpenStreetMap-style road
graphs instead of the ground-truth route.

LIMITATION (documented, not hidden): this only makes sense in the demo
because we happen to know the "true" path. A production system would need
an actual road network and a proper Hidden-Markov-Model map matcher (e.g.
the approach used by OSRM). See README.md for this caveat.
"""

import numpy as np


def snap_to_polyline(est_x: float, est_y: float, polyline_x: np.ndarray, polyline_y: np.ndarray,
                      max_snap_distance: float = 15.0):
    """
    Project (est_x, est_y) onto the closest segment of the polyline.
    Returns (snapped_x, snapped_y) unchanged if the nearest segment is
    farther than max_snap_distance (assume off-road / not worth snapping).
    """
    if len(polyline_x) < 2:
        return est_x, est_y

    px, py = np.asarray(polyline_x), np.asarray(polyline_y)
    best_dist = np.inf
    best_point = (est_x, est_y)

    for i in range(len(px) - 1):
        ax, ay = px[i], py[i]
        bx, by = px[i + 1], py[i + 1]
        seg_vec = np.array([bx - ax, by - ay])
        seg_len_sq = seg_vec @ seg_vec
        if seg_len_sq < 1e-9:
            continue
        t = np.clip(((est_x - ax) * seg_vec[0] + (est_y - ay) * seg_vec[1]) / seg_len_sq, 0.0, 1.0)
        proj_x, proj_y = ax + t * seg_vec[0], ay + t * seg_vec[1]
        dist = np.hypot(est_x - proj_x, est_y - proj_y)
        if dist < best_dist:
            best_dist = dist
            best_point = (proj_x, proj_y)

    if best_dist <= max_snap_distance:
        return best_point
    return est_x, est_y
