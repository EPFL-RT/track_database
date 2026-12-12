"""
Export of a track folder to the EPFL Racing Team lap time simulator (LTS).

The LTS drives along a reference line given by a MATLAB struct ``T`` saved in
``<name>_track.mat``: column vectors ``s`` (arc length from 0, [m]), ``x``, ``y`` [m], ``psi``
(heading, continuous, [rad]) and ``kappa`` (curvature, positive to the left, [1/m]), and the
scalar ``length_m``. A closed track does not repeat its first point: its last point is at
``s = length_m - ds``.

The reference line is the track's center line, as BRAINS uses it. The center line points are
joined by a centripetal Catmull-Rom spline (it goes through every point and does not overshoot
between sparse points), resampled at a constant spacing and smoothed with a Gaussian kernel so
that the curvature of a polyline of points a few meters apart is usable (Tukey's twicing of
a Gaussian: it does not shrink the corners as a plain Gaussian does).

A track is closed when its center line ends near its first point (within 1.5 times its longest
segment), unless ``<name>_meta.json`` contains ``"closed": true`` or ``false``. The s = 0 point
of a closed track is moved to its start line (the big orange cones). An open track keeps its
first center line point, e.g. the BRAINS spawn 6 m before the start line, as s = 0; its
start line is the first group of big orange cones along the line (an autocross also has
big orange cones at its finish line).
"""

import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .tracks import Track, load_track

__all__ = ["LtsParams", "LtsTrack", "is_closed", "to_lts", "save_lts", "read_meta"]

CLOSED_GAP_FACTOR = (
    1.5  # closed if last-to-first gap <= this * longest center line segment
)


@dataclass
class LtsParams:
    ds: float = 0.25  # [m] spacing of the exported reference line
    smooth_m: float = (
        1.0  # [m] standard deviation of the Gaussian smoothing along the line
    )
    closed: Optional[bool] = None  # None: from <name>_meta.json, else from the gap


@dataclass
class LtsTrack:
    """The exported reference line (column vectors) and what it was made from."""

    name: str
    closed: bool
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    kappa: np.ndarray
    w_left: np.ndarray  # [m] distance from the line to the left border
    w_right: np.ndarray  # [m] distance from the line to the right border
    length_m: float
    s_start_line: Optional[float]  # [m] station of the start line (big orange cones)
    provenance: str

    @property
    def min_radius_m(self) -> float:
        k = np.max(np.abs(self.kappa))
        return float(1 / k) if k > 0 else float("inf")

    def to_struct(self) -> dict:
        """The LTS struct T (fields as in the LTS Tracks/<NAME>/<name>_track.mat)."""
        left = np.column_stack((-np.sin(self.psi), np.cos(self.psi)))
        line = np.column_stack((self.x, self.y))
        return {
            "name": self.name,
            "provenance": self.provenance,
            "closed": bool(self.closed),
            "s": self.s,
            "x": self.x,
            "y": self.y,
            "psi": self.psi,
            "kappa": self.kappa,
            "length_m": float(self.length_m),
            "wL": self.w_left,
            "wR": self.w_right,
            "edgeL": line + self.w_left[:, None] * left,
            "edgeR": line - self.w_right[:, None] * left,
            "s_start_line": np.nan if self.s_start_line is None else self.s_start_line,
        }


def read_meta(folder: str) -> dict:
    """The optional ``<name>_meta.json`` of a track folder ({} without one)."""
    name = os.path.basename(os.path.normpath(folder))
    path = os.path.join(folder, f"{name}_meta.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _without_repeated_end(points: np.ndarray, widths: np.ndarray):
    if len(points) > 2 and np.hypot(*(points[-1] - points[0])) < 1e-6:
        return points[:-1], widths[:-1]
    return points, widths


def is_closed(center_line: np.ndarray) -> bool:
    """True when the center line ends near its first point (a repeated point counts)."""
    if len(center_line) < 3:
        return False
    if np.hypot(*(center_line[-1] - center_line[0])) < 1e-6:
        return True
    segments = np.hypot(*np.diff(center_line, axis=0).T)
    gap = np.hypot(*(center_line[-1] - center_line[0]))
    return bool(gap <= CLOSED_GAP_FACTOR * segments.max())


def _catmull_rom(points: np.ndarray, closed: bool, per_segment: int) -> np.ndarray:
    """Dense centripetal Catmull-Rom spline through ``points`` (closed: back to the first)."""
    if closed:
        p = np.vstack((points[-1:], points, points[:2]))
    else:  # mirrored end points: the spline leaves the ends straight
        p = np.vstack((2 * points[0] - points[1], points, 2 * points[-1] - points[-2]))
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** 0.5
        t = np.linspace(t1, t2, per_segment, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    if not closed:
        out.append(points[-1:])
    return np.vstack(out)


def _arc_length(points: np.ndarray, closed: bool) -> np.ndarray:
    """Station of each point, and the total length (closed: back to the first point)."""
    pts = np.vstack((points, points[:1])) if closed else points
    return np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))


def _resample(points: np.ndarray, closed: bool, ds: float):
    """Points at a constant spacing (closed: ``length / round(length / ds)``)."""
    s = _arc_length(points, closed)
    length = s[-1]
    if length <= 0:
        raise ValueError("center line has zero length")
    n = max(int(round(length / ds)), 2)
    pts = np.vstack((points, points[:1])) if closed else points
    s_new = np.linspace(0, length, n, endpoint=not closed)
    return np.column_stack([np.interp(s_new, s, pts[:, k]) for k in range(2)]), length


def _smooth(points: np.ndarray, closed: bool, sigma_samples: float) -> np.ndarray:
    """Smoothing along the line by Tukey's twicing of a Gaussian G: 2 G(p) - G(G(p)). A plain
    Gaussian shrinks a curve of radius R by about sigma^2 / (2 R) (2 % of a 5 m hairpin with
    sigma 1 m); twicing removes the same noise but leaves only an order sigma^4 shrink.
    """
    once = _gaussian(points, closed, sigma_samples)
    return 2 * once - _gaussian(once, closed, sigma_samples)


def _gaussian(points: np.ndarray, closed: bool, sigma_samples: float) -> np.ndarray:
    """Gaussian smoothing along the line. Open lines are padded with their point reflection
    about each end, which keeps straight ends straight and the end points in place."""
    if sigma_samples <= 0:
        return points
    half = int(np.ceil(4 * sigma_samples))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_samples) ** 2)
    kernel /= kernel.sum()
    n = len(points)
    if closed:
        idx = np.arange(-half, n + half) % n
        padded = points[idx]
    else:
        half = min(half, n - 1)
        kernel = kernel[len(kernel) // 2 - half : len(kernel) // 2 + half + 1]
        kernel /= kernel.sum()
        head = 2 * points[0] - points[half:0:-1]
        tail = 2 * points[-1] - points[-2 : -half - 2 : -1]
        padded = np.vstack((head, points, tail))
    return np.column_stack(
        [np.convolve(padded[:, k], kernel, mode="valid") for k in range(2)]
    )


def _derivative(values: np.ndarray, ds: float, closed: bool) -> np.ndarray:
    if closed:
        return (np.roll(values, -1) - np.roll(values, 1)) / (2 * ds)
    return np.gradient(values, ds)


def _start_station(
    line: np.ndarray, s: np.ndarray, track: Track, closed: bool, length: float
) -> Optional[float]:
    """Station of the start line. The big orange cones are grouped along the line (cones less
    than 4 m apart in station belong to the same line, e.g. 1 m before and after it; on a
    closed track also across the end of the loop); the start line is the first group (open
    track: the start before the finish) or, on a closed track, the group with the most cones.
    Its station is that of the line point nearest to the group's center."""
    orange = track.cones_of("big_orange")
    if len(orange) < 2:
        return None
    nearest = np.argmin(np.hypot(*(orange[:, None] - line[None]).transpose(2, 0, 1)), 1)
    order = np.argsort(s[nearest])
    stations = s[nearest][order]
    groups = np.split(order, np.flatnonzero(np.diff(stations) > 4.0) + 1)
    if closed and len(groups) > 1 and stations[0] + length - stations[-1] <= 4.0:
        groups = [np.concatenate((groups[-1], groups[0]))] + groups[1:-1]
    group = max(groups, key=len) if closed else groups[0]
    k = np.argmin(np.hypot(*(line - orange[group].mean(axis=0)).T))
    return float(s[k])


def to_lts(
    track: Track,
    params: Optional[LtsParams] = None,
    meta: Optional[dict] = None,
    provenance: str = "",
) -> LtsTrack:
    """The LTS reference line of ``track`` (see the module documentation)."""
    p = params or LtsParams()
    if p.ds <= 0:
        raise ValueError(f"ds must be positive, got {p.ds}")
    if p.smooth_m < 0:
        raise ValueError(f"smooth_m must be non-negative, got {p.smooth_m}")
    meta = meta or {}
    points, widths = np.asarray(track.center_line, float), np.asarray(
        track.widths, float
    )
    if len(points) < 2:
        raise ValueError(f"{track.name}: the center line needs at least 2 points")
    closed = p.closed if p.closed is not None else meta.get("closed")
    closed = is_closed(points) if closed is None else bool(closed)
    points, widths = _without_repeated_end(points, widths)
    if closed and len(points) < 3:
        raise ValueError(f"{track.name}: a closed center line needs at least 3 points")

    # spline -> constant spacing -> smoothing -> constant spacing again (smoothing changes
    # the spacing a little)
    seg_pts = np.vstack((points, points[:1])) if closed else points
    longest = float(np.max(np.hypot(*np.diff(seg_pts, axis=0).T)))
    if longest <= 0:
        raise ValueError(f"{track.name}: center line has zero length")
    per_segment = max(int(np.ceil(longest / (p.ds / 4))), 4)
    dense = _catmull_rom(points, closed, per_segment)
    fine, _ = _resample(dense, closed, p.ds / 4)
    fine = _smooth(fine, closed, p.smooth_m / (p.ds / 4))
    line, length = _resample(fine, closed, p.ds)
    ds = length / len(line) if closed else length / (len(line) - 1)
    s = np.arange(len(line)) * ds

    # widths: those of the nearest center line point, interpolated along the line
    s_points = s[
        np.argmin(np.hypot(*(line[None] - points[:, None]).transpose(2, 0, 1)), 1)
    ]
    order = np.argsort(s_points)
    if closed:
        w = np.column_stack(
            [
                np.interp(s, s_points[order], widths[order, k], period=length)
                for k in (0, 1)
            ]
        )
    else:
        w = np.column_stack(
            [np.interp(s, s_points[order], widths[order, k]) for k in (0, 1)]
        )

    s_start = _start_station(line, s, track, closed, length)
    if closed and s_start is not None:
        shift = int(round(s_start / ds)) % len(line)
        line, w = np.roll(line, -shift, axis=0), np.roll(w, -shift, axis=0)
        s_start = 0.0

    dx, dy = _derivative(line[:, 0], ds, closed), _derivative(line[:, 1], ds, closed)
    ddx, ddy = _derivative(dx, ds, closed), _derivative(dy, ds, closed)
    kappa = (dx * ddy - dy * ddx) / np.maximum(dx**2 + dy**2, 1e-12) ** 1.5
    psi = np.unwrap(np.arctan2(dy, dx))
    return LtsTrack(
        name=track.name,
        closed=closed,
        s=s,
        x=line[:, 0],
        y=line[:, 1],
        psi=psi,
        kappa=kappa,
        w_left=w[:, 1],
        w_right=w[:, 0],
        length_m=float(length),
        s_start_line=s_start,
        provenance=provenance or str(meta.get("provenance", "")),
    )


def save_lts(lts: LtsTrack, folder: str, force: bool = False) -> str:
    """
    Writes ``folder/<name>/<name>_track.mat`` (struct ``T``, needs scipy) and
    ``<name>_track.csv`` (s, x, y, psi, kappa, wL, wR), and returns the .mat path. Existing
    files are only replaced with ``force``.
    """
    try:
        from scipy.io import savemat
    except ImportError as e:
        raise RuntimeError(
            "writing .mat files needs scipy: pip install 'track_database[lts]'"
        ) from e
    out = os.path.join(os.path.expanduser(folder), lts.name)
    base = os.path.join(out, f"{lts.name}_track")
    existing = [f for f in (base + ".mat", base + ".csv") if os.path.exists(f)]
    if existing and not force:
        raise FileExistsError(f"{existing[0]} exists, use --force to replace it")
    os.makedirs(out, exist_ok=True)
    savemat(base + ".mat", {"T": lts.to_struct()}, oned_as="column")
    table = np.column_stack(
        (lts.s, lts.x, lts.y, lts.psi, lts.kappa, lts.w_left, lts.w_right)
    )
    np.savetxt(
        base + ".csv",
        table,
        delimiter=",",
        header="s,x,y,psi,kappa,wL,wR",
        comments="",
        fmt="%.6f",
    )
    return base + ".mat"


class OpenCourseError(ValueError):
    pass


def export_folder(
    folder: str,
    out: str,
    params: Optional[LtsParams] = None,
    force: bool = False,
    allow_open: bool = False,
) -> LtsTrack:
    """
    Loads the track folder ``folder``, exports it to ``out`` and returns the line. An open
    course is refused unless ``allow_open``: the LTS ``make_trajectory`` closes every track
    (it joins the last point to the first and makes the speed profile periodic), so an open
    course needs an open-course trajectory, not ``make_trajectory``.
    """
    track = load_track(folder)
    meta = read_meta(folder)
    provenance = meta.get("provenance") or f"track_database export of {track.name}"
    lts = to_lts(track, params, meta, provenance)
    if not lts.closed and not allow_open:
        raise OpenCourseError(
            f"{track.name} is an open course: the LTS make_trajectory closes every track "
            "(finish joined to start, periodic speed profile). Use --allow-open only with "
            "an open-course trajectory"
        )
    save_lts(lts, out, force)
    return lts
