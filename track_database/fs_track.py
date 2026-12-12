"""
Procedural Formula Student tracks: an endurance lap (closed, about 1 km, FS Rules 2026 D 7.1) or
an autocross course (open, D 6.1), built from FS elements.

1. Skeleton: a random star-shaped polygon (simple by construction). Each vertex is a corner
   turning by the polygon's exterior angle; a vertex pushed out between two pulled-in
   neighbours becomes a hairpin.
2. Corners are clothoid - arc - clothoid: the curvature changes by at most ``CMAX`` per meter,
   so a driver model never meets a curvature step. Straights longer than 80 m get a slalom
   (cones in a line at the D 6.1.1 / D 7.1.1 spacing) or a chicane in their middle.
3. The straights are scaled to the target length and the loop is closed exactly by changing the
   lengths of two straights (2 x 2 linear solve).
4. Candidates breaking the rules (straights <= 80 m, center line radius >= 4.5 m, i.e. the 9 m
   turning diameter of D 1.1.10, 1.5 m between non-adjacent parts) are rejected; the next one
   is drawn from the same seeded stream, so a seed always gives the same track.
5. Cones (DS 1.3): blue left, yellow right, at most 5 m apart and closer in corners, big orange
   1 m before and after the start (and finish) line; slalom cones colored by the side the car
   leaves them on.

As on the BRAINS tracks, the car spawns at (0, 0) facing +y, 6 m before the start line, and the
center line starts at the spawn. An autocross ends at its finish line, on the start straight
before the start line. The width is constant per track (3.5 to 4.5 m).
"""

import math
from dataclasses import asdict, dataclass, replace
from typing import Optional

import numpy as np
from numpy.polynomial import Polynomial

from .tracks import Track

__all__ = ["FsTrackParams", "generate_fs_track", "EVENTS"]

EVENTS = ("endurance", "autocross")
STRAIGHT_MAX = 80.0  # [m] D 6.1.1 / D 7.1.1
SLALOM_SPACING = {"endurance": (9.0, 15.0), "autocross": (7.5, 12.0)}  # [m] idem
CONE_SPACING_MAX = 5.0  # [m] DS 1.3
CMAX = 0.05  # [1/m^2] max curvature change per meter in corner entries
SPAWN = 6.0  # [m] spawn before the start line (BRAINS)


@dataclass
class FsTrackParams:
    event: str = "endurance"  # endurance (closed lap) or autocross (open course)
    target_length: float = 1000.0  # [m] +-100 m (endurance), +-200 m (autocross)
    direction: str = "random"  # ccw, cw or random
    min_radius: float = 4.5  # [m] center line
    spacing: float = 0.5  # [m] center line points
    max_tries: int = 400


@dataclass
class _Element:
    length: float
    k0: float = 0.0  # curvature, linear from k0 to k1
    k1: float = 0.0
    tag: str = "straight"
    feature: Optional[int] = None  # index in the feature list
    tab: Optional[tuple] = None  # slalom: s, psi, kappa tabulated, cones, cone sides

    def turn(self) -> float:
        return self.tab[1][-1] if self.tab else 0.5 * (self.k0 + self.k1) * self.length


class _Reject(Exception):
    pass


def _corner(theta, radius, feature=None, tag="corner"):
    """Clothoid - arc - clothoid turning by theta (ramps >= 2 m). A turn too small for full
    ramps at this radius becomes a clothoid pair with a lower peak curvature."""
    a, lt = abs(theta), max(2.0, 1 / (radius * CMAX))
    k, la = 1 / radius, a * radius - lt
    if la < 0:
        lt = max(2.0, math.sqrt(a / CMAX))
        k, la = a / lt, 0.0
    k = math.copysign(k, theta)
    parts = [(lt, 0, k), (la, k, k), (lt, k, 0)]
    return [_Element(n, k0, k1, tag, feature) for n, k0, k1 in parts if n > 1e-9]


def _tangent(theta, radius):
    """Distance from the polygon vertex to the corner start (approximate, for planning)."""
    ramp = _corner(theta, radius)[0]
    r = 1 / abs(ramp.k1)
    return (r + ramp.length**2 / (24 * r)) * math.tan(abs(theta) / 2) + ramp.length / 2


def _slalom(n_cones, d, offset, sign, feature=None):
    """Cones in a line every d; the path passes each at ``offset``, alternately on each side:
    a cosine between the first and last cones, quintic entry and exit with zero slope and
    curvature at the ends. Returns (element, x, y) in the element frame."""
    x = np.linspace(0, (n_cones + 1) * d, 4000)
    kpp = offset * (math.pi / d) ** 2  # |y''| at the cones
    # quintic on u = x / d: p(0) = A, p'(0) = p''(0) = 0, p(1) = -A, p'(1) = 0, p''(1) = kpp d^2
    m = [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 2, 0, 0, 0]]
    m += [[1, 1, 1, 1, 1, 1], [0, 1, 2, 3, 4, 5], [0, 0, 2, 6, 12, 20]]
    q = Polynomial(np.linalg.solve(m, [offset, 0, 0, -offset, 0, kpp * d**2]))
    p = offset * np.cos(math.pi * x / d)
    dp = -offset * math.pi / d * np.sin(math.pi * x / d)
    ddp = -kpp * np.cos(math.pi * x / d)
    for ends, u, sgn in ((x <= d, x / d, 1), (x >= n_cones * d, (x[-1] - x) / d, -1)):
        u = u[ends]
        p[ends], dp[ends], ddp[ends] = (
            q(u),
            sgn * q.deriv()(u) / d,
            q.deriv(2)(u) / d**2,
        )
    y, dy, ddy = (
        sign * (p - offset),
        sign * dp,
        sign * ddp,
    )  # cone line at y = -sign offset
    dsx = np.sqrt(1 + dy**2)
    s = np.concatenate(([0.0], np.cumsum(0.5 * (dsx[1:] + dsx[:-1]) * np.diff(x))))
    k = np.arange(1, n_cones + 1)
    cones = np.column_stack((k * d, np.full(n_cones, -sign * offset)))
    tab = (s, np.arctan(dy), ddy / dsx**3, cones, -sign * (-1.0) ** k)  # side > 0: left
    return _Element(float(s[-1]), tag="slalom", feature=feature, tab=tab), x, y


def _integrate(elements, h=0.05):
    """Center line of the elements on a fine grid: s, x, y, psi, kappa, element starts and
    start poses."""
    starts = np.concatenate(([0.0], np.cumsum([e.length for e in elements])))
    s = np.append(np.arange(0, starts[-1], h), starts[-1])
    psi0 = np.concatenate(([0.0], np.cumsum([e.turn() for e in elements])))
    idx = np.clip(np.searchsorted(starts, s, side="right") - 1, 0, len(elements) - 1)
    psi, kappa = np.zeros_like(s), np.zeros_like(s)
    for i, e in enumerate(elements):
        q = idx == i
        u = s[q] - starts[i]
        if e.tab:
            psi[q] = psi0[i] + np.interp(u, e.tab[0], e.tab[1])
            kappa[q] = np.interp(u, e.tab[0], e.tab[2])
        else:
            a = (e.k1 - e.k0) / max(e.length, 1e-12)
            psi[q], kappa[q] = psi0[i] + e.k0 * u + 0.5 * a * u**2, e.k0 + a * u
    ds = np.diff(s)
    x = np.concatenate(
        ([0.0], np.cumsum(0.5 * (np.cos(psi[1:]) + np.cos(psi[:-1])) * ds))
    )
    y = np.concatenate(
        ([0.0], np.cumsum(0.5 * (np.sin(psi[1:]) + np.sin(psi[:-1])) * ds))
    )
    pose0 = np.column_stack(
        (np.interp(starts[:-1], s, x), np.interp(starts[:-1], s, y))
    )
    return dict(s=s, x=x, y=y, psi=psi, kappa=kappa, starts=starts[:-1], pose0=pose0)


def _close(elements):
    """Removes the position gap of the loop by changing the lengths of two straights."""
    for _ in range(6):
        g = _integrate(elements)
        gap = np.array([g["x"][-1], g["y"][-1]])
        if np.hypot(*gap) < 1e-6:
            return elements
        psi = np.interp(g["starts"], g["s"], g["psi"])
        lines = [
            i for i, e in enumerate(elements) if e.tag == "straight" and e.length > 6
        ]
        best, best_sin = None, 0.3
        for a in lines:
            for b in lines:
                sin = abs(math.sin(psi[b] - psi[a]))
                if sin <= best_sin:
                    continue
                m = [
                    [math.cos(psi[a]), math.cos(psi[b])],
                    [math.sin(psi[a]), math.sin(psi[b])],
                ]
                la, lb = [elements[a].length, elements[b].length] - np.linalg.solve(
                    m, gap
                )
                if 2 <= la <= STRAIGHT_MAX and 2 <= lb <= STRAIGHT_MAX:
                    best, best_sin = (a, b, la, lb), sin
        if best is None:
            raise _Reject("no pair of straights closes the loop")
        a, b, la, lb = best
        elements[a] = replace(elements[a], length=la)
        elements[b] = replace(elements[b], length=lb)
    raise _Reject("closure did not converge")


def _features(theta, R, S, hairpin, slalom, chicanes, rng):
    """Elements of one loop (corner i, then straight i with its slalom or chicane), started in
    the middle of the longest plain straight, and the feature list."""
    n = len(S)
    long = [i for i in range(n) if S[i] > STRAIGHT_MAX]
    room = (slalom[0] + 1) * slalom[1] + 16 if slalom else math.inf
    sl_edge = int(np.argmax(S)) if S.max() > room else None
    if slalom and sl_edge is None and slalom[4]:
        raise _Reject("no straight long enough for the slalom")
    if len([i for i in long if i != sl_edge]) > 3:
        raise _Reject("too many straights longer than 80 m")
    optional = [i for i in range(n) if i not in long and S[i] >= 60 and i != sl_edge]
    split = [i for i in long if i != sl_edge] + optional[:chicanes]
    elements, features = [], []
    for i in range(n):
        if hairpin[i]:
            features.append(dict(type="hairpin", radius_m=round(float(R[i]), 2)))
        elements += _corner(theta[i], R[i], len(features) - 1 if hairpin[i] else None)
        middle = []
        if i == sl_edge:
            features.append(dict(type="slalom", cones=slalom[0], spacing_m=slalom[1]))
            middle = [_slalom(*slalom[:4], len(features) - 1)[0]]
        elif i in split:
            th = math.radians(20 + 20 * rng.random()) * (-1) ** i
            rc, f = 10 + 8 * rng.random(), len(features)
            features.append(
                dict(type="chicane", turn_deg=round(math.degrees(abs(th)), 1))
            )
            for t in (th, -2 * th, th):
                middle += _corner(t, rc, f, "chicane")
        rest = (S[i] - (_integrate(middle)["x"][-1] if middle else 0.0)) / 2
        if rest > STRAIGHT_MAX or (middle and rest < 2):
            raise _Reject("the feature does not fit its straight")
        elements += (
            [_Element(rest), *middle, _Element(rest)] if middle else [_Element(S[i])]
        )
    straights = [e.length if e.tag == "straight" else 0 for e in elements]
    js = int(np.argmax(straights))
    half = replace(elements[js], length=straights[js] / 2)
    return [half] + elements[js + 1 :] + elements[:js] + [replace(half)], features


def _candidate(rng, p):
    """One closed loop of elements: (elements, features, autocross gap before the start)."""
    endurance = p.event == "endurance"
    n = int(rng.integers(11, 16) if endurance else rng.integers(10, 15))
    angles = (np.arange(n) + (rng.random(n) - 0.5) * 0.7) * 2 * np.pi / n
    radii, hairpins, n_hairpins = 1 - 0.45 * rng.random(n), [], rng.integers(2, 4)
    for c in rng.permutation(n):  # hairpins: at least 3 vertices apart
        if len(hairpins) < n_hairpins and all(
            abs((c - h + n / 2) % n - n / 2) >= 3 for h in hairpins
        ):
            hairpins.append(c)
            radii[c] = 1.05 + 0.15 * rng.random()
            radii[[(c - 1) % n, (c + 1) % n]] *= 0.45 + 0.15 * rng.random(2)
    poly = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    if p.direction == "cw" or (p.direction == "random" and rng.random() < 0.5):
        poly[:, 1] *= -1
    edges = np.hypot(*(np.roll(poly, -1, axis=0) - poly).T)
    heading = np.arctan2(*(np.roll(poly, -1, axis=0) - poly).T[::-1])
    theta = (heading - np.roll(heading, 1) + np.pi) % (
        2 * np.pi
    ) - np.pi  # turn at vertex i
    if np.any(np.abs(theta) > math.radians(170)):
        raise _Reject("skeleton turn > 170 deg")
    hairpin = np.abs(theta) >= math.radians(135)
    corners = np.exp(np.log(7) + rng.random(n) * np.log(22 / 7))  # 7 to 22 m
    R = np.where(
        hairpin, 5 + 2 * rng.random(n), np.maximum(corners, 12 / np.abs(theta))
    )
    lo, hi = SLALOM_SPACING[p.event]
    slalom = (int(rng.choice([5, 7])), round(lo + (hi - lo) * rng.random(), 2))
    slalom += (1.0 + 0.3 * rng.random(), int(rng.choice([-1, 1])), not endurance)
    slalom = slalom if rng.random() < (0.5 if endurance else 1.0) else None
    chicanes = int(rng.integers(0, 3 if endurance else 2))
    gap = 0.0 if endurance else 15 + 15 * rng.random()
    scale = p.target_length / edges.sum()
    for _ in range(4):
        t = np.array([_tangent(theta[i], R[i]) for i in range(n)])
        S = edges * scale - t - np.roll(t, -1)  # straight after corner i
        if np.any(S < 2):
            raise _Reject("straight shorter than 2 m")
        elements, features = _features(theta, R, S, hairpin, slalom, chicanes, rng)
        if elements[0].length < max(15.0, gap + 8):
            raise _Reject("no start straight")
        elements = _close(elements)
        run = sum(e.length for e in elements) - gap
        if abs(run - p.target_length) <= (25 if endurance else 50):
            return elements, features, gap
        scale *= 1 + (p.target_length - run) / S.sum()  # only the straights scale
    raise _Reject("length off the target")


def _cones(edge, closed, lines):
    """Border cones at most 5 m apart, 0.35 rad x the border radius in corners (>= 1.5 m).
    ``lines``: arc lengths of the big orange cones on this border; no regular cone within
    1.2 m of them."""
    pts = np.vstack((edge, edge[:1])) if closed else edge
    seg = np.hypot(*np.diff(pts, axis=0).T)
    u = np.concatenate(([0.0], np.cumsum(seg)))
    turn = np.abs(np.gradient(np.unwrap(np.arctan2(*np.diff(pts, axis=0).T[::-1]))))
    k = np.convolve(turn / np.maximum(seg, 1e-6), np.ones(9) / 9, "same")
    k = np.append(k, k[-1])
    out, pos = [], 0.0
    while pos <= u[-1] - 1.2:
        out.append(pos)
        step = min(CONE_SPACING_MAX, max(1.5, 0.35 / max(np.interp(pos, u, k), 1e-6)))
        near = [o for o in lines if pos < o < pos + step + 1.2]
        if near:  # skip over the big orange cones of this line
            if near[0] - pos > CONE_SPACING_MAX:
                out.append((pos + near[0]) / 2)
            step = max(o for o in lines if o < near[0] + 3) + 1.5 - pos
        pos += step
    if closed and u[-1] - out[-1] > CONE_SPACING_MAX:
        out.append((u[-1] + out[-1]) / 2)
    if not closed and not any(abs(u[-1] - o) < 1.2 for o in lines):
        out.append(u[-1])
    return np.column_stack([np.interp(out, u, pts[:, i]) for i in (0, 1)])


def _checks(x, y, kappa, width, closed, spacing):
    """Longest straight (|kappa| < 0.005 over 5 m), clearance between parts more than 30 m
    apart, minimum radius."""
    w = max(1, int(round(5 / spacing)))
    straight = np.convolve(np.abs(kappa), np.ones(w) / w, "same") < 0.005
    if closed and not straight.all():  # a straight across the spawn counts once
        straight = np.roll(straight, -int(np.argmin(straight)))
    edges = np.flatnonzero(np.diff(np.concatenate(([0], straight.astype(int), [0]))))
    c = np.column_stack((x, y))[:: max(1, int(round(1 / spacing)))]  # every 1 m
    sep = np.abs(np.subtract.outer(np.arange(len(c)), np.arange(len(c))))
    sep = np.minimum(sep, len(c) - sep) if closed else sep
    gap = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1)) - width
    max_k = float(np.abs(kappa).max())
    return dict(
        straight_max_m=float(np.diff(edges)[::2].max(initial=0) * spacing),
        clearance_m=float(gap[sep >= 30].min(initial=math.inf)),
        min_radius_m=1.0 / max_k if max_k > 0 else math.inf,
        width_m=float(width),
    )


def generate_fs_track(seed: int, name: str, params: Optional[FsTrackParams] = None):
    """One procedural FS track. Returns (Track, info): seed, event, length, features with their
    center line stations, checks, number of candidates and parameters."""
    p = params or FsTrackParams()
    if p.event not in EVENTS:
        raise ValueError(f"event must be one of {EVENTS}")
    if p.direction not in ("ccw", "cw", "random"):
        raise ValueError(f"direction must be ccw, cw or random, got {p.direction!r}")
    if p.target_length <= 0:
        raise ValueError(f"target_length must be positive, got {p.target_length}")
    if p.min_radius <= 0:
        raise ValueError(f"min_radius must be positive, got {p.min_radius}")
    if p.spacing <= 0:
        raise ValueError(f"spacing must be positive, got {p.spacing}")
    if p.max_tries < 1:
        raise ValueError(f"max_tries must be >= 1, got {p.max_tries}")
    rng, closed, why = np.random.default_rng(seed), p.event == "endurance", ""
    for attempt in range(1, p.max_tries + 1):
        try:
            elements, features, gap = _candidate(rng, p)
        except _Reject as e:
            why = str(e)
            continue
        g = _integrate(elements)
        L, run = g["s"][-1], g["s"][-1] - gap
        n = int(
            round((L if closed else run + SPAWN) / p.spacing)
        )  # center line from the spawn
        s = -SPAWN + (
            np.arange(n) * L / n if closed else np.linspace(0, run + SPAWN, n + 1)
        )
        x, y, psi, kappa = (
            np.interp(np.mod(s, L), g["s"], g[k]) for k in ("x", "y", "psi", "kappa")
        )
        width = 3.5 + rng.random()
        checks = _checks(x, y, kappa, width, closed, p.spacing)
        why = (
            "straight > 80 m"
            if checks["straight_max_m"] > STRAIGHT_MAX
            else (
                "clearance < 1.5 m"
                if checks["clearance_m"] < 1.5
                else "radius" if checks["min_radius_m"] < p.min_radius - 0.05 else ""
            )
        )
        if not why:
            break
    else:
        raise RuntimeError(
            f"seed {seed}: no valid {p.event} track in {p.max_tries} tries ({why})"
        )

    line, s_line = np.column_stack((x, y)), s - s[0]
    left = np.column_stack((-np.sin(psi), np.cos(psi))) * width / 2
    stations = [
        min(SPAWN + l + d, s_line[-1])
        for l in ([0] if closed else [0, run])
        for d in (-1, 1)
    ]
    cones, colors, sides = [], [], []

    def add(points, color, side):
        cones.extend(points)
        colors.extend([color] * len(points))
        sides.extend([side] * len(points))

    for side, color, edge in (
        ("left", "blue", line + left),
        ("right", "yellow", line - left),
    ):
        u = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(edge, axis=0).T))))
        add(
            _cones(edge, closed, [np.interp(t, s_line, u) for t in stations]),
            color,
            side,
        )
        add(
            [[np.interp(t, s_line, edge[:, i]) for i in (0, 1)] for t in stations],
            "big_orange",
            side,
        )
    for i, e in enumerate(elements):  # feature stations and slalom cones
        a = round(float(np.mod(g["starts"][i] - s[0], L)), 2)
        if e.feature is not None:
            f = features[e.feature]
            f["s_start_m"] = min(f.get("s_start_m", a), a)
            f["s_end_m"] = max(f.get("s_end_m", a), round(a + e.length, 2))
        if e.tab:
            p0 = np.interp(g["starts"][i], g["s"], g["psi"])
            rot = np.array(
                [[math.cos(p0), -math.sin(p0)], [math.sin(p0), math.cos(p0)]]
            )
            for pt, on_left in zip(e.tab[3] @ rot.T + g["pose0"][i], e.tab[4] > 0):
                add(
                    [pt],
                    "blue" if on_left else "yellow",
                    "left" if on_left else "right",
                )

    r = math.pi / 2 - psi[0]  # BRAINS frame: spawn at (0, 0) facing +y
    m = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])

    def frame(pts):
        return (np.asarray(pts) - line[0]) @ m.T

    widths = np.full((len(line), 2), width / 2)
    track = Track(name, frame(cones), colors, sides, frame(line), widths)
    info = dict(
        seed=seed,
        event=p.event,
        closed=closed,
        length_m=round(float(run), 2),
        start_line_s_m=SPAWN,
        finish_line_s_m=None if closed else round(float(SPAWN + run), 2),
        features=features,
        checks={k: round(v, 3) for k, v in checks.items()},
        candidates=attempt,
        params=asdict(p),
        generator="track_database.fs_track; SYNTHETIC layout, not a real event",
        rules="FS Rules 2026 v1.0 D 6.1 / D 7.1; FS Driverless Specification 2026 v1.1 DS 1.3",
    )
    return track, info
