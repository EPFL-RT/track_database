"""
Procedural Formula Student tracks built from FS elements: an endurance lap (closed, about 1 km,
FS Rules 2026 D 7.1) or an autocross course (open, D 6.1). Ported from the EPFL RT lap time
simulator track generator (track-gen ``tg_procedural``, MATLAB); the same seed does not give
the same track as the MATLAB version (different random generator).

Method:

1. Skeleton: a star-shaped random polygon (sorted angles with jitter, random radii), simple by
   construction. Every vertex becomes a corner turning by the polygon's exterior angle; a
   vertex pushed out between two pulled-in neighbours becomes a hairpin.
2. Corners are clothoid - arc - clothoid (curvature changes at most ``cmax`` per meter, no
   curvature jumps); straights fill the rest of each edge. Straights longer than the 80 m limit
   get a chicane or a slalom (cones in a line, D 6.1.1 / D 7.1.1 spacing) in their middle; both
   have zero net offset and heading.
3. Closure: the polygon turns exactly 2 pi; the small position gap left by the clothoids is
   removed exactly by changing the lengths of two straights (2 x 2 linear solve).
4. The straights are scaled to the target length; candidates failing the checks (longest
   straight, clearance between track parts, minimum radius, width) are rejected and the next
   one is drawn from the same random stream.
5. Cones: blue (left) and yellow (right) borders, at most 5 m apart and closer in corners
   (FS Driverless Specification DS 1.3); big orange cones 1 m before and after the start (and
   finish) lines; slalom cones colored by the side the car leaves them on.

The track starts in the middle of its longest straight. As on the BRAINS tracks, the car spawns
at (0, 0) facing +y, 6 m before the start line, and the center line starts at the spawn. An
autocross ends at its finish line, on the start straight ``gap`` meters before the start line.
"""

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Optional

import numpy as np

from .tracks import Track

__all__ = ["FsTrackParams", "generate_fs_track", "EVENTS"]

EVENTS = ("endurance", "autocross")

# FS Rules 2026 v1.0 / FS Driverless Specification 2026 v1.1
RULES = {
    "endurance": dict(straight_max=80.0, slalom_spacing=(9.0, 15.0), width_min=3.0),
    "autocross": dict(straight_max=80.0, slalom_spacing=(7.5, 12.0), width_min=3.0),
}
CONE_SPACING_MAX = 5.0  # DS 1.3


@dataclass
class FsTrackParams:
    event: str = "endurance"  # endurance (closed lap) or autocross (open course)
    target_length: float = 1000.0  # [m] lap (endurance) or course (autocross)
    length_tol: Optional[float] = None  # [m] default 100 (endurance), 200 (autocross)
    direction: str = "random"  # ccw, cw or random
    cmax: float = 0.05  # [1/m^2] max curvature change per meter in corner entries
    width: tuple = (3.5, 4.5)  # [m] track width on straights and corners
    hairpin_width: tuple = (4.5, 5.5)  # [m]
    hairpin_turn_deg: float = 135.0  # a corner turning more than this is a hairpin
    hairpin_radius: tuple = (5.0, 7.0)  # [m] center line radius
    corner_radius: tuple = (7.0, 22.0)  # [m] other corners (log-uniform)
    corner_arc_min: float = 12.0  # [m] min arc length of a non-hairpin corner
    min_radius: float = 4.5  # [m] lower bound of the center line radius
    straight_min: float = 2.0  # [m]
    slalom_cones: tuple = (5, 7)  # odd numbers of cones
    slalom_offset: tuple = (1.0, 1.3)  # [m] distance from the path to each slalom cone
    chicane_turn_deg: tuple = (20.0, 40.0)
    chicane_radius: tuple = (10.0, 18.0)
    max_chicanes: int = 3
    clearance: float = 1.5  # [m] min gap between the borders of non-adjacent parts
    autocross_gap: tuple = (
        15.0,
        30.0,
    )  # [m] finish line this far before the start line
    spawn_distance: float = 6.0  # [m] spawn before the start line (BRAINS)
    spacing: float = 0.5  # [m] center line point spacing
    cone_angle: float = 0.35  # [rad] cone spacing in corners = angle * edge radius
    cone_spacing_min: float = 1.5  # [m]
    max_tries: int = 400


@dataclass
class _Element:
    kind: str  # "k": curvature linear from k0 to k1; "tab": tabulated (slalom)
    length: float
    k0: float = 0.0
    k1: float = 0.0
    tag: str = "straight"
    width: float = 3.5
    feature: Optional[int] = None  # index into the feature list
    s_rel: Optional[np.ndarray] = None
    psi_rel: Optional[np.ndarray] = None
    k_rel: Optional[np.ndarray] = None
    slalom: Optional[dict] = None

    def turn(self) -> float:
        if self.kind == "k":
            return 0.5 * (self.k0 + self.k1) * self.length
        return float(self.psi_rel[-1])


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------------------------------------
# elements


def _corner_shape(theta, radius, cmax):
    """Clothoid (lt) - arc (la) - clothoid (lt), ramps >= 2 m. A turn too small for full ramps
    at this radius becomes a pure clothoid pair with a lower peak curvature."""
    a = abs(theta)
    lt = max(2.0, (1 / radius) / cmax)
    if a * radius >= lt:
        return math.copysign(1 / radius, theta), lt, a * radius - lt
    lt = max(2.0, math.sqrt(a / cmax))
    return math.copysign(a / lt, theta), lt, 0.0


def _corner(theta, radius, cmax, width, tag="corner", feature=None):
    k, lt, la = _corner_shape(theta, radius, cmax)
    parts = [
        _Element("k", lt, 0.0, k, tag + "_in", width, feature),
        _Element("k", la, k, k, tag, width, feature),
        _Element("k", lt, k, 0.0, tag + "_out", width, feature),
    ]
    return [e for e in parts if e.length > 1e-9]


def _tangent(theta, radius, cmax):
    """Distance from the polygon vertex to the corner start (approximate, for planning)."""
    k, lt, _ = _corner_shape(theta, radius, cmax)
    r = 1 / abs(k)
    return (r + lt**2 / (24 * r)) * math.tan(abs(theta) / 2) + lt / 2


def _chicane(theta, radius, cmax, width, feature):
    return (
        _corner(theta, radius, cmax, width, "chicane", feature)
        + _corner(-2 * theta, radius, cmax, width, "chicane", feature)
        + _corner(theta, radius, cmax, width, "chicane", feature)
    )


def _slalom(n_cones, d, offset, sign, width, feature):
    """Cones in a line every d; the path passes cone k at the distance offset, alternately on
    each side: a cosine between the first and last cones, quintic entry and exit with zero
    slope and curvature at the ends (C2 joins with the straights)."""
    lx = (n_cones + 1) * d
    x = np.linspace(0, lx, max(2000, int(round(lx / 0.005))))
    kpp = offset * (math.pi / d) ** 2  # |P''| at the cones
    m = np.array(
        [
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 2, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 1, 2, 3, 4, 5],
            [0, 0, 2, 6, 12, 20],
        ],
        float,
    )
    c = np.linalg.solve(m, [offset, 0, 0, -offset, 0, kpp * d**2])

    def poly(u, der):
        if der == 0:
            return np.polyval(c[::-1], u)
        if der == 1:
            return np.polyval((c[1:] * np.arange(1, 6))[::-1], u)
        return np.polyval((c[2:] * np.array([2, 6, 12, 20]))[::-1], u)

    p = offset * np.cos(math.pi * x / d)
    dp = -offset * math.pi / d * np.sin(math.pi * x / d)
    ddp = -kpp * np.cos(math.pi * x / d)
    q = x <= d
    u = x[q] / d
    p[q], dp[q], ddp[q] = poly(u, 0), poly(u, 1) / d, poly(u, 2) / d**2
    q = x >= n_cones * d
    u = (lx - x[q]) / d
    p[q], dp[q], ddp[q] = poly(u, 0), -poly(u, 1) / d, poly(u, 2) / d**2
    y, dy, ddy = (
        sign * (p - offset),
        sign * dp,
        sign * ddp,
    )  # cone line at y = -sign offset
    dsx = np.sqrt(1 + dy**2)
    s = np.concatenate(([0.0], np.cumsum(0.5 * (dsx[:-1] + dsx[1:]) * np.diff(x))))
    xc = np.arange(1, n_cones + 1) * d
    return _Element(
        "tab",
        float(s[-1]),
        tag="slalom",
        width=width,
        feature=feature,
        s_rel=s,
        psi_rel=np.arctan(dy),
        k_rel=ddy / dsx**3,
        slalom=dict(
            n_cones=n_cones,
            spacing=d,
            offset=offset,
            sign=sign,
            cones=np.column_stack((xc, np.full(n_cones, -sign * offset))),
            x_rel=x,
            y_rel=y,
            chord=lx,
        ),
    )


def _integrate(elements, h=0.02):
    """Center line of the element list on a fine grid: s, x, y, psi, kappa, element index,
    element start stations, start poses and the final heading."""
    lengths = np.array([e.length for e in elements])
    starts = np.concatenate(([0.0], np.cumsum(lengths)))
    total = starts[-1]
    s = np.arange(0, total, h)
    s = np.append(s, total) if total - s[-1] > 1e-9 else s
    psi0 = np.concatenate(([0.0], np.cumsum([e.turn() for e in elements])))
    idx = np.clip(np.searchsorted(starts, s, side="right") - 1, 0, len(elements) - 1)
    psi, kappa = np.zeros_like(s), np.zeros_like(s)
    for i, e in enumerate(elements):
        q = idx == i
        u = s[q] - starts[i]
        if e.kind == "k":
            a = (e.k1 - e.k0) / max(e.length, 1e-12)
            psi[q] = psi0[i] + e.k0 * u + 0.5 * a * u**2
            kappa[q] = e.k0 + a * u
        else:
            psi[q] = psi0[i] + np.interp(u, e.s_rel, e.psi_rel)
            kappa[q] = np.interp(u, e.s_rel, e.k_rel)
    c, sn = np.cos(psi), np.sin(psi)
    x = np.concatenate(([0.0], np.cumsum(0.5 * (c[:-1] + c[1:]) * np.diff(s))))
    y = np.concatenate(([0.0], np.cumsum(0.5 * (sn[:-1] + sn[1:]) * np.diff(s))))
    pose0 = np.column_stack(
        (np.interp(starts[:-1], s, x), np.interp(starts[:-1], s, y), psi0[:-1])
    )
    return dict(
        s=s,
        x=x,
        y=y,
        psi=psi,
        kappa=kappa,
        idx=idx,
        starts=starts[:-1],
        pose0=pose0,
        psi_end=psi0[-1],
        length=total,
    )


# ---------------------------------------------------------------------------------------------
# candidate track


class _Reject(Exception):
    pass


def _uniform(rng, bounds):
    return bounds[0] + rng.random() * (bounds[1] - bounds[0])


def _assemble(
    S, theta, R, W, Wst, hairpin, p, rules, slalom, n_chicanes, chicanes, gap
):
    """Elements: corner i then straight i (which may carry a feature), started in the middle
    of the longest plain straight. Returns (elements, features)."""
    n = len(S)
    features = []
    slalom_edge = None
    if slalom is not None:
        need = (slalom["n"] + 1) * slalom["d"] + 2 * 8
        candidates = np.flatnonzero(S >= need)
        if len(candidates) == 0 and p.event == "autocross":
            raise _Reject("no straight long enough for the slalom")
        if len(candidates):
            slalom_edge = int(candidates[np.argmax(S[candidates])])
    long = [i for i in np.flatnonzero(S > rules["straight_max"]) if i != slalom_edge]
    if (
        slalom_edge is not None
        and S[slalom_edge] - (slalom["n"] + 1) * slalom["d"] > 2 * rules["straight_max"]
    ):
        raise _Reject("straight too long even with the slalom")
    if len(long) > p.max_chicanes:
        raise _Reject("too many straights longer than 80 m")
    others = [i for i in np.flatnonzero(S >= 60) if i not in long and i != slalom_edge]
    k = min(n_chicanes, p.max_chicanes - len(long), len(others))
    chicane_edges = long + others[: max(k, 0)]

    elements = []
    n_chicane = 0
    for i in range(n):
        tag = "hairpin" if hairpin[i] else "corner"
        feature = None
        if hairpin[i]:
            features.append(dict(type="hairpin", radius_m=float(R[i])))
            feature = len(features) - 1
        elements += _corner(theta[i], R[i], p.cmax, W[i], tag, feature)
        if i == slalom_edge:
            features.append(
                dict(
                    type="slalom",
                    cones=slalom["n"],
                    spacing_m=slalom["d"],
                    offset_m=slalom["A"],
                )
            )
            e = _slalom(
                slalom["n"],
                slalom["d"],
                slalom["A"],
                slalom["sign"],
                Wst[i],
                len(features) - 1,
            )
            rest = S[i] - e.slalom["chord"]
            if rest / 2 > rules["straight_max"]:
                raise _Reject("straight too long around the slalom")
            elements += [
                _Element("k", rest / 2, width=Wst[i]),
                e,
                _Element("k", rest / 2, width=Wst[i]),
            ]
        elif i in chicane_edges:
            j = n_chicane % 3
            n_chicane += 1
            th = chicanes["theta"][j] * (-1 if i % 2 == 0 else 1)
            features.append(
                dict(
                    type="chicane",
                    turn_deg=math.degrees(chicanes["theta"][j]),
                    radius_m=float(chicanes["R"][j]),
                )
            )
            ec = _chicane(th, chicanes["R"][j], p.cmax, Wst[i], len(features) - 1)
            chord = _integrate(ec)["x"][-1]
            rest = S[i] - chord
            if rest < 2 * p.straight_min or rest / 2 > rules["straight_max"]:
                raise _Reject("the chicane does not fit")
            elements += [_Element("k", rest / 2, width=Wst[i])]
            elements += ec
            elements += [_Element("k", rest / 2, width=Wst[i])]
        else:
            elements.append(_Element("k", S[i], width=Wst[i]))

    lengths = [e.length if e.tag == "straight" else -math.inf for e in elements]
    js = int(np.argmax(lengths))
    if lengths[js] < max(30.0, 2 * (gap + 8)):
        raise _Reject("no start straight")
    half = replace(elements[js], length=lengths[js] / 2)
    return [half] + elements[js + 1 :] + elements[:js] + [replace(half)], features


def _close_loop(elements, p, rules):
    """Removes the position gap by changing the lengths of two plain straights."""
    for _ in range(6):
        g = _integrate(elements)
        residual = np.array([g["x"][-1], g["y"][-1]])
        if np.linalg.norm(residual) < 1e-7:
            return elements
        lines = [
            i
            for i, e in enumerate(elements)
            if e.tag == "straight" and e.feature is None and e.length > 6
        ]
        best, best_c = None, 0.0
        for a in range(len(lines)):
            for b in range(a + 1, len(lines)):
                pa, pb = g["pose0"][lines[a], 2], g["pose0"][lines[b], 2]
                c = abs(math.sin(pb - pa))
                if c < 0.3:
                    continue
                m = np.array(
                    [[math.cos(pa), math.cos(pb)], [math.sin(pa), math.sin(pb)]]
                )
                dl = -np.linalg.solve(m, residual)
                la = elements[lines[a]].length + dl[0]
                lb = elements[lines[b]].length + dl[1]
                if not (
                    p.straight_min <= la <= rules["straight_max"]
                    and p.straight_min <= lb <= rules["straight_max"]
                ):
                    continue
                if c > best_c:
                    best, best_c = (lines[a], lines[b], dl), c
        if best is None:
            raise _Reject("closure: no pair of straights")
        a, b, dl = best
        elements[a] = replace(elements[a], length=elements[a].length + dl[0])
        elements[b] = replace(elements[b], length=elements[b].length + dl[1])
    g = _integrate(elements)
    if math.hypot(g["x"][-1], g["y"][-1]) > 1e-4:
        raise _Reject("closure did not converge")
    return elements


def _candidate(rng, p: FsTrackParams, rules):
    # 1. skeleton (unit scale)
    n = int(rng.integers(*((11, 16) if p.event == "endurance" else (10, 15))))
    angles = np.arange(n) * 2 * np.pi / n + (rng.random(n) - 0.5) * 0.7 * 2 * np.pi / n
    radii = 1 - 0.45 * rng.random(n)
    n_hairpins = int(rng.integers(2, 4))
    hairpins = []
    for c in rng.permutation(n):
        if len(hairpins) >= n_hairpins:
            break
        if all(abs((c - h + n / 2) % n - n / 2) >= 3 for h in hairpins):
            hairpins.append(int(c))
    for c in hairpins:
        radii[c] = 1.05 + 0.15 * rng.random()
        for nb in ((c - 1) % n, (c + 1) % n):
            radii[nb] *= 0.45 + 0.15 * rng.random()
    P0 = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    direction = p.direction
    if direction == "random":
        direction = "ccw" if rng.random() < 0.5 else "cw"
    if direction == "cw":
        P0[:, 1] = -P0[:, 1]
    edges = np.roll(P0, -1, axis=0) - P0
    heading = np.arctan2(edges[:, 1], edges[:, 0])
    theta = _wrap(
        heading - np.roll(heading, 1)
    )  # turn at vertex i (edge i-1 -> edge i)
    if np.any(np.abs(theta) > math.radians(170)):
        raise _Reject("skeleton turn > 170 deg")
    hairpin = np.abs(theta) >= math.radians(p.hairpin_turn_deg)

    lo, hi = p.corner_radius
    R = np.exp(math.log(lo) + rng.random(n) * math.log(hi / lo))
    R[hairpin] = p.hairpin_radius[0] + rng.random(hairpin.sum()) * (
        p.hairpin_radius[1] - p.hairpin_radius[0]
    )
    W = p.width[0] + rng.random(n) * (p.width[1] - p.width[0])
    W[hairpin] = p.hairpin_width[0] + rng.random(hairpin.sum()) * (
        p.hairpin_width[1] - p.hairpin_width[0]
    )
    Wst = p.width[0] + rng.random(n) * (p.width[1] - p.width[0])
    R = np.maximum(R, np.maximum(p.min_radius, W / 2 + 1.5))
    R[~hairpin] = np.maximum(R[~hairpin], p.corner_arc_min / np.abs(theta[~hairpin]))

    want_slalom = rng.random() < (0.5 if p.event == "endurance" else 1.0)
    slalom = dict(
        n=int(p.slalom_cones[int(rng.integers(len(p.slalom_cones)))]),
        d=_uniform(rng, rules["slalom_spacing"]),
        A=_uniform(rng, p.slalom_offset),
        sign=1 if rng.random() >= 0.5 else -1,
    )
    if slalom["n"] % 2 == 0:
        raise ValueError("slalom_cones must be odd numbers (zero net offset)")
    n_chicanes = int(rng.integers(0, 3 if p.event == "endurance" else 2))
    chicanes = dict(
        theta=np.radians(
            p.chicane_turn_deg[0]
            + rng.random(3) * (p.chicane_turn_deg[1] - p.chicane_turn_deg[0])
        ),
        R=p.chicane_radius[0]
        + rng.random(3) * (p.chicane_radius[1] - p.chicane_radius[0]),
    )
    gap = _uniform(rng, p.autocross_gap) if p.event == "autocross" else 0.0
    tol = p.length_tol or (100.0 if p.event == "endurance" else 200.0)

    # 2-4. straights scaled to the target length, then closed exactly
    perimeter = np.sum(np.hypot(edges[:, 0], edges[:, 1]))
    scale = p.target_length / perimeter
    for _ in range(4):
        P = P0 * scale
        e = np.roll(P, -1, axis=0) - P
        t = np.array([_tangent(theta[i], R[i], p.cmax) for i in range(n)])
        S = np.hypot(e[:, 0], e[:, 1]) - t - np.roll(t, -1)
        if np.any(S < p.straight_min):
            raise _Reject(f"straight shorter than {p.straight_min} m")
        elements, features = _assemble(
            S,
            theta,
            R,
            W,
            Wst,
            hairpin,
            p,
            rules,
            slalom if want_slalom else None,
            n_chicanes,
            chicanes,
            gap,
        )
        elements = _close_loop(elements, p, rules)
        g = _integrate(elements)
        run = g["length"] - gap
        if abs(run - p.target_length) <= 0.25 * tol:
            break
        scale *= 1 + (p.target_length - run) / np.sum(S)
    if abs(run - p.target_length) > tol:
        raise _Reject(f"length {run:.0f} m off the target")
    return elements, features, g, gap, direction


# ---------------------------------------------------------------------------------------------
# track


def _loop_widths(g, elements, step):
    """(left, right) widths on the loop sampled every ``step``: element widths smoothed over
    6 m, exact in the slalom (corridor of the slalom cones)."""
    s = np.arange(0, g["length"], step)
    idx = np.clip(
        np.searchsorted(g["starts"], s, side="right") - 1, 0, len(elements) - 1
    )
    w = 0.5 * np.array([elements[i].width for i in idx])
    wl, wr = w.copy(), w.copy()
    exact = np.zeros(len(s), bool)
    for i, e in enumerate(elements):
        if e.slalom is None:
            continue
        q = idx == i
        u = s[q] - g["starts"][i]
        sl = e.slalom
        yp = np.interp(u, e.s_rel, sl["y_rel"])
        pr = np.interp(u, e.s_rel, e.psi_rel)
        yc, hw = -sl["sign"] * sl["offset"], sl["offset"] + e.width / 2
        wl[q] = ((yc + hw) - yp) / np.cos(pr)
        wr[q] = (yp - (yc - hw)) / np.cos(pr)
        exact[q] = (u > sl["spacing"] / 2) & (u < e.length - sl["spacing"] / 2)
    nw = max(1, int(round(6 / step)))
    kernel = np.ones(nw) / nw
    pad = nw

    def smooth(v):
        padded = np.concatenate((v[-pad:], v, v[:pad]))
        return np.convolve(padded, kernel, mode="same")[pad:-pad]

    wl_s, wr_s = smooth(wl), smooth(wr)
    wl[~exact], wr[~exact] = wl_s[~exact], wr_s[~exact]
    return s, wl, wr


def _sample(g, s_loop):
    """Pose and curvature on the loop at stations ``s_loop`` (any real value)."""
    L = g["length"]
    s = np.mod(s_loop, L)
    psi = np.interp(s, g["s"], np.unwrap(g["psi"]))
    return (
        np.interp(s, g["s"], g["x"]),
        np.interp(s, g["s"], g["y"]),
        psi,
        np.interp(s, g["s"], g["kappa"]),
    )


def _runs(mask, closed):
    """Lengths (in samples) of the runs of True."""
    if mask.all():
        return [len(mask)]
    if closed:
        k = int(np.argmin(mask))  # rotate so the sequence starts with False
        mask = np.roll(mask, -k)
    runs, count = [], 0
    for m in mask:
        if m:
            count += 1
        elif count:
            runs.append(count)
            count = 0
    if count:
        runs.append(count)
    return runs


def _checks(x, y, kappa, width, step, closed, length, p, rules):
    """Longest straight, clearance between non-adjacent parts, min radius, min width."""
    nw = max(1, int(round(5 / step)))
    ak = np.abs(kappa)
    if closed:
        padded = np.concatenate((ak[-nw:], ak, ak[:nw]))
        ks = np.convolve(padded, np.ones(nw) / nw, mode="same")[nw:-nw]
    else:
        ks = np.convolve(ak, np.ones(nw) / nw, mode="same")
    straight = max(_runs(ks < 0.005, closed) or [0]) * step
    k = max(1, int(round(1 / step)))
    px, py, pw = x[::k], y[::k], width[::k]
    ps = np.arange(len(px)) * k * step
    dist = np.hypot(px[:, None] - px[None], py[:, None] - py[None])
    sep = np.abs(ps[:, None] - ps[None])
    if closed:
        sep = np.minimum(sep, length - sep)
    gap = dist - 0.5 * (pw[:, None] + pw[None])
    gap[sep < 30] = np.inf
    return dict(
        straight_max_m=float(straight),
        clearance_m=float(gap.min()),
        min_radius_m=float(1 / max(ak.max(), 1e-12)),
        min_width_m=float(width.min()),
    )


def _edge_cones(edge, closed, p):
    """Cone positions along a border polyline: at most 5 m apart, closer where it turns."""
    d = np.hypot(*np.diff(edge, axis=0).T)
    u = np.concatenate(([0.0], np.cumsum(d)))
    heading = np.unwrap(np.arctan2(*np.diff(edge, axis=0).T[::-1]))
    k = np.abs(np.gradient(heading)) / np.maximum(d, 1e-6)
    k = np.append(k, k[-1])
    k = np.array([k[max(0, i - 4) : i + 5].max() for i in range(len(k))])
    end = u[-1] - (0.5 * CONE_SPACING_MAX if closed else 0.0)
    positions, pos = [], 0.0
    while pos <= end:
        positions.append(pos)
        kk = np.interp(pos, u, k)
        pos += min(
            CONE_SPACING_MAX, max(p.cone_spacing_min, p.cone_angle / max(kk, 1e-6))
        )
    if not closed and positions[-1] < u[-1] - 0.5:
        positions.append(u[-1])
    positions = np.array(positions)
    return np.column_stack([np.interp(positions, u, edge[:, i]) for i in (0, 1)])


def generate_fs_track(seed: int, name: str, params: FsTrackParams = None):
    """One procedural FS track. Returns (Track, info); info holds the seed, the parameters,
    the features (with their center line stations), the check results and the number of
    candidates drawn."""
    p = params or FsTrackParams()
    if p.event not in EVENTS:
        raise ValueError(f"event must be one of {EVENTS}")
    rules = RULES[p.event]
    rng = np.random.default_rng(seed)
    rejects = []
    for attempt in range(1, p.max_tries + 1):
        try:
            elements, features, g, gap, direction = _candidate(rng, p, rules)
        except _Reject as e:
            rejects.append(str(e))
            continue
        closed = p.event == "endurance"
        L = g["length"]
        run = L - gap
        step = p.spacing
        # center line stations on the loop, from the spawn
        if closed:
            n = int(round(L / step))
            s_loop = -p.spawn_distance + np.arange(n) * (L / n)
        else:
            n = int(round((run + p.spawn_distance) / step))
            s_loop = np.linspace(-p.spawn_distance, run, n + 1)
        x, y, psi, kappa = _sample(g, s_loop)
        ws, wl_loop, wr_loop = _loop_widths(g, elements, step / 2)
        sm = np.mod(s_loop, L)
        wl = np.interp(sm, ws, wl_loop, period=L)
        wr = np.interp(sm, ws, wr_loop, period=L)
        checks = _checks(
            x, y, kappa, wl + wr, s_loop[1] - s_loop[0], closed, L, p, rules
        )
        why = None
        if checks["straight_max_m"] > rules["straight_max"]:
            why = f"straight {checks['straight_max_m']:.0f} m"
        elif checks["clearance_m"] < p.clearance:
            why = f"clearance {checks['clearance_m']:.2f} m"
        elif checks["min_radius_m"] < p.min_radius - 0.05:
            why = f"min radius {checks['min_radius_m']:.2f} m"
        elif checks["min_width_m"] < rules["width_min"]:
            why = f"width {checks['min_width_m']:.2f} m"
        if why:
            rejects.append(why)
            continue
        break
    else:
        raise RuntimeError(
            f"seed {seed}: no valid {p.event} track in {p.max_tries} candidates "
            f"(last: {rejects[-1] if rejects else '?'})"
        )

    # borders and cones
    left = np.column_stack((-np.sin(psi), np.cos(psi)))
    line = np.column_stack((x, y))
    edges = {"left": line + wl[:, None] * left, "right": line - wr[:, None] * left}
    s_line = s_loop - s_loop[0]  # station on the center line (0 at the spawn)
    start_lines = [p.spawn_distance] + ([] if closed else [p.spawn_distance + run])
    oranges = []
    for station in start_lines:
        for ds in (-1.0, 1.0):
            st = station + ds
            if not closed and st > s_line[-1]:
                st = s_line[-1]
            for side in ("left", "right"):
                e = edges[side]
                if closed:
                    pt = [
                        np.interp(st, s_line, e[:, i], period=s_line[-1] + step)
                        for i in (0, 1)
                    ]
                else:
                    pt = [np.interp(st, s_line, e[:, i]) for i in (0, 1)]
                oranges.append((pt, side))
    orange_xy = np.array([o[0] for o in oranges])
    cones, colors, sides = [], [], []
    for side, color in (("left", "blue"), ("right", "yellow")):
        border = edges[side]
        if closed:
            border = np.vstack((border, border[:1]))
        pts = _edge_cones(border, closed, p)
        far = np.min(np.hypot(*(pts[:, None] - orange_xy[None]).transpose(2, 0, 1)), 1)
        pts = pts[far > 1.2]
        # fill the gaps the removal opened next to the lines (<= 5 m, DS 1.3)
        mine = np.array([o[0] for o in oranges if o[1] == side])
        allpts = np.vstack((pts, mine))
        u = np.argmin(
            np.hypot(*(allpts[:, None] - border[None]).transpose(2, 0, 1)), axis=1
        )
        order = np.argsort(u)
        allpts, u = allpts[order], u[order]
        extra = []
        nxt = list(range(1, len(allpts))) + ([0] if closed else [])
        for i, j in zip(range(len(allpts)), nxt):
            gap_m = np.linalg.norm(allpts[j] - allpts[i])
            if gap_m > CONE_SPACING_MAX:
                m = int(math.ceil(gap_m / CONE_SPACING_MAX)) - 1
                for k in range(1, m + 1):
                    extra.append(allpts[i] + (allpts[j] - allpts[i]) * k / (m + 1))
        pts = np.vstack([pts] + ([np.array(extra)] if extra else []))
        cones += list(pts)
        colors += [color] * len(pts)
        sides += [side] * len(pts)
    for pt, side in oranges:
        cones.append(np.array(pt))
        colors.append("big_orange")
        sides.append(side)

    # slalom cones (colored by the side the car leaves them on) and feature stations
    spawn_loop = s_loop[0]
    feature_ranges = {}
    for i, e in enumerate(elements):
        if e.feature is None:
            continue
        a, b = g["starts"][i], g["starts"][i] + e.length
        lo, hi = feature_ranges.get(e.feature, (a, b))
        feature_ranges[e.feature] = (min(lo, a), max(hi, b))
        if e.slalom is not None:
            sl = e.slalom
            x0, y0, p0 = g["pose0"][i]
            rot = np.array(
                [[math.cos(p0), -math.sin(p0)], [math.sin(p0), math.cos(p0)]]
            )
            world = sl["cones"] @ rot.T + (x0, y0)
            for k, pt in enumerate(world, start=1):
                on_left = -sl["sign"] * (-1) ** k > 0
                cones.append(pt)
                colors.append("blue" if on_left else "yellow")
                sides.append("left" if on_left else "right")
    for f, (a, b) in feature_ranges.items():
        features[f]["s_start_m"] = round(float(np.mod(a - spawn_loop, L)), 2)
        features[f]["s_end_m"] = round(float(np.mod(b - spawn_loop, L)), 2)

    # BRAINS frame: spawn at (0, 0) facing +y
    rot = math.pi / 2 - psi[0]
    c, s = math.cos(rot), math.sin(rot)

    def to_spawn(pts):
        d = np.asarray(pts) - line[0]
        return np.column_stack((c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]))

    track = Track(
        name=name,
        cones=to_spawn(np.array(cones)),
        colors=colors,
        sides=sides,
        center_line=to_spawn(line),
        widths=np.column_stack((wr, wl)),
    )
    info = {
        "seed": seed,
        "event": p.event,
        "closed": closed,
        "direction": direction,
        "length_m": round(float(run), 2),
        "start_line_s_m": p.spawn_distance,
        "finish_line_s_m": None if closed else round(float(p.spawn_distance + run), 2),
        "features": features,
        "checks": {k: round(v, 3) for k, v in checks.items()},
        "candidates": attempt,
        "params": {k: v for k, v in asdict(p).items()},
        "generator": "track_database.fs_track (port of the EPFL RT track-gen "
        "tg_procedural); SYNTHETIC layout, not a real event",
        "rules": "FS Rules 2026 v1.0 D 6.1 / D 7.1, FS Driverless Specification 2026 "
        "v1.1 DS 1.3",
    }
    return track, info
