import json
import math
import os

import numpy as np
import pytest

from track_database import Track, generate_random_track, save_track
from track_database.cli import main
from track_database.lts import LtsParams, is_closed, save_lts, to_lts


def circle(radius=10.0, n=16, start=0.0, repeat_first=False, widths=(1.5, 1.5)):
    """Counter-clockwise circle sampled at n points (optionally repeating the first one)."""
    th = start + np.linspace(0, 2 * np.pi, n, endpoint=False)
    points = np.column_stack((radius * np.cos(th), radius * np.sin(th)))
    if repeat_first:
        points = np.vstack((points, points[:1]))
    return Track(
        "circle",
        center_line=points,
        widths=np.tile(np.array(widths, float), (len(points), 1)),
    )


def test_circle_curvature_and_length():
    # 16 points 3.9 m apart: the default smoothing (1 m) removes the spline's ripple
    lts = to_lts(circle())
    assert lts.closed
    np.testing.assert_allclose(lts.kappa, 0.1, atol=0.004)
    assert lts.length_m == pytest.approx(2 * np.pi * 10, rel=0.005)
    # constant spacing, last point one step before the first (no repeated point)
    ds = np.diff(lts.s)
    np.testing.assert_allclose(ds, ds[0])
    assert lts.length_m == pytest.approx(lts.s[-1] + ds[0])
    # heading is continuous and turns once to the left
    assert lts.psi[-1] - lts.psi[0] == pytest.approx(2 * np.pi, abs=0.05)


def test_clockwise_circle_has_negative_curvature():
    track = circle()
    track.center_line = track.center_line[::-1].copy()
    assert np.all(to_lts(track).kappa < 0)


def test_repeated_first_point_is_dropped():
    a, b = to_lts(circle()), to_lts(circle(repeat_first=True))
    assert a.length_m == pytest.approx(b.length_m)
    assert len(a.s) == len(b.s)


def test_closure_from_the_gap(track):
    assert not is_closed(track.center_line)  # the straight conftest track
    assert is_closed(circle().center_line)
    assert not to_lts(track).closed


def test_closure_can_be_forced(track):
    assert to_lts(circle(), LtsParams(closed=False)).closed is False
    assert to_lts(circle(), meta={"closed": False}).closed is False
    # the parameter wins over the meta file
    assert to_lts(circle(), LtsParams(closed=True), meta={"closed": False}).closed


def test_open_straight_keeps_its_ends(track):
    lts = to_lts(track)
    np.testing.assert_allclose([lts.x[0], lts.y[0]], track.center_line[0], atol=1e-9)
    np.testing.assert_allclose([lts.x[-1], lts.y[-1]], track.center_line[-1], atol=1e-9)
    np.testing.assert_allclose(lts.kappa, 0, atol=1e-9)
    np.testing.assert_allclose(lts.psi, np.pi / 2, atol=1e-9)
    assert lts.length_m == pytest.approx(35.0)
    # the start line (orange cones at y = 0) is 5 m after the first center line point
    assert lts.s_start_line == pytest.approx(5.0, abs=lts.s[1])


def test_closed_track_starts_at_the_start_line():
    track = circle(start=0.3)
    track.cones = np.array([[-11.5, 0.0], [-8.5, 0.0]])  # start line at angle pi
    track.colors, track.sides = ["big_orange"] * 2, ["unknown"] * 2
    lts = to_lts(track)
    assert lts.s_start_line == 0.0
    np.testing.assert_allclose([lts.x[0], lts.y[0]], [-10, 0], atol=0.2)


def test_widths_follow_the_center_line():
    lts = to_lts(circle(widths=(1.0, 2.0)))  # right 1 m, left 2 m
    np.testing.assert_allclose(lts.w_right, 1.0)
    np.testing.assert_allclose(lts.w_left, 2.0)
    T = lts.to_struct()
    # the left border of a counter-clockwise circle is inside: radius 10 - 2
    radius_left = np.hypot(T["edgeL"][:, 0], T["edgeL"][:, 1])
    radius_right = np.hypot(T["edgeR"][:, 0], T["edgeR"][:, 1])
    np.testing.assert_allclose(radius_left, 8.0, atol=0.1)
    np.testing.assert_allclose(radius_right, 11.0, atol=0.1)


def test_random_track_radius_is_kept():
    track, info = generate_random_track(3, "rand")
    lts = to_lts(track)
    assert lts.closed
    assert lts.length_m == pytest.approx(info["length_m"], rel=0.02)
    assert lts.min_radius_m == pytest.approx(info["center_line_min_radius_m"], rel=0.15)


def test_saved_mat_has_the_lts_fields(tmp_path):
    loadmat = pytest.importorskip("scipy.io").loadmat
    path = save_lts(to_lts(circle()), str(tmp_path))
    assert path == os.path.join(str(tmp_path), "circle", "circle_track.mat")
    T = loadmat(path, squeeze_me=True, struct_as_record=False)["T"]
    for name in ("s", "x", "y", "psi", "kappa", "wL", "wR"):
        assert getattr(T, name).ndim == 1
    assert T.length_m == pytest.approx(2 * np.pi * 10, rel=0.01)
    assert T.name == "circle"
    raw = loadmat(path)["T"]["s"][0, 0]
    assert raw.shape[1] == 1  # column vectors, as in the LTS tracks
    table = np.loadtxt(path.replace(".mat", ".csv"), delimiter=",", skiprows=1)
    assert table.shape == (len(T.s), 7)


def test_cli_export(tmp_path, track_folder):
    pytest.importorskip("scipy")
    tracks = os.path.dirname(track_folder)
    meta = os.path.join(track_folder, "straight_meta.json")
    with open(meta, "w") as f:
        json.dump({"provenance": "unit test"}, f)
    out = tmp_path / "lts"
    # the straight conftest track is open: refused without --allow-open
    assert main(["export", "lts", tracks, "--out", str(out)]) == 1
    assert not (out / "straight").exists()
    assert main(["export", "lts", tracks, "--out", str(out), "--allow-open"]) == 0
    loadmat = pytest.importorskip("scipy.io").loadmat
    T = loadmat(out / "straight" / "straight_track.mat", squeeze_me=True)["T"]
    assert T["provenance"].item() == "unit test"
    assert not T["closed"].item()


def test_cli_export_refuses_broken_tracks(tmp_path, track_folder):
    with open(os.path.join(track_folder, "straight_center_line.csv"), "a") as f:
        f.write("1.0,nan,1.5,1.5\n")
    assert main(["export", "lts", track_folder, "--out", str(tmp_path / "o")]) == 1


def test_open_track_start_line_is_the_first_orange_group(track):
    # big orange cones at the start (y = 0) and at a finish line (y = 25)
    finish = np.array([[-1.6, 25.0], [1.6, 25.0]])
    track.cones = np.vstack((track.cones, finish))
    track.colors = track.colors + ["big_orange"] * 2
    track.sides = track.sides + ["left", "right"]
    lts = to_lts(track)
    assert lts.s_start_line == pytest.approx(5.0, abs=lts.s[1])


def test_cli_export_does_not_overwrite(tmp_path):
    pytest.importorskip("scipy")
    track = circle()
    track.cones = np.array([[-11.5, 0.0], [-8.5, 0.0]])
    track.colors, track.sides = ["big_orange"] * 2, ["unknown"] * 2
    folder = save_track(track, str(tmp_path / "tracks"))
    out = str(tmp_path / "lts")
    assert main(["export", "lts", folder, "--out", out]) == 0
    mat = os.path.join(out, "circle", "circle_track.mat")
    before = os.path.getmtime(mat)
    assert main(["export", "lts", folder, "--out", out]) == 1
    assert os.path.getmtime(mat) == before
    assert main(["export", "lts", folder, "--out", out, "--force"]) == 0


def test_closed_start_line_across_the_end_of_the_loop():
    # cone rows 1 m before and after the start line at angle pi, the center line starting
    # between them: both rows are one line, s = 0 goes to the line, not to one row
    for start in (math.pi - 0.05, math.pi + 0.05):
        track = circle(radius=10.0, n=200, start=start)
        rows = [math.pi - 0.1, math.pi + 0.1]  # +-1 m along the circle
        track.cones = np.array(
            [[r * math.cos(a), r * math.sin(a)] for a in rows for r in (8.5, 11.5)]
        )
        track.colors, track.sides = ["big_orange"] * 4, ["unknown"] * 4
        lts = to_lts(track)
        np.testing.assert_allclose([lts.x[0], lts.y[0]], [-10, 0], atol=0.3)


def test_invalid_params_and_zero_length_rejected():
    with pytest.raises(ValueError, match="ds"):
        to_lts(circle(), LtsParams(ds=0.0))
    with pytest.raises(ValueError, match="smooth_m"):
        to_lts(circle(), LtsParams(smooth_m=-1.0))
    degenerate = Track(
        "zero",
        center_line=np.zeros((3, 2)),
        widths=np.ones((3, 2)),
    )
    with pytest.raises(ValueError, match="zero length"):
        to_lts(degenerate, LtsParams(closed=False))
