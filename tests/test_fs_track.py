import json
import math
import os

import numpy as np
import pytest

from track_database import check_track, load_track, save_track
from track_database.cli import main
from track_database.fs_track import (
    FsTrackParams,
    _corner,
    _integrate,
    _slalom,
    generate_fs_track,
)
from track_database.lts import to_lts


@pytest.fixture(scope="module")
def endurance():
    return generate_fs_track(1, "end", FsTrackParams(event="endurance"))


@pytest.fixture(scope="module")
def autocross():
    return generate_fs_track(1, "ax", FsTrackParams(event="autocross"))


def test_same_seed_same_track():
    a, _ = generate_fs_track(3, "a")
    b, _ = generate_fs_track(3, "a")
    np.testing.assert_array_equal(a.center_line, b.center_line)
    np.testing.assert_array_equal(a.cones, b.cones)
    c, _ = generate_fs_track(4, "a")
    assert len(c.center_line) != len(a.center_line) or not np.allclose(
        c.center_line, a.center_line
    )


def test_corner_turns_and_curvature_is_continuous():
    elements = _corner(math.radians(90), 10.0)
    g = _integrate(elements, 0.01)
    assert g["psi"][-1] == pytest.approx(math.pi / 2)
    assert np.max(np.abs(g["kappa"])) == pytest.approx(0.1)
    assert np.max(np.abs(np.diff(g["kappa"]) / np.diff(g["s"]))) <= 0.05 + 1e-9


def test_slalom_passes_its_cones_at_the_offset():
    e, x, y = _slalom(5, 10.0, 1.2, 1)
    psi = e.tab[1]
    assert psi[0] == pytest.approx(0, abs=1e-9)
    assert psi[-1] == pytest.approx(0, abs=1e-9)
    assert y[-1] == pytest.approx(0, abs=1e-9)  # no net offset
    path = np.column_stack((x, y))
    for cone in e.tab[3]:
        assert np.min(np.hypot(*(path - cone).T)) == pytest.approx(1.2, abs=0.05)
    np.testing.assert_allclose(np.diff(e.tab[3][:, 0]), 10.0)
    # curvature continuous: no step at the ends or at the joins with the cosine
    assert np.max(np.abs(np.diff(e.tab[2]))) < 0.01


@pytest.mark.parametrize("event", ["endurance", "autocross"])
def test_tracks_follow_the_rules(event, endurance, autocross):
    track, info = endurance if event == "endurance" else autocross
    c = info["checks"]
    assert c["straight_max_m"] <= 80
    assert c["width_m"] >= 3
    assert c["min_radius_m"] >= 4.45
    assert c["clearance_m"] >= 1.5
    assert abs(info["length_m"] - 1000) <= (100 if event == "endurance" else 200)
    # cone spacing along each border <= 5 m (DS 1.3), big orange cones included, slalom
    # cones (about 1.2 m from the path, inside the corridor) excluded
    line = track.center_line
    for side in ("left", "right"):
        mask = np.array([sd == side for sd in track.sides])
        cones = track.cones[mask]
        d = np.hypot(*(cones[:, None] - line[None]).transpose(2, 0, 1))
        cones, along = cones[d.min(1) > 1.6], np.argmin(d, 1)[d.min(1) > 1.6]
        border = cones[np.argsort(along)]
        gaps = np.hypot(*np.diff(border, axis=0).T)
        assert gaps.max() <= 5.0 + 1e-6


def test_brains_spawn_and_contract(tmp_path, endurance, autocross):
    for track, info in (endurance, autocross):
        np.testing.assert_allclose(track.center_line[0], [0, 0], atol=1e-9)
        d = track.center_line[1] - track.center_line[0]
        assert math.atan2(d[1], d[0]) == pytest.approx(math.pi / 2, abs=1e-6)
        report = check_track(save_track(track, str(tmp_path), decimals=4))
        assert report.errors == [] and report.warnings == []
        assert track.colors.count("big_orange") == (4 if info["closed"] else 8)
        # blue cones on the left at the start
        blue = track.cones_of("blue")
        near = blue[np.hypot(*blue.T) < 8]
        assert np.all(near[:, 0] < 0)


def test_closed_and_open_lts_export(endurance, autocross):
    track, info = endurance
    lts = to_lts(track)
    assert lts.closed
    assert lts.length_m == pytest.approx(info["length_m"], rel=0.002)
    assert abs(lts.psi[-1] - lts.psi[0]) == pytest.approx(2 * math.pi, abs=0.05)
    track, info = autocross
    lts = to_lts(track, meta={"closed": info["closed"]})
    assert not lts.closed
    assert lts.length_m == pytest.approx(info["length_m"] + 6, rel=0.002)
    assert lts.s_start_line == pytest.approx(6, abs=0.5)


def test_features_have_stations(endurance):
    _, info = endurance
    for f in info["features"]:
        assert 0 <= f["s_start_m"] < info["length_m"] + 10
        assert f["type"] in ("hairpin", "chicane", "slalom")


def test_cli_generate_fs(tmp_path):
    out = str(tmp_path)
    args = ["generate", "fs", out, "--event", "autocross", "--count", "2"]
    assert main(args) == 0
    assert main(args) == 1  # refuses to overwrite
    for seed in (0, 1):
        folder = os.path.join(out, f"fs_autocross_{seed:03d}")
        assert check_track(folder).errors == []
        with open(os.path.join(folder, f"fs_autocross_{seed:03d}_meta.json")) as f:
            meta = json.load(f)
        assert meta["closed"] is False and meta["event"] == "autocross"
        load_track(folder)


def test_invalid_fs_params_rejected():
    with pytest.raises(ValueError, match="event"):
        generate_fs_track(0, "bad", FsTrackParams(event="skidpad"))
    with pytest.raises(ValueError, match="direction"):
        generate_fs_track(0, "bad", FsTrackParams(direction="left"))
    with pytest.raises(ValueError, match="spacing"):
        generate_fs_track(0, "bad", FsTrackParams(spacing=0.0))
