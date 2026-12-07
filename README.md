# track_database

A command line tool (and small Python package) to **check, plot, generate, mirror and export**
Formula Student track folders. The tracks themselves live in BRAINS, which reads
them with its own readers.

This repository defines the **track contract** below: the file format BRAINS expects.
`track-db check` tests a folder against it, so a broken track is caught before a node
fails on it.

## Install

```bash
uv tool install "git+https://github.com/EPFL-RT/track_database.git@v4.0.0"
# or: pip install "git+https://github.com/EPFL-RT/track_database.git@v4.0.0"
```

This installs the `track-db` command (`python -m track_database` works too).

## Usage

```bash
track-db check ~/brains/tracks            # every track of a tracks folder
track-db check ~/brains/tracks/skidpad    # one track
track-db plot ~/brains/tracks/skidpad     # or --save skidpad.png
track-db generate random ~/brains/tracks --count 5 --start-seed 100
track-db generate fs ~/brains/tracks --event autocross --count 5
track-db mirror ~/brains/tracks/fsds_competition_1 ~/brains/tracks/fsds_competition_1_mirrored
```

- `check` prints the errors and warnings of each track, with the file and line, and exits
  with 1 if a track has an error (`--strict`: or a warning).
- `plot` draws a track. It opens a window, or saves the image with `--save` (the format follows the extension, e.g. `.png` or `.pdf`).
- `generate random` writes closed tracks `<prefix><seed>/` (default prefix `track_rand_`),
  with a `<name>_meta.json` of the seed and the main parameters. The same seed always gives the same
  track. A car spawned at (0, 0) facing +y (like on the BRAINS tracks) starts on a straight,
  6 m behind the start line (`--starting-straight-length`). It refuses to overwrite existing
  track folders unless you pass `--force`.
  `track-db generate random --help` lists the parameters (width, corner radius, length,
  cone spacing...). The generator is adapted from the
  [EUFS track generator](https://gitlab.com/eufs/public/eufs_sim) (see License).
- `generate fs` writes Formula Student tracks built from FS elements, `--event endurance`
  (closed laps of about 1 km, D 7.1) or `--event autocross` (open courses, D 6.1): clothoid
  corners (no curvature jumps), hairpins, chicanes and slaloms (cones in a line), at most
  80 m straights, a constant width of 3.5 to 4.5 m, 4.5 m minimum center line radius, cones at most 5 m
  apart (DS 1.3) and big orange cones at the start (and finish) lines. The car spawns at
  (0, 0) facing +y, 6 m before the start line; an autocross ends at its finish line, on the
  start straight before the start line. `<name>_meta.json` lists the features with their
  center line stations, the checks and the parameters. Ported from the EPFL RT lap time
  simulator generator (track-gen); the same seed always gives the same track. `export lts`
  refuses the open autocross courses without `--allow-open` (see below).
- `mirror` writes the mirror image of a track, named after its new folder. It mirrors
  across the start axis, so the start and its direction don't change. Blue and yellow
  cones are swapped so that blue cones stay on the left.

## Export to the lap time simulator

```bash
pip install "track_database[lts] @ git+https://github.com/EPFL-RT/track_database.git"  # adds scipy
track-db export lts ~/brains/tracks --out ~/lts_tracks        # every track of a tracks folder
track-db export lts ~/brains/tracks/fsds_competition_1 --out ~/lts_tracks --ds 0.25 --smooth 1
```

`export lts` writes `<out>/<name>/<name>_track.mat` for the EPFL RT lap time simulator (LTS),
a MATLAB struct `T` with the fields of the LTS tracks: column vectors `s` (from 0, [m]), `x`,
`y` [m], `psi` (continuous heading [rad]), `kappa` (positive to the left [1/m]), and
`length_m`. It adds `closed`, `wL`/`wR` (left/right widths [m]), `edgeL`/`edgeR` (borders,
N x 2), `s_start_line`, `name` and `provenance`; `<name>_track.csv` has `s, x, y, psi, kappa,
wL, wR`.
The reference line is the center line, joined by a centripetal Catmull-Rom spline, resampled
every `--ds` and smoothed (`--smooth`, a Gaussian with Tukey's twicing, which keeps the
corner radii: on a 4.5 m circle the length and curvature are within 0.1 %).

- A track is **closed** when its center line ends within 1.5 times its longest segment of its
  first point (a repeated first point is fine). `--closed` / `--open` or `"closed"` in
  `<name>_meta.json` override it. A closed track does not repeat its first point and starts
  (s = 0) at its start line (the big orange cones).
- An **open** track (e.g. an autocross) keeps its first center line point as s = 0: on the
  BRAINS tracks, the spawn 6 m before the start line (`s_start_line` gives the line).
- **Open courses are refused** unless `--allow-open` is given: the LTS `make_trajectory`
  closes every track (it joins the last point to the first and makes the speed profile
  periodic), so an open course needs an open-course trajectory in the LTS first.
- Existing `<name>_track` files are not replaced without `--force`.
- Tracks with contract errors are not exported (run `track-db check`).

`<name>_meta.json` is optional. Besides what `generate random` writes, `export lts` reads
`"closed"` (true or false) and `"provenance"` (a string) from it.

## Track contract

A track named `<name>` is a folder `<name>/` containing these two files:

**`<name>_cones.csv`**, one cone per row:
```
cone_type,X,Y,Z,std_X,std_Y,std_Z,right,left
blue,-1.5,5.0,0.0,0.0,0.0,0.0,0,1
```
- `cone_type`: `blue`, `yellow`, `big_orange` or `small_orange`.
- `X`, `Y` [m]: position. `Z` and the standard deviations `std_*` are not used (0).
- `right`, `left`: 0 or 1, the side of the track the cone is on (not both 1).

**`<name>_center_line.csv`**, at least 2 points:
```
x,y,right_width,left_width
0.0,0.0,1.5,1.5
```
- `x`, `y` [m]: center line point. `right_width`, `left_width` [m] > 0: distance to the
  right and left borders.

Both files: the header is exactly the one above, without spaces (a leading `# `, as written
by `numpy.savetxt`, is accepted), every row has all the columns, there are no spaces around
the values, the numbers are plain decimals with an optional exponent (`1.5`, `-2e-3`; no
`nan` or `inf`), and there are no blank lines.

`track-db check` reports as **errors** everything above, plus a start line that doesn't
cross the center line. It reports as **warnings**: blue cones not marked left or yellow ones
not marked right, duplicate cones (closer than 5 cm), fewer than 2 big orange cones and a
track narrower than 3 m.

## Python

```python
from track_database import load_track, save_track, check_track, generate_random_track
from track_database.mirror import mirror

track = load_track("~/brains/tracks/fsds_competition_1")
track.cones, track.colors, track.sides     # (N, 2) positions, one color and side per cone
track.center_line, track.widths            # (M, 2) points, (M, 2) right and left widths
save_track(mirror(track), "/tmp/tracks")   # writes /tmp/tracks/fsds_competition_1/
check_track("/tmp/tracks/fsds_competition_1").errors

from track_database.lts import save_lts, to_lts
lts = to_lts(track)                        # s, x, y, psi, kappa, length_m, closed, ...
save_lts(lts, "/tmp/lts_tracks")           # <name>/<name>_track.mat (needs scipy)

from track_database.fs_track import FsTrackParams, generate_fs_track
track, info = generate_fs_track(7, "fs_endurance_007", FsTrackParams(event="endurance"))
```

## Development

```bash
pip install -e . pytest
python -m pytest tests
```

## License

MIT (see LICENSE.md), except `track_database/random_track.py`, which is derived from the EUFS
track generator and stays under the Apache License 2.0 (see `track_database/LICENSE.eufs_sim`).
