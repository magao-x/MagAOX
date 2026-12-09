import datetime

import numpy as np
import pytest
from astropy.io import fits

from magaox import dm_playback
from magaox.dm_playback import (
    align_to_tweeter,
    estimate_archive_shape,
    expand_xrif_paths,
    limit_to_budget,
    make_playback_hdul,
    read_xrif_sequence,
)

MS = 1_000_000


def test_align_holds_most_recent_woofer_frame():
    woofer_t = np.array([0, 4, 8, 12]) * MS
    tweeter_t = np.arange(-2, 15) * MS
    tweeter_slice, woofer_slice, windex = align_to_tweeter(tweeter_t, woofer_t)

    # tweeter frames before the first or after the last woofer frame are dropped
    assert tweeter_t[tweeter_slice][0] == 0
    assert tweeter_t[tweeter_slice][-1] == 12 * MS
    assert woofer_slice == slice(0, 4)
    # a tweeter frame acquired at the same time as a woofer frame uses it
    assert list(windex) == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3]
    assert windex.dtype == np.int32


def test_align_window_trims_woofer_frames():
    woofer_t = np.array([0, 4, 8, 12]) * MS
    tweeter_t = np.arange(0, 13) * MS
    tweeter_slice, woofer_slice, windex = align_to_tweeter(tweeter_t, woofer_t, start_ns=5 * MS, end_ns=9 * MS)

    assert list(tweeter_t[tweeter_slice] // MS) == [5, 6, 7, 8, 9]
    assert woofer_slice == slice(1, 3)
    assert list(windex) == [0, 0, 0, 1, 1]


def test_align_rejects_disjoint_recordings():
    with pytest.raises(ValueError):
        align_to_tweeter(np.array([0, 1]) * MS, np.array([5, 6]) * MS)


def test_playback_hdul_layout_and_flats(tmp_path):
    tweeter = np.arange(5 * 2 * 3, dtype=np.float32).reshape(5, 2, 3)
    woofer = np.full((3, 4, 4), 10, dtype=np.uint16)
    woofer[1] = 20
    tweeter_t = np.arange(5) * MS
    woofer_t = np.array([0, 2, 4]) * MS

    flat_path = tmp_path / 'woofer_flat.fits'
    fits.writeto(flat_path, np.ones((4, 4), dtype=np.float32))

    hdul = make_playback_hdul(tweeter, tweeter_t, woofer, woofer_t, woofer_flat=str(flat_path))
    out = tmp_path / 'playback.fits'
    hdul.writeto(out)

    with fits.open(out) as f:
        assert [h.name for h in f] == ['PRIMARY', 'TWEETER', 'WOOFER', 'WINDEX']
        assert f['TWEETER'].data.dtype == np.dtype('>f4')
        assert f['TWEETER'].header['NAXIS1'] == 3  # width, as in the DM shmim
        np.testing.assert_array_equal(f['TWEETER'].data, tweeter)
        np.testing.assert_array_equal(f['WOOFER'].data[1], 19)
        assert f['WINDEX'].data.shape == (1, 5)
        assert list(f['WINDEX'].data[0]) == [0, 0, 1, 1, 2]
        assert f[0].header['NTWEETER'] == 5
        assert f[0].header['WFFLAT'] == str(flat_path)
        assert f[0].header['TWFLAT'] == ''


def test_flat_shape_must_match(tmp_path):
    flat_path = tmp_path / 'flat.fits'
    fits.writeto(flat_path, np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        make_playback_hdul(
            np.zeros((2, 2, 2)), np.arange(2) * MS, np.zeros((1, 2, 2)), np.zeros(1, dtype=np.int64),
            tweeter_flat=str(flat_path),
        )


def test_expand_xrif_paths_keeps_archive_spanning_start(tmp_path):
    names = [f'dmtweeter_20261208120{m}00000000000.xrif' for m in range(5)]
    for i, n in enumerate(names):
        sub = tmp_path / ('a' if i % 2 else 'b')  # archives in date subdirectories are found recursively
        sub.mkdir(exist_ok=True)
        (sub / n).touch()
    utc = datetime.timezone.utc
    paths = expand_xrif_paths(
        [str(tmp_path)],
        start=datetime.datetime(2026, 12, 8, 12, 1, 30, tzinfo=utc),
        end=datetime.datetime(2026, 12, 8, 12, 3, 0, tzinfo=utc),
    )
    assert [p.name for p in paths] == names[1:4]


def _touch_archives(tmp_path, device, minutes):
    paths = []
    for m in minutes:
        p = tmp_path / f'{device}_2026120812{m:02d}00000000000.xrif'
        p.touch()
        paths.append(p)
    return paths


def test_limit_to_budget_keeps_earliest_files_with_covering_woofer(tmp_path):
    tweeter = _touch_archives(tmp_path, 'dmtweeter', range(0, 10))
    woofer = _touch_archives(tmp_path, 'dmwoofer', range(0, 10, 2))

    # 3 tweeter files end where tweeter file 3 (minute 3) starts, so woofer files at minutes 0 and 2 cover them
    t, w = limit_to_budget(tweeter, woofer, 100, 10, max_bytes=3 * 100 + 2 * 10)
    assert t == tweeter[:3]
    assert w == woofer[:2]

    t, w = limit_to_budget(tweeter, woofer, 100, 10, max_bytes=1e9)
    assert t == tweeter and w == woofer

    with pytest.raises(ValueError):
        limit_to_budget(tweeter, woofer, 100, 10, max_bytes=50)


def test_read_xrif_sequence_assembles_in_order(tmp_path, monkeypatch):
    paths = _touch_archives(tmp_path, 'dmtweeter', range(7))
    sizes = {p: 3 for p in paths}
    sizes[paths[4]] = 5  # more frames than the example archive: the buffer grows
    sizes[paths[6]] = 1  # partial last archive

    def fake_decode(path):
        i = paths.index(path)
        n = sizes[path]
        t = (np.arange(n) + 10 * i) * MS
        return np.full((n, 2, 2), i, np.float32), t

    monkeypatch.setattr(dm_playback, 'xrif_header_shape', lambda p: (3, (2, 2)))
    monkeypatch.setattr(dm_playback, '_decode_xrif', fake_decode)
    frames, times = read_xrif_sequence(paths, max_workers=2)

    assert frames.shape == (sum(sizes.values()), 2, 2)
    assert np.all(np.diff(times) > 0)
    assert list(np.unique(frames[:, 0, 0])) == list(range(7))
    assert np.count_nonzero(frames[:, 0, 0] == 4) == 5


def test_read_xrif_sequence_rejects_shape_change(tmp_path, monkeypatch):
    paths = _touch_archives(tmp_path, 'dmtweeter', range(2))
    monkeypatch.setattr(dm_playback, 'xrif_header_shape', lambda p: (1, (2, 2)))
    monkeypatch.setattr(
        dm_playback, '_decode_xrif',
        lambda p: (np.zeros((1, 3, 3) if p == paths[1] else (1, 2, 2), np.float32), np.array([paths.index(p)])),
    )
    with pytest.raises(ValueError):
        read_xrif_sequence(paths)


def test_estimate_archive_shape_uses_largest_of_first_three_and_last(tmp_path, monkeypatch):
    paths = _touch_archives(tmp_path, 'dmtweeter', range(6))
    # partial archives at both ends of a recording gap, full ones after; archive 4 is never sampled
    frames = dict(zip(paths, [7, 2, 50, 50, 99, 30]))
    monkeypatch.setattr(dm_playback, 'xrif_header_shape', lambda p: (frames[p], (2, 2)))

    assert estimate_archive_shape(paths) == (50, (2, 2), paths[2])
    assert estimate_archive_shape(paths[:2]) == (7, (2, 2), paths[0])
    assert estimate_archive_shape(paths[1:2]) == (2, (2, 2), paths[1])

    frames[paths[5]] = 60
    assert estimate_archive_shape(paths) == (60, (2, 2), paths[5])


def test_estimate_archive_shape_rejects_mixed_shapes(tmp_path, monkeypatch):
    paths = _touch_archives(tmp_path, 'dmtweeter', range(4))
    monkeypatch.setattr(dm_playback, 'xrif_header_shape', lambda p: (5, (3, 3) if p == paths[-1] else (2, 2)))
    with pytest.raises(ValueError):
        estimate_archive_shape(paths)
