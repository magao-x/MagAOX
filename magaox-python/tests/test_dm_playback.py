import datetime

import numpy as np
import pytest
from astropy.io import fits

from magaox.dm_playback import align_to_tweeter, expand_xrif_paths, make_playback_hdul

MS = 1_000_000


def test_align_holds_most_recent_woofer_frame():
    woofer_t = np.array([0, 4, 8, 12]) * MS
    tweeter_t = np.arange(-2, 15) * MS
    tweeter_idx, woofer_slice, windex = align_to_tweeter(tweeter_t, woofer_t)

    # tweeter frames before the first or after the last woofer frame are dropped
    assert tweeter_t[tweeter_idx][0] == 0
    assert tweeter_t[tweeter_idx][-1] == 12 * MS
    assert woofer_slice == slice(0, 4)
    # a tweeter frame acquired at the same time as a woofer frame uses it
    assert list(windex) == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3]
    assert windex.dtype == np.int32


def test_align_window_trims_woofer_frames():
    woofer_t = np.array([0, 4, 8, 12]) * MS
    tweeter_t = np.arange(0, 13) * MS
    tweeter_idx, woofer_slice, windex = align_to_tweeter(tweeter_t, woofer_t, start_ns=5 * MS, end_ns=9 * MS)

    assert list(tweeter_t[tweeter_idx] // MS) == [5, 6, 7, 8, 9]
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
    for n in names:
        (tmp_path / n).touch()
    utc = datetime.timezone.utc
    paths = expand_xrif_paths(
        [str(tmp_path)],
        start=datetime.datetime(2026, 12, 8, 12, 1, 30, tzinfo=utc),
        end=datetime.datetime(2026, 12, 8, 12, 3, 0, tzinfo=utc),
    )
    assert [p.name for p in paths] == names[1:4]
