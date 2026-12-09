'''Prepare recorded woofer and tweeter commands for lockstep playback with the dmPlayback app.

Reads the ``.xrif`` archives saved by streamWriter for each DM, aligns them by
acquisition time, subtracts optional flats, and writes a multi-extension FITS
file with ``TWEETER`` and ``WOOFER`` cubes and a ``WINDEX`` row giving the
woofer frame to apply with each tweeter frame (the most recent woofer frame
acquired at or before it).
'''
import datetime
import logging
import pathlib
import typing

import numpy as np
import xconf
import fixr
from astropy.io import fits

from .commands import Command
from .utils import xfilename_to_utc_timestamp

log = logging.getLogger(__name__)

__all__ = [
    'expand_xrif_paths',
    'read_xrif_sequence',
    'align_to_tweeter',
    'make_playback_hdul',
    'XDmPlayback',
]


def _as_utc(dt: typing.Optional[datetime.datetime]) -> typing.Optional[datetime.datetime]:
    if dt is None or dt.tzinfo is not None:
        return dt
    return dt.replace(tzinfo=datetime.timezone.utc)


def _to_ns(dt: typing.Optional[datetime.datetime]) -> typing.Optional[int]:
    if dt is None:
        return None
    delta = dt - datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1000


def expand_xrif_paths(
    paths: typing.Sequence[str],
    start: typing.Optional[datetime.datetime] = None,
    end: typing.Optional[datetime.datetime] = None,
) -> list[pathlib.Path]:
    '''Expand files and directories into sorted ``.xrif`` paths, keeping only archives that can overlap ``[start, end]``.

    An archive's filename time is when it started, so the last archive started
    before ``start`` is kept too.
    '''
    files = []
    for p in map(pathlib.Path, paths):
        files.extend(sorted(p.glob('*.xrif')) if p.is_dir() else [p])
    files.sort(key=xfilename_to_utc_timestamp)
    started = [xfilename_to_utc_timestamp(f) for f in files]

    first = 0
    if start is not None:
        before = [i for i, t in enumerate(started) if t <= start]
        first = before[-1] if before else 0
    return [f for f, t in zip(files[first:], started[first:]) if end is None or t <= end]


def read_xrif_sequence(paths: typing.Sequence[pathlib.Path]) -> tuple[np.ndarray, np.ndarray]:
    '''Read frames and acquisition times in integer nanoseconds from xrif archives, sorted by time.

    Frames with a zero timestamp (unfilled slots in the last archive) are
    dropped, and archives whose frame and timestamp counts differ are skipped,
    as in ``magaox.quicklook.pack``.
    '''
    all_frames, all_times = [], []
    for path in paths:
        with open(path, 'rb') as fh:
            frames = fixr.XrifReader(fh).copy_data()
            # timing archive follows the images; rows are [cnt0, acqsec, acqnsec, wrtsec, wrtnsec]
            times = fixr.XrifReader(fh).copy_data().reshape((-1, 5))
        frames = frames.reshape((-1,) + frames.shape[2:])
        if frames.shape[0] != times.shape[0]:
            log.warning(f"Skipping {path}: {frames.shape[0]} frames but {times.shape[0]} timestamps")
            continue
        good = times[:, 1] != 0
        all_frames.append(frames[good])
        all_times.append(times[good, 1].astype(np.int64) * 1_000_000_000 + times[good, 2].astype(np.int64))

    if not all_frames:
        raise ValueError(f"No frames read from {list(paths)}")

    frames = np.concatenate(all_frames)
    times = np.concatenate(all_times)
    order = np.argsort(times, kind='stable')
    return frames[order], times[order]


def align_to_tweeter(
    tweeter_t: np.ndarray,
    woofer_t: np.ndarray,
    start_ns: typing.Optional[int] = None,
    end_ns: typing.Optional[int] = None,
) -> tuple[np.ndarray, slice, np.ndarray]:
    '''Select tweeter frames within the woofer recording and ``[start_ns, end_ns]``, and map each to a woofer frame.

    Returns ``(tweeter_idx, woofer_slice, windex)``: the selected tweeter
    frames, the woofer frames they use, and for each selected tweeter frame the
    index into the sliced woofer frames of the most recent woofer frame acquired
    at or before it.
    '''
    lo, hi = woofer_t[0], woofer_t[-1]
    if start_ns is not None:
        lo = max(lo, start_ns)
    if end_ns is not None:
        hi = min(hi, end_ns)

    tweeter_idx = np.flatnonzero((tweeter_t >= lo) & (tweeter_t <= hi))
    if tweeter_idx.size == 0:
        raise ValueError("No tweeter frames fall within the woofer recording and the requested time window")

    windex = np.searchsorted(woofer_t, tweeter_t[tweeter_idx], side='right') - 1
    woofer_slice = slice(int(windex[0]), int(windex[-1]) + 1)
    return tweeter_idx, woofer_slice, (windex - windex[0]).astype(np.int32)


def _subtract_flat(frames: np.ndarray, flat_path: typing.Optional[str]) -> np.ndarray:
    frames = frames.astype(np.float32)
    if flat_path is None:
        return frames
    flat = np.asarray(fits.getdata(flat_path), dtype=np.float32)
    if flat.shape != frames.shape[1:]:
        raise ValueError(f"Flat {flat_path} has shape {flat.shape}, but frames are {frames.shape[1:]}")
    return frames - flat


def _rate(t: np.ndarray) -> float:
    return float(1e9 / np.median(np.diff(t))) if t.size > 1 else 0.0


def make_playback_hdul(
    tweeter: np.ndarray,
    tweeter_t: np.ndarray,
    woofer: np.ndarray,
    woofer_t: np.ndarray,
    tweeter_flat: typing.Optional[str] = None,
    woofer_flat: typing.Optional[str] = None,
    start_ns: typing.Optional[int] = None,
    end_ns: typing.Optional[int] = None,
) -> fits.HDUList:
    '''Align, subtract flats, and build the playback HDU list for dmPlayback.'''
    tweeter_idx, woofer_slice, windex = align_to_tweeter(tweeter_t, woofer_t, start_ns, end_ns)
    tweeter_t, woofer_t = tweeter_t[tweeter_idx], woofer_t[woofer_slice]

    primary = fits.PrimaryHDU()
    hdr = primary.header
    hdr['NTWEETER'] = (len(tweeter_idx), 'tweeter frames, one per trigger')
    hdr['NWOOFER'] = (len(woofer_t), 'woofer frames')
    hdr['TWRATE'] = (_rate(tweeter_t), '[Hz] median recorded tweeter rate')
    hdr['WFRATE'] = (_rate(woofer_t), '[Hz] median recorded woofer rate')
    hdr['TSTART'] = (int(tweeter_t[0]), '[ns] first tweeter acquisition time, Unix epoch')
    hdr['TEND'] = (int(tweeter_t[-1]), '[ns] last tweeter acquisition time, Unix epoch')
    hdr['TWFLAT'] = (str(tweeter_flat or ''), 'flat subtracted from tweeter frames')
    hdr['WFFLAT'] = (str(woofer_flat or ''), 'flat subtracted from woofer frames')

    return fits.HDUList([
        primary,
        fits.ImageHDU(_subtract_flat(tweeter[tweeter_idx], tweeter_flat), name='TWEETER'),
        fits.ImageHDU(_subtract_flat(woofer[woofer_slice], woofer_flat), name='WOOFER'),
        # stored 2-D because mxlib's fitsFile reads images, not vectors
        fits.ImageHDU(windex[np.newaxis, :], name='WINDEX'),
    ])


@xconf.config
class XDmPlayback(Command):
    '''Prepare recorded woofer and tweeter commands for lockstep playback with dmPlayback'''
    tweeter: list[str] = xconf.field(help="Tweeter .xrif files or directories of them")
    woofer: list[str] = xconf.field(help="Woofer .xrif files or directories of them")
    output: str = xconf.field(default="dmplayback.fits", help="Playback FITS file to write")
    tweeter_flat: typing.Optional[str] = xconf.field(default=None, help="FITS flat to subtract from every tweeter frame")
    woofer_flat: typing.Optional[str] = xconf.field(default=None, help="FITS flat to subtract from every woofer frame")
    utc_start: typing.Optional[datetime.datetime] = xconf.field(default=None, help="ISO UTC start of the span to play")
    utc_end: typing.Optional[datetime.datetime] = xconf.field(default=None, help="ISO UTC end of the span to play")
    overwrite: bool = xconf.field(default=False, help="Overwrite an existing output file")

    def main(self):
        start, end = _as_utc(self.utc_start), _as_utc(self.utc_end)

        tweeter, tweeter_t = read_xrif_sequence(expand_xrif_paths(self.tweeter, start, end))
        woofer, woofer_t = read_xrif_sequence(expand_xrif_paths(self.woofer, start, end))

        hdul = make_playback_hdul(
            tweeter, tweeter_t, woofer, woofer_t,
            self.tweeter_flat, self.woofer_flat, _to_ns(start), _to_ns(end),
        )
        hdul.writeto(self.output, overwrite=self.overwrite)

        hdr = hdul[0].header
        print(
            f"Wrote {self.output}: {hdr['NTWEETER']} tweeter frames at {hdr['TWRATE']:.1f} Hz, "
            f"{hdr['NWOOFER']} woofer frames at {hdr['WFRATE']:.1f} Hz"
        )
