'''Prepare recorded woofer and tweeter commands for lockstep playback with the dmPlayback app.

Reads the ``.xrif`` archives saved by streamWriter for each DM, aligns them by
acquisition time, subtracts optional flats, and writes a multi-extension FITS
file with ``TWEETER`` and ``WOOFER`` cubes and a ``WINDEX`` row giving the
woofer frame to apply with each tweeter frame (the most recent woofer frame
acquired at or before it).
'''
import bisect
import collections
import concurrent.futures
import ctypes
import datetime
import logging
import os
import pathlib
import time
import typing

import numpy as np
import xconf
import fixr
from astropy.io import fits

from .commands import Command
from .utils import parse_iso_datetime_as_utc, xfilename_to_utc_timestamp

log = logging.getLogger(__name__)

__all__ = [
    'expand_xrif_paths',
    'xrif_header_shape',
    'estimate_archive_shape',
    'limit_to_budget',
    'read_xrif_sequence',
    'align_to_tweeter',
    'make_playback_hdul',
    'XDmPlayback',
]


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
    '''Expand files and directories (searched recursively) into time-sorted ``.xrif`` paths, keeping only
    archives that can overlap ``[start, end]``.

    An archive's filename time is when it started, so the last archive started
    before ``start`` is kept too.
    '''
    files = []
    for p in map(pathlib.Path, paths):
        files.extend(p.rglob('*.xrif') if p.is_dir() else [p])
    files.sort(key=xfilename_to_utc_timestamp)
    started = [xfilename_to_utc_timestamp(f) for f in files]

    first = 0
    if start is not None:
        before = [i for i, t in enumerate(started) if t <= start]
        first = before[-1] if before else 0
    return [f for f, t in zip(files[first:], started[first:]) if end is None or t <= end]


def xrif_header_shape(path: pathlib.Path) -> tuple[int, tuple[int, int]]:
    '''Read the frame count and ``(height, width)`` of an xrif archive from its header, without decoding it.'''
    xr = fixr.xrif
    reader = xr.xrif_t()
    xr.xrif_new(reader)
    try:
        with open(path, 'rb') as fh:
            buf = fh.read(xr.XRIF_HEADER_SIZE)
        if xr.xrif_read_header(reader, ctypes.c_uint32(), buf) != xr.XRIF_NOERROR:
            raise ValueError(f"Could not read the xrif header of {path}")
        c = reader.contents
        return int(c.frames) * int(c.depth), (int(c.height), int(c.width))
    finally:
        xr.xrif_delete(reader)


def estimate_archive_shape(paths: typing.Sequence[pathlib.Path]) -> tuple[int, tuple[int, int], pathlib.Path]:
    '''Estimate the frames per archive and ``(height, width)`` from the headers of archives 0, 1, 2 and -1.

    The first archives are often partial (the end of a recording, or the one
    started before the time window and then the start of the next), so the
    largest frame count among them is used.  Returns the archive it came from too.
    '''
    samples = [paths[i] for i in sorted({i % len(paths) for i in (0, 1, 2, -1) if -len(paths) <= i < len(paths)})]
    headers = [(xrif_header_shape(p), p) for p in samples]
    shapes = {shape for (_, shape), _ in headers}
    if len(shapes) > 1:
        raise ValueError(f"Archives have different frame shapes {shapes}: {samples}")
    (frames, shape), path = max(headers, key=lambda h: h[0][0])
    return frames, shape, path


def limit_to_budget(
    tweeter_files: typing.Sequence[pathlib.Path],
    woofer_files: typing.Sequence[pathlib.Path],
    tweeter_file_bytes: int,
    woofer_file_bytes: int,
    max_bytes: float,
) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    '''Keep the earliest tweeter files, and the woofer files covering them, whose estimated output fits ``max_bytes``.

    Woofer files are needed up to the start of the first unused tweeter file.
    '''
    tweeter_starts = [xfilename_to_utc_timestamp(f) for f in tweeter_files]
    woofer_starts = [xfilename_to_utc_timestamp(f) for f in woofer_files]

    best = None
    for k in range(1, len(tweeter_files) + 1):
        n_woofer = len(woofer_files) if k == len(tweeter_files) else bisect.bisect_left(woofer_starts, tweeter_starts[k])
        if k * tweeter_file_bytes + n_woofer * woofer_file_bytes > max_bytes:
            break
        best = (k, n_woofer)

    if best is None:
        raise ValueError(
            f"One tweeter archive and its woofer archives need more than {max_bytes / 1e9:.2f} GB; raise output_max_size_gb"
        )
    return list(tweeter_files[:best[0]]), list(woofer_files[:best[1]])


def _decode_xrif(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    '''Decode one archive to float32 frames and acquisition times in ns, dropping zero-timestamp frames.'''
    with open(path, 'rb') as fh:
        frames = fixr.XrifReader(fh).array
        # timing archive follows the images; rows are [cnt0, acqsec, acqnsec, wrtsec, wrtnsec]
        times = fixr.XrifReader(fh).array.reshape((-1, 5))
    frames = frames.reshape((-1,) + frames.shape[2:])
    if frames.shape[0] != times.shape[0]:
        log.warning(f"Skipping {path}: {frames.shape[0]} frames but {times.shape[0]} timestamps")
        return np.empty((0,) + frames.shape[1:], np.float32), np.empty(0, np.int64)
    good = times[:, 1] != 0
    acq = times[good, 1].astype(np.int64) * 1_000_000_000 + times[good, 2].astype(np.int64)
    return frames[good].astype(np.float32), acq


def read_xrif_sequence(
    paths: typing.Sequence[pathlib.Path],
    max_workers: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    '''Decode xrif archives in parallel into one float32 cube and acquisition times in ns, sorted by time.

    The output is preallocated from the archive headers (see
    `estimate_archive_shape`), and at most
    ``2 * workers`` decoded archives are held at once, so peak memory stays
    close to the output size.  Frames with a zero timestamp (unfilled slots in
    the last archive) are dropped, and archives whose frame and timestamp
    counts differ are skipped, as in ``magaox.quicklook.pack``.
    '''
    if not paths:
        raise ValueError("No xrif files to read")

    per_file, shape, example = estimate_archive_shape(paths)
    frames = np.empty((per_file * len(paths),) + shape, np.float32)
    times = np.empty(frames.shape[0], np.int64)
    workers = max(1, min(max_workers, len(os.sched_getaffinity(0)), len(paths)))
    device = paths[0].name.rsplit('_', 1)[0]
    log.info(f"Decoding {len(paths)} {device} archives ({frames.nbytes / 1e9:.2f} GB) with {workers} workers")

    n = 0
    t0 = time.monotonic()
    remaining = iter(paths)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        pending = collections.deque()

        def submit_next():
            nxt = next(remaining, None)
            if nxt is not None:
                pending.append((nxt, pool.submit(_decode_xrif, nxt)))

        for _ in range(2 * workers):
            submit_next()

        done = 0
        while pending:
            path, future = pending.popleft()
            new_frames, new_times = future.result()
            submit_next()

            if new_frames.shape[1:] != shape:
                raise ValueError(f"{path} has frames of shape {new_frames.shape[1:]}, expected {shape}")
            if n + len(new_frames) > len(frames):
                log.warning(f"{path} has more frames than {example}; growing the output buffer")
                frames = np.concatenate([frames[:n], np.empty_like(frames)])
                times = np.concatenate([times[:n], np.empty_like(times)])
            frames[n:n + len(new_frames)] = new_frames
            times[n:n + len(new_times)] = new_times
            n += len(new_frames)
            done += 1
            log.debug(f"Decoded {done}/{len(paths)} {path.name}: {len(new_frames)} frames ({time.monotonic() - t0:.1f} s)")

    if n == 0:
        raise ValueError(f"No frames read from {list(paths)}")
    frames, times = frames[:n], times[:n]
    log.info(f"Decoded {n} {device} frames from {len(paths)} archives in {time.monotonic() - t0:.1f} s")

    if np.any(np.diff(times) < 0):
        order = np.argsort(times, kind='stable')
        frames, times = frames[order], times[order]
    return frames, times


def align_to_tweeter(
    tweeter_t: np.ndarray,
    woofer_t: np.ndarray,
    start_ns: typing.Optional[int] = None,
    end_ns: typing.Optional[int] = None,
) -> tuple[slice, slice, np.ndarray]:
    '''Select time-sorted tweeter frames within the woofer recording and ``[start_ns, end_ns]``, and map each to a
    woofer frame.

    Returns ``(tweeter_slice, woofer_slice, windex)``: the selected tweeter
    frames, the woofer frames they use, and for each selected tweeter frame the
    index into the sliced woofer frames of the most recent woofer frame acquired
    at or before it.  Slices rather than index arrays avoid copying large cubes.
    '''
    lo, hi = woofer_t[0], woofer_t[-1]
    if start_ns is not None:
        lo = max(lo, start_ns)
    if end_ns is not None:
        hi = min(hi, end_ns)

    tweeter_slice = slice(int(np.searchsorted(tweeter_t, lo, side='left')),
                          int(np.searchsorted(tweeter_t, hi, side='right')))
    if tweeter_slice.stop <= tweeter_slice.start:
        raise ValueError("No tweeter frames fall within the woofer recording and the requested time window")

    windex = np.searchsorted(woofer_t, tweeter_t[tweeter_slice], side='right') - 1
    woofer_slice = slice(int(windex[0]), int(windex[-1]) + 1)
    return tweeter_slice, woofer_slice, (windex - windex[0]).astype(np.int32)


def _subtract_flat(frames: np.ndarray, flat_path: typing.Optional[str]) -> np.ndarray:
    '''Convert to float32 and subtract a flat, in place if the frames are already float32, to avoid copying.'''
    frames = np.asarray(frames, dtype=np.float32)
    if flat_path is None:
        return frames
    flat = np.asarray(fits.getdata(flat_path), dtype=np.float32)
    if flat.shape != frames.shape[1:]:
        raise ValueError(f"Flat {flat_path} has shape {flat.shape}, but frames are {frames.shape[1:]}")
    frames -= flat
    return frames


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
    '''Align, subtract flats, and build the playback HDU list for dmPlayback.

    Times must be sorted.  float32 frames are modified in place by the flat subtraction.
    '''
    tweeter_slice, woofer_slice, windex = align_to_tweeter(tweeter_t, woofer_t, start_ns, end_ns)
    tweeter_t, woofer_t = tweeter_t[tweeter_slice], woofer_t[woofer_slice]

    primary = fits.PrimaryHDU()
    hdr = primary.header
    hdr['NTWEETER'] = (len(tweeter_t), 'tweeter frames, one per trigger')
    hdr['NWOOFER'] = (len(woofer_t), 'woofer frames')
    hdr['TWRATE'] = (_rate(tweeter_t), '[Hz] median recorded tweeter rate')
    hdr['WFRATE'] = (_rate(woofer_t), '[Hz] median recorded woofer rate')
    hdr['TSTART'] = (int(tweeter_t[0]), '[ns] first tweeter acquisition time, Unix epoch')
    hdr['TEND'] = (int(tweeter_t[-1]), '[ns] last tweeter acquisition time, Unix epoch')
    hdr['TWFLAT'] = (str(tweeter_flat or ''), 'flat subtracted from tweeter frames')
    hdr['WFFLAT'] = (str(woofer_flat or ''), 'flat subtracted from woofer frames')

    return fits.HDUList([
        primary,
        fits.ImageHDU(_subtract_flat(tweeter[tweeter_slice], tweeter_flat), name='TWEETER'),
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
    utc_start: typing.Optional[str] = xconf.field(default=None, help="ISO UTC start of the span to play")
    utc_end: typing.Optional[str] = xconf.field(default=None, help="ISO UTC end of the span to play")
    overwrite: bool = xconf.field(default=False, help="Overwrite an existing output file")
    output_max_size_gb: float = xconf.field(
        default=8.0, help="Maximum estimated size of the decoded frames; later archives beyond it are not read"
    )
    max_workers: int = xconf.field(
        default=16, help="Maximum parallel decoding threads, further limited by the CPUs available to this process"
    )

    def main(self):
        start, end = (parse_iso_datetime_as_utc(t) if t else None for t in (self.utc_start, self.utc_end))
        tweeter_files = expand_xrif_paths(self.tweeter, start, end)
        woofer_files = expand_xrif_paths(self.woofer, start, end)
        if not tweeter_files or not woofer_files:
            raise ValueError(f"Found {len(tweeter_files)} tweeter and {len(woofer_files)} woofer xrif files in range")

        sizes = []
        for files in (tweeter_files, woofer_files):
            frames, (height, width), example = estimate_archive_shape(files)
            sizes.append(frames * height * width * np.dtype(np.float32).itemsize)
            log.info(f"Estimating {sizes[-1] / 1e6:.1f} MB per archive from {example} ({frames} x {height} x {width})")

        used_t, used_w = limit_to_budget(tweeter_files, woofer_files, *sizes, self.output_max_size_gb * 1e9)
        if len(used_t) < len(tweeter_files):
            log.warning(
                f"Using {len(used_t)} of {len(tweeter_files)} tweeter and {len(used_w)} of {len(woofer_files)} woofer "
                f"archives (estimated {(len(used_t) * sizes[0] + len(used_w) * sizes[1]) / 1e9:.2f} GB). "
                f"{len(tweeter_files) - len(used_t)} tweeter archives from {tweeter_files[len(used_t)].name} onward were not used; "
                f"raise output_max_size_gb (now {self.output_max_size_gb}) or narrow utc_start/utc_end to include them."
            )

        tweeter, tweeter_t = read_xrif_sequence(used_t, self.max_workers)
        woofer, woofer_t = read_xrif_sequence(used_w, self.max_workers)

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
