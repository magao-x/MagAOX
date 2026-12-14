"""Pack the XRIF archives each stream wrote during an observation into uniformly chunked Zarr arrays"""
import collections
import logging
import time
from concurrent import futures

import fixr
import numcodecs.blosc
import numpy as np
import xconf
import zarr

from .core import PathRewriteConfig


log = logging.getLogger(__name__)

CHUNK_DEFAULT_MB = 1000
TIMES_WIDTH = 5  # timing rows are [frame_num, acqsec, acqnsec, wrtsec, wrtnsec]
DEFAULT_STREAMS = [
    'camsci1',
    'camsci2',
    'camwfs',
    'camllowfs',
    'camflowfs',
    'camlowfs',
    'camacq',
    'camtip',
    'dm00disp',
    'dm01disp',
    'dm02disp',
]

@xconf.config
class StreamConfig:
    name: str = xconf.field(help="Name of the stream (the archive filename prefix)")
    chunk_size_mb: int = xconf.field(
        default=CHUNK_DEFAULT_MB, help="Uncompressed size of each Zarr chunk of frames, in MiB"
    )


def to_ns(dt) -> int:
    """Nanoseconds since the epoch for a timezone-aware datetime"""
    return (int(dt.timestamp()) * 1_000_000_000) + dt.microsecond * 1000


def local_path(row, path_rewrites: list[PathRewriteConfig]) -> str:
    """Path to read an inventoried file from on this host"""
    path = row["origin_path"]
    for rw in path_rewrites:
        path = rw.rewrite(row["origin_host"], path)
    return path


def read_header(path) -> tuple[tuple[int, int], np.dtype]:
    """Frame (height, width) and dtype of an XRIF archive, from its header alone"""
    with open(path, "rb") as fh:
        xr = fixr.XrifReader(fh).read_header()
    return (xr.depth * xr.height, xr.width), xr.dtype


def read_archive(path, begin_ns: int, end_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """Frames and timing rows of a streamWriter archive acquired within [begin_ns, end_ns]"""
    with open(path, "rb") as fh:
        # the timing archive follows the image archive in the same file
        frames = fixr.XrifReader.read(fh).array
        times = fixr.XrifReader.read(fh).array

    frames = frames.reshape((-1,) + frames.shape[2:])
    times = times.reshape((-1, TIMES_WIDTH))
    if frames.shape[0] != times.shape[0]:
        log.warning(f"Skipping {path}: {frames.shape[0]} frames but {times.shape[0]} timestamps")
        return frames[:0], times[:0]

    acq_ns = times[:, 1].astype(np.int64) * 1_000_000_000 + times[:, 2].astype(np.int64)
    # zero acquisition seconds marks an empty slot
    if np.any(times[:, 1] == 0):
        log.warning(f"Dropping {np.count_nonzero(times[:, 1] == 0)} frames with no timestamp from {path}")

    keep = (times[:, 1] != 0) & (acq_ns >= begin_ns) & (acq_ns <= end_ns)
    return frames[keep], times[keep]


def ordered_map(pool: futures.Executor, fn, items, window: int):
    """Like ``pool.map``, but with at most ``window`` results pending, so decoded data can't pile up in memory"""
    pending = collections.deque()
    for item in items:
        pending.append(pool.submit(fn, item))
        if len(pending) >= window:
            yield pending.popleft().result()

    while pending:
        yield pending.popleft().result()


def repack_xrif_stream(
    stream: StreamConfig,
    stream_root: zarr.Group,
    cur,
    path_rewrites: list[PathRewriteConfig],
    begin,
    end,
    pool: futures.ThreadPoolExecutor,
    parallel_jobs: int,
) -> tuple[list[str], int, int]:
    """Write the frames a stream acquired in [begin, end] to ``frames`` and ``times`` arrays under ``stream_root/<name>``

    Archives hold anywhere from one frame up to the writer's chunk length (they are cut short by timeouts and by
    starting or stopping mid-buffer), so frames are re-chunked into whole chunks of ``stream.chunk_size_mb``. Only
    archives with the most common frame shape and dtype are kept. Returns the archives packed, their total size,
    and the stored size of the arrays.
    """
    # archives are named <stream>_<23-digit UTC timestamp of the first frame>.xrif
    cur.execute(
        r"""
        SELECT origin_host, origin_path, size_bytes
        FROM file_origins
        WHERE origin_path ~ %(pattern)s
          AND creation_time <= %(end)s
          AND modification_time >= %(begin)s
        ORDER BY creation_time
        """,
        dict(pattern=f"/{stream.name}_[0-9]{{23}}\\.xrif$", begin=begin, end=end),
    )
    rows = cur.fetchall()
    if not rows:
        log.debug(f"No {stream.name} XRIF archives found to process")
        return [], 0, 0

    paths = [local_path(r, path_rewrites) for r in rows]
    sizes = [r["size_bytes"] for r in rows]

    # keep one shape and dtype per array (e.g. drop archives from a brief ROI change)
    headers = list(pool.map(read_header, paths))
    census = collections.Counter(headers)
    (frame_shape, dtype), _ = census.most_common(1)[0]
    if len(census) > 1:
        log.warning(f"{stream.name} archives have {dict(census)}, keeping only {frame_shape} {dtype}")

    keep = [h == (frame_shape, dtype) for h in headers]
    paths = [p for p, k in zip(paths, keep) if k]
    orig_bytes = sum(s for s, k in zip(sizes, keep) if k)
    log.info(f"Loading {len(paths)} {stream.name} archives, total compressed size {orig_bytes / 2**20:1.1f} MiB")

    frame_bytes = np.prod(frame_shape) * dtype.itemsize
    chunk_frames = max(1, int(stream.chunk_size_mb * 2**20 // frame_bytes))
    group = stream_root.require_group(stream.name)
    compressor = zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")
    frames_arr = group.create_array(
        "frames", shape=(0,) + frame_shape, chunks=(chunk_frames,) + frame_shape, dtype=dtype, compressors=compressor
    )
    times_arr = group.create_array(
        "times", shape=(0, TIMES_WIDTH), chunks=(chunk_frames, TIMES_WIDTH), dtype=np.uint64
    )

    # accumulate decoded archives and append only whole chunks, so each chunk is compressed and written once
    start = time.perf_counter()
    begin_ns, end_ns = to_ns(begin), to_ns(end)
    buf_frames, buf_times, n_buf = [], [], 0

    def flush(n):
        nonlocal buf_frames, buf_times, n_buf
        f, t = np.concatenate(buf_frames), np.concatenate(buf_times)
        frames_arr.append(f[:n])
        times_arr.append(t[:n])
        buf_frames, buf_times, n_buf = [f[n:]], [t[n:]], len(f) - n

    decode = lambda p: read_archive(p, begin_ns, end_ns)
    # zarr compresses from worker threads, where blosc is single-threaded unless told otherwise
    use_threads, numcodecs.blosc.use_threads = numcodecs.blosc.use_threads, True
    try:
        for f, t in ordered_map(pool, decode, paths, window=2 * parallel_jobs):
            buf_frames.append(f)
            buf_times.append(t)
            n_buf += len(f)
            if n_buf >= chunk_frames:
                flush(n_buf - n_buf % chunk_frames)

        if n_buf:
            flush(n_buf)
    finally:
        numcodecs.blosc.use_threads = use_threads

    log.info(f"Compressed and wrote {frames_arr.shape[0]} frames and times in {time.perf_counter() - start:1.1f} sec")
    final_bytes = frames_arr.nbytes_stored() + times_arr.nbytes_stored()
    return paths, orig_bytes, final_bytes


def pack_one_obs(
    span,
    streams: list[StreamConfig],
    root: zarr.Group,
    conn,
    path_rewrites: list[PathRewriteConfig],
    pool: futures.ThreadPoolExecutor,
    parallel_jobs: int,
):
    """Pack each of ``streams`` written during ``span`` into ``root/stream/<name>``"""
    cur = conn.cursor()
    paths_packed = []
    orig_total_bytes, final_total_bytes = 0, 0

    stream_root = root.require_group('stream')
    for stream in streams:
        log.info(f"Checking for {stream.name}...")
        paths, orig_bytes, final_bytes = repack_xrif_stream(
            stream, stream_root, cur, path_rewrites, span.begin, span.end, pool, parallel_jobs
        )
        paths_packed.extend(paths)
        orig_total_bytes += orig_bytes
        final_total_bytes += final_bytes
        if final_bytes > 0:
            log.debug(
                f"Packed {len(paths)} files, compressed {orig_bytes/2**20:1.1f} MiB -> {final_bytes/2**20:1.1f} MiB ({orig_bytes / final_bytes:1.2f})"
            )
    return paths_packed, orig_total_bytes, final_total_bytes
