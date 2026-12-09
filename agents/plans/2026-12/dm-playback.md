# Task Description

Play back recorded woofer (`dmwoofer`, saved at 250 Hz) and tweeter (`dmtweeter`, saved at 2-3.6 kHz) command sequences on the two DMs in lockstep, through spare dmcomb channels.

# Agent Findings and Plan

*Status (2026-12-08): implemented on `jlong/dm-playback`.*

## Findings

- Each DM has its own cacao `DMcomb` process, which sums `dmNNdispMM` and updates when the sum of the channel `cnt0` counters changes.  Nothing in cacao/milk locks two DMs together, so lockstep must come from the writer.
- Existing writers considered:
  - `t2wOffloader` is the closest template.  It is triggered by `dev::shmimMonitor` and writes two streams in one `processImage`.
  - `dmSpeckle` `arbcube` plays one cube on one channel, and runs are started over INDI.
  - milk `creaimstream` writes frame 0 as soon as it starts.  Two instances can't be started on the same trigger, and an unattached output name creates a new stream that clobbers the channel.
  - `xrif2shmim` creates and destroys its own 3D stream.
  - `dmSyncopation` serves one DM per instance and is built for sub-frame production scheduling.
- mxlib `fitsFile` opens files with cfitsio `fits_open_file`, so the extended filename syntax `file.fits[EXTNAME]` selects an extension.  No new FITS helper is needed.
- xrif archives written by `streamWriter` hold the image cube, followed by a timing cube whose rows are `[cnt0, acqsec, acqnsec, wrtsec, wrtnsec]` (see `magaox-python/magaox/quicklook/pack.py`).  `fixr.XrifReader` reads each in turn from one file handle.

## Design

### Offline preparation (`xdmplayback`, magaox-python)

- Inputs:
  - tweeter and woofer `.xrif` file lists, or directories;
  - an optional FITS flat for each DM;
  - an optional UTC start/end window.
- Uses acquisition times for alignment, and drops frames whose timestamp is zero, as `pack.py` does.
- Restricts the tweeter timeline to `[first woofer time, last woofer time]` and the optional window.
- `WINDEX[i]` is the most recent woofer frame acquired at or before tweeter frame i (zero-order hold).
- Subtracts each flat, if given, from every frame of that DM.
- Writes a multi-extension FITS file:

| HDU | Name | Content |
| --- | --- | --- |
| 0 | primary | no data; provenance cards (frame counts, rates, time span, flat file names) |
| 1 | `TWEETER` | float32 cube (N_t, H, W) |
| 2 | `WOOFER` | float32 cube (N_w, H, W), native rate |
| 3 | `WINDEX` | int32 (1, N_t), woofer plane for each tweeter plane |

  `WINDEX` is stored 2-D because mxlib `fitsFile::naxes` returns -1 for missing axes.
- Woofer frames are kept at their native rate, rather than upsampled to the tweeter rate, which keeps the file and the app's memory small.
- Memory and speed (added after review):
  - `total_time_sec` (default 300 s) limits the span of recorded time played, from `utc_start` or the first tweeter archive, ending at `utc_end` if that is sooner.  Archives are selected for that window; a warning reports later tweeter archives left out.  This replaced an earlier `output_max_size_gb` limit, as a limit on the recorded span is easier to choose.
  - Archives are decoded by a `ThreadPoolExecutor` (the xrif ctypes calls release the GIL) with `min(max_workers, CPUs in the process affinity mask)` workers; `max_workers` defaults to 16.  CPU affinity is used rather than the CPU count because many RTC cores are reserved.
  - Decoded archives are copied into one float32 cube, preallocated exactly from every selected archive's 48-byte header (`streamWriter` writes each archive's real frame count, which varies: partial first archives, and lengths alternating when `writer.maxChunkTime` cuts a write chunk short), with at most `2 * workers` archives decoded ahead.  Peak memory is the output size plus those archives.  Selection uses slices and flats are subtracted in place, so the cube is not copied again.
  - Progress bars (tqdm) count the seconds of the window read, for the tweeter and then the woofer.  With `-v` a log line per archive gives its frame count and the seconds of data read so far.  Log records go through tqdm, with the coloredlogs handler filters copied so its `hostname` field still resolves.

### Playback app (`dmPlayback`, RTC)

- `MagAOXApp<true>` plus `dev::shmimMonitor` on the trigger stream (default `camwfs`), header-only as in `t2wOffloader`.
- Config:
  - `playback.file`
  - `playback.loop` (default false)
  - `tweeter.channel` and `woofer.channel`, both required (no default, because which channels are free is an instrument decision)
  - shmimMonitor settings
- On each trigger while playing:
  - copy tweeter plane i into the tweeter channel (`streamCopy`, then `post()`, which increments `cnt0` and posts semaphores);
  - write woofer plane `WINDEX[i]` only when it changes, so the woofer channel updates at its recorded rate;
  - at the end, either wrap (`loop`) or stop.
- Start: the `play` toggle opens both channels and checks their sizes against the cubes.  The first frames are written on the next trigger, so both DMs start on the same trigger.
- Stop (the toggle, end of file, or shutdown) zeroes both channels.
- All playback state is guarded by one mutex, which is uncontended during playback (INDI callbacks only take it on start/stop/load).
- INDI:
  - `play` toggle;
  - `loop` toggle;
  - `file` text, reloaded on change while stopped;
  - `frame` read-only numbers `current` and `total`.

## Scope and Caveats

- Playback rate is the trigger rate.  Recordings should be played with the camera at the recorded loop rate.
- Another `camwfs` reader is a measurable change (AGENTS.md section 28).  Give the app a cpuset with no equal- or lower-priority SCHED_FIFO thread, and measure.
- Placement: `spare28` (CPU 28), per `agents/plans/2026-10/rtc-cpuset-restructuring.md`.  L3 domain 24-31 holds recorders and reserves; the camera is in 32-39 and acquWFS/MVM in 40-47.  `spare26` is counterOffload's, `spare27` is the ad-hoc test set, `spare30` neighbours `camwfs_sw`; `spare42`/`spare46` are in the MVM domain.  dmPlayback waits on the semaphore without reading pixels, so expect ~1-2 us on `delta_aw` (vs 8-10 us for pixel readers).  On exao2 `semreaders.py camwfs` showed sem5 held by dmTemporalResponse, so dmPlayback will likely get sem3.
- If the recorded streams are combined DM outputs (`dmNNdisp`), they include every channel.  Pass the flats, and zero or leave idle any other channels during playback.
- The woofer and tweeter have different response times after dmcomb.  Compensation, if wanted, is an offline shift of `WINDEX` (or of the tweeter timeline) by the delay measured with `dmTemporalResponse`.

## Tests

- C++ (`apps/dmPlayback/tests/dmPlayback_test.cpp`, streams in a private `MILK_SHM_DIR`):
  - loading a playback file, with mismatched-length and out-of-range `WINDEX` rejected;
  - per-trigger writes: tweeter `cnt0` advances every trigger, woofer only when `WINDEX` changes, with the right pixels;
  - end of file: stops and zeroes, or wraps when looping;
  - start rejects channels whose size does not match.
- Python: alignment and zero-order hold, windowing, and flat subtraction on synthetic timestamps.

## Implementation Log

- 2026-12-08: plan written; app, tool and tests implemented.
  - On the exao0 testbed (gcc-toolset-14): `dmPlayback` builds without warnings, and `dmPlayback_test` passes (157 assertions in 3 test cases).  `pytest magaox-python/tests/test_dm_playback.py` passes (6 tests).
  - Round trip: a file written by `make_playback_hdul` and read with the same mxlib calls as `loadPlayback` gives rows = NAXIS1 = shmim width, the expected pixel orientation, and the expected `WINDEX`.
  - `clang-format` is not installed on exao0, so it has not been run.
  - Not yet run against live dmcomb channels or a real trigger stream.
- 2026-12-08: `xdmplayback` review fixes: size limit, threaded decoding into a preallocated cube, progress logging, recursive directory search, and `utc_start`/`utc_end` taken as strings (xconf cannot convert `Optional[datetime]` from the command line).  9 pytest tests pass.  On exao0, a run on 97 `camham` archives with `output_max_size_gb=0.4` read 5 archives and warned about the other 92, and threaded decoding matched direct `fixr` decoding exactly.
- 2026-12-08: the per-archive size is now estimated from archives 0, 1, 2 and -1, using the largest frame count, because the leading archives are often partial.  On the `camham` test set the first archive has 1 frame and the last has 6.  11 pytest tests pass.
- 2026-12-08: replaced `output_max_size_gb` and the sampled archive-size estimate with `total_time_sec` (default 900 s) and exact preallocation from every selected header; added tqdm progress bars.  A run with `output_max_size_gb=1` that wrote 6.9 GB had used the version before the 0/1/2/-1 estimate; a header check over 97 `camham` archives found header frame counts and shapes exact.  9 pytest tests pass.
- 2026-12-08: lowered the `total_time_sec` default to 300 s.  At 2 kHz on a 50x50 tweeter that holds about 6 GB of tweeter frames (about 11 GB at 3.6 kHz); 900 s would have been about 18 GB.
