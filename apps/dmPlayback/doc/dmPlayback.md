# dmPlayback

## Purpose

Plays recorded woofer and tweeter command sequences on the two DMs in lockstep. Each frame of a trigger stream
(normally `camwfs`) writes the next tweeter frame to one dmcomb channel. In the same handler it writes the matching
woofer frame to a woofer dmcomb channel, whenever that frame changes. Both channels start on the same trigger and
cannot drift apart.

The design record is in [`agents/plans/2026-12/dm-playback.md`](../../../agents/plans/2026-12/dm-playback.md).

## Preparing a playback file

`xdmplayback` (in `magaox-python`) reads the `.xrif` archives saved for each DM and aligns them by acquisition time.
It writes a multi-extension FITS file:

| HDU | Name | Content |
| --- | --- | --- |
| 0 | primary | no data; frame counts, recorded rates, time span and flat file names |
| 1 | `TWEETER` | tweeter frames, one per trigger |
| 2 | `WOOFER` | woofer frames at their recorded rate |
| 3 | `WINDEX` | for each tweeter frame, the most recent woofer frame acquired at or before it |

Settings are given as `key=value`. `xdmplayback -h` lists them, and `-v` adds a log line per archive. Progress bars
show how many seconds of the span have been read, first for the tweeter and then for the woofer.

```
xdmplayback -v tweeter=/opt/MagAOX/rawimages/dmtweeter woofer=/opt/MagAOX/rawimages/dmwoofer \
    utc_start=2026-12-08T03:10:00 utc_end=2026-12-08T03:11:00 \
    tweeter_flat=<tweeter flat>.fits woofer_flat=<woofer flat>.fits output=playback.fits
```

- `tweeter` and `woofer` take `.xrif` files or directories, searched recursively. Separate several with commas.
- Tweeter frames outside the woofer recording, or outside `utc_start`/`utc_end`, are dropped.
- `tweeter_flat` and `woofer_flat` are optional FITS images, subtracted from every frame of that DM. Give them
  when the recordings are combined DM outputs (`dmNNdisp`), which include the flat and every other channel.
- `total_time_sec` (default 300, i.e. 5 minutes) limits the span played, counted from `utc_start`, or from the first
  tweeter archive if `utc_start` is not given. `utc_end`, if earlier, ends it sooner. A warning says how many later
  tweeter archives were left out. The span sets memory use: each second of tweeter at 2 kHz on a 50x50 DM is about
  20 MB, so 5 minutes is about 6 GB (about 11 GB at 3.6 kHz).
- Archives are decoded in parallel by up to `max_workers` (default 16) threads, further limited by the CPUs this
  process may run on, which can be few on the RTC.

## Configuration

| Option | Type | Description |
| --- | --- | --- |
| `shmimMonitor.shmimName` | string | Trigger stream.  One tweeter frame is played per frame of this stream. |
| `shmimMonitor.cpuset`, `shmimMonitor.threadPrio` | | Placement and priority of the trigger thread. |
| `playback.file` | string | Playback file, loaded at startup.  Can be changed over INDI. |
| `playback.loop` | bool | Wrap to the first frame at the end of the file instead of stopping.  Default false. |
| `tweeter.channel` | string | Tweeter dmcomb channel to write, e.g. `dm01dispNN`.  Required.  Choose a channel nothing else writes; on the instrument dmSyncopation writes `dm01disp07` and `dm01disp08`. |
| `woofer.channel` | string | Woofer dmcomb channel to write, e.g. `dm00dispNN`.  Required. |

An example is in [`dmplayback.conf`](../dmplayback.conf).

## INDI

| Property | Elements | Description |
| --- | --- | --- |
| `play` | `toggle` | On starts from the first frame on the next trigger.  Off stops and zeroes both channels.  Returns to Off at the end of the file unless looping. |
| `loop` | `toggle` | Whether playback wraps at the end of the file. |
| `file` | `current`, `target` | Playback file.  Setting `target` loads it, which is refused while playing. |
| `frame` | `current`, `total` | Next tweeter frame and the number of tweeter frames (read-only). |

Starting opens both channels and checks their sizes against the loaded frames. It is refused if no file is loaded or
the sizes do not match.

## Notes

- **Playback rate.** Playback runs at the trigger rate. Run the camera at the rate the tweeter was recorded at.
- **Lockstep accuracy.** Both channels are written within microseconds of each other. After that, each DM goes
  through its own dmcomb, driver and mechanical response, which differ between the woofer and tweeter. Measure the
  difference with `dmTemporalResponse` if it matters, and shift one sequence when preparing the file.
- **Real-time cost.** dmPlayback adds a semaphore waiter on the trigger stream. It does not read the camera
  pixels, so the expected cost to the camera's `fg_timing.delta_aw` is about 1-2 us, versus 8-10 us for pixel
  readers. On the RTC use `cpuset=spare28` (CPU 28, L3 domain 24-31), which is away from the camera (32-39) and
  loop/MVM (40-47) domains and has no other SCHED_FIFO thread. Keep the default semaphore wait rather than `spin`.
  Check the placement with `semreaders.py camwfs`, and compare `delta_aw` and loop timing with playback off and on.
- **dmcomb restarts.** Channels are opened at each start. If dmcomb recreates its channels during playback, stop and
  start again.
