# accelSim: configurable prominent modes fitted to on-sky data

## Goal

Inject the vibration lines measured on sky (frequencies, ACC amplitudes and the optical coupling of each) instead of
the notebook's 14 hardcoded prominent modes, so lab tests of ACC DDSPC see a realistic disturbance.

## Change

- `referenceModes( seed, coupling, prominent )`: a non-empty `prominent` list replaces the notebook's 14 modes. The 200
  weak modes are drawn from the same `modeSeed` sequence as before and are unchanged. `optical.coupling` takes 0, 1, or
  `prominent.size() + 1` values (prominent modes in configured order, then the weak modes).
- New startup-only `[modes]` section: `frequency`, `amplitude` (per-axis acceleration RMS, m/s^2) and `poleRadius`,
  comma-separated and of equal length. Configured modes have unit X/Y WFS coupling. Empty keeps the notebook
  population and its sequence exactly.
- Couplings stay in [0,1]; the optical scale is set with `sim.leverArm` instead.

## Fit (2026-11-27 AF Lep integrator runs, 08:03 and 08:15 UT)

Data: acc000 at 8 kHz averaged to 2 kHz, FLOWFS cross-correlation image motion at 6 mas/pix, analysis in
`acc_ddspc_onsky` on the external drive.

- ACC line amplitude: line power above the median of the neighboring 3 Hz on each side.
- Pole radius: lines are unresolved at 0.03 Hz, so r >= 0.99997 at 8 kHz.
- Optical coupling: FLOWFS power coherent with both ACC channels at the line, divided by an approximate integrator
  rejection |1/(1+L)|^2 (gain 0.5 at 2 kHz, 1.7 frames of delay) for open loop. Effective lever arm
  a / ((2 pi f)^2 theta): 1.7 m (28.6 Hz), 0.74 m (55.8 Hz), 0.60 m (58.6 Hz). With `leverArm=0.6` the couplings are
  0.41, 0.99, 1.0, and 0.75 for the weak 66.1 Hz line (coherence 0.35).
- Weak modes: coupling 0.006 keeps their optical pointing at the previous level (0.1 at `leverArm=10`); on sky the ACC
  above 100 Hz is barely coherent with FLOWFS.
- ACC-only lines (`[accelOnly]`): on-sky ACC lines without FLOWFS coherence, led by 177 Hz at 11.6 mm/s^2.

| line [Hz] | ACC RMS [mm/s^2] | coherence | open-loop optical [mas/axis] | coupling (L = 0.6 m) |
|---|---|---|---|---|
| 28.6 | 3.8 | 0.84-0.86 | 16.5 | 0.41 |
| 55.8 | 3.7 | 0.87-0.88 | 9.8-10.4 | 0.99 |
| 58.6 | 5.9 | 0.91-0.94 | 14.7-15.8 | 1.0 |
| 66.1 | 1.3 | 0.35-0.37 | 1.7-2.2 | 0.75 |

A 120 s model run with `acc000.conf` reproduces each line's ACC RMS and optical RMS within ~10%, consistent with the
scatter of such narrow lines over that length.

## ACC noise floor

`sensor.noisePSD=1.9e-6` (m/s^2)^2/Hz per axis: median ACC PSD in line-free bands of the 08:03, 08:15 and 08:17 AF Lep
and 08:57 Sirius runs is 1.4-2.2e-6 below 100 Hz (both axes) and 2.4-3.1e-6 at 600-1000 Hz. White noise averaged
4:1 to 2 kHz keeps its PSD, and a 120 s model run gives 1.9-2.2e-6 below 100 Hz and 55 mm/s^2 RMS per axis over
1-1000 Hz (on sky 57 mm/s^2).

## Above 100 Hz

The notebook's 200 random weak modes put a broad 100-400 Hz hump in the ACC PSD that is not on sky, and the fixed
ACC-only pole radius (0.99995) made every ACC-only line a spike. Two startup options remove both limits:

- `modes.weakScale` multiplies the weak modes' acceleration RMS; 0 omits them (default 1 is unchanged).
- `accelOnly.poleRadius` gives each ACC-only mode its own pole radius (empty keeps 0.99995 for all).

`acc000.conf` sets `weakScale=0` and fits the 100-1000 Hz ACC excess over `noisePSD` (average PSD of the 08:03 and
08:15 runs, 0.24 Hz bins smoothed over 5) with non-negative least squares on AR(2) resonances seen through the 4:1
block average: widths 0.05/0.5/2 Hz at every peak at least twice the floor, plus 30 Hz components every 10 Hz and
100 Hz components every 25 Hz, weighted by 1/PSD. Keeping 98% of the fitted variance and merging equal frequencies
leaves 44 ACC-only modes (plus 42.6 Hz). A first fit with 8 Hz components every 2 Hz needed 132 modes and chased
Welch noise, so it was coarsened. The fit recovers ~80% of the 100-1000 Hz excess variance; a 120 s model run lies
within the two runs' range in every band except 100-170 Hz (12.7 vs 13.1-13.5 mm/s^2), 61 mm/s^2 over 1-1000 Hz
(sky 57 and 70). The 8 kHz windshake record (2026-11-25) shows the native floor rising above 2 kHz (to ~7e-6 at
3-4 kHz); after the 4:1 average that folds in at <5% of the floor, so it is not modeled.

## Coherent modes above 100 Hz

On sky ~20% of the 100-150 Hz FLOWFS residual (0.7 mas/axis) is ACC-coherent (coherence 0.3-0.6, 99% noise level
0.06); above 150 Hz only 2-3%. Four features (116-123, 128.5-137.5, 141.5-147.5, 148-151 Hz) became `[modes]` with
optical coupling, fitted per run (4096-sample segments): ACC RMS = band power above `noisePSD` corrected for the 4:1
block average; frequency and FWHM from the power-weighted excess; open-loop optical = ACC-coherent FLOWFS power /
|1/(1+L)|^2 (0.6-1.0 here) times P_acc/(P_acc - noise) to undo the bias of a noisy ACC on coherence.

| mode [Hz] | ACC RMS [mm/s^2] | FWHM [Hz] | coupling (L = 0.6 m), run 08:15 / 08:03 |
|---|---|---|---|
| 120.7 | 1.0 | 2.7 | 1.75 / 3.83 -> capped at 1.0 |
| 133.7 | 3.5 | 5.7 | 0.37 / 0.36 |
| 145.2 | 4.3 | 4.1 | 0.15 / 0.26 |
| 149.4 | 2.5 | 1.4 | 0.30 / 0.27 |

The ACC-only fit was redone with these four subtracted (42 modes from 177.2 Hz). A 120 s run gives 0.9 mas/axis of
open-loop optical pointing at 100-150 Hz (0.50, 0.50, 0.32, 0.25 mas per feature, against fits of 1.6, 0.61, 0.36,
0.27) and ACC coherence 0.41-0.61 at 129-150 Hz, as on sky; the ACC matches every band (100-150 Hz: 11.6 vs 11.4-11.8
mm/s^2).

## Averaged publication

On sky, mcp3208Ctrl read the ACC at 8 kHz and published the rounded mean of each 4 scans (`accel.average=4`), a 2 kHz
stream that loPredCtrlAcc `accel_assisted_2k` sees as `acc_ratio` 1 (window = newest `accel_history` averages).
loPredCtrlAcc does not average: fed accelSim's raw 8 kHz stream it detects `acc_ratio` 4 and fills its window with
`4 x accel_history` raw samples. accelSim now has the same `accel.average` / INDI `average` (1-16) and read-only
`stream_fps`: `acquireAndCheckValid()` takes N fresh samples through `acquireSample()` (the previous per-sample
acquisition, unchanged) and publishes the rounded mean of their ADC counts with the newest timestamp; `fps()` returns
fps/N. Model, timeline, sync and DM injection still run at fps. `acc000.conf` sets `average=4`.

## Open items

- Validate in the lab: close the integrator (gain 0.5) on the injected disturbance and compare the FLOWFS PSD and the
  ACC/FLOWFS coherence with the on-sky runs; adjust couplings if the integrator model is off near 55-60 Hz.
- Optical lines without ACC coherence (40, 49, 191, 221 Hz in FLOWFS, and most of the 120 Hz line) are not modeled.
- The app-level `[modes]` parsing test needs flatlogs and was not run on macOS; the model tests pass.
