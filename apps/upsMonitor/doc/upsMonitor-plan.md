# Task Description
<!-- The first section is filled out by the user 
     
     This is intended as a guide for how to prompt a coding agent to solve a problem.
     
     Make a copy of this template with a new name under agents/plans/<YYYY-MM>. Then
     Fill out each subsection below as needed. Feel free to add additional
     subsections, etc.  

     When complete, commit it on your feature branch and then prompt the agent to review this file.
-->

## Problem Statement
<!-- A brief statement of the problem -->
Create a upsMonitor application to monitor attached UPS with the upsc utility.

## Discussion
<!-- Put more expository text here.  Fully describe the expected behavior and rationale. Include references to other parts of the software that serve as examples. Provide a link to an API/SDK manual.   -->
RTC always has a UPS connected via USB, which protects various components.  When in the lab AOC has a UPS attached to it which protects the whole instrument (except things on the internal UPS).  We want to monitor these UPS units and track their status.

The internal UPS protects no computers, so it does not trigger any computer shutdowns.

The lab-instrument UPS may be used to trigger an automatic shutdown in the future, but it does not yet.

See nut-apcmicrolink-install.md for a description of how NUT is configured on these machines.

See rtc_upsc_smc1500.txt and aoc_upsc_smc3000.txt for example outputs of upsc.

The RTC post-reboot issue with communications may be an issue.  If we have to fall back to using the less capabale non-microlink driver during remote ops we will adapt as needed.

Only parameters that are expected to change should be telemetered, the rest go in logs on startup.

## Requirements
<!-- List the requirements that must be met.  A numbered list works best -->
Provide notifications when on battery power and any fault states.  Otherwise do not log routine state.

Use dev::telemeter to record status following usual practices.

## Tests and Metrics
<!-- List any useful metrics that should be targeted by tests -->

## Scope and Caveats
<!-- Add any needed caveats and scope restrictions -->
This task does not incude any planning for automatic shutdowns.

# Instructions to Agent
<!-- Specific instructions for the agent.  Below is our standard, but you can modify it as needed. -->

Analyze the above task and create a plan to implement a solution.  Document your findings below under "Agent Findings and Plan".  The comments under each heading provide guidance.  Keep this document up to date as you work.

Review AGENTS.md.  Do not alter any text above the "Agent Findings and Plan" below.  Do not begin implementation until the user has reviewed the plan and answered any questions.

# Agent Findings and Plan

## Task Summary

Build a read-only MagAO-X app that polls one NUT UPS per instance, notifies operators when the UPS switches to battery or reports a fault, and records operating measurements with `dev::telemeter`. The two targets are `smc1500@localhost` on RTC and `smx3000@localhost` on the lab AOC. The AOC capture lacks `battery.runtime`. The RTC capture reports the expected zero load and power because no UPS-fed equipment was on. The installation notes report that `usbhid-ups` omits load on both units. The RTC also returned `Data stale` after a reboot while the USB device was still present. [RTC capture](rtc_upsc_smc1500.txt), [AOC capture](aoc_upsc_smc3000.txt), [NUT installation and recovery notes](nut-apcmicrolink-install.md).

## Key Assumptions

- Use one configured target per process, with example instance names `upsMonRTC` and `upsMonAOC`. Enable the AOC instance in the lab profile where that UPS is present.
- Start with a 2-second poll interval, matching the configured driver interval, and a 1-second command timeout. Make both configurable. Use the standard telemetry interval, 10 seconds by default, with immediate records when UPS status, alarm text, or data availability changes.
- Use the standard MagAO-X warning and alert logs for notifications. `MagAOXApp` also forwards log messages through INDI. The standard FSM alert latch requires operator acknowledgment after a severe log entry. Use `audibleAlerts` for confirmed RTC power transitions. [MagAOXApp logging](../../../libMagAOX/app/MagAOXApp.hpp#L2170), [Audible alert reactions](../../audibleAlerts/xapp/audibleAlerts/core.py#L106).

## Requirements

- Poll `upsc <target>` once per interval. Read measurements from stdout and use the exit status and stderr to diagnose failures. Use the plain-text interface supported by the packaged NUT clients on both hosts. [NUT 2.8.2 `upsc` manual](https://networkupstools.org/historic/v2.8.2/docs/man/upsc.html), [NUT 2.8.5 `upsc` manual](https://networkupstools.org/historic/v2.8.5/docs/man/upsc.html).
- Treat `ups.status` as a set of whitespace-delimited tokens. Warn on `OB` (battery power), `CAL` (runtime calibration on battery), `RB` (replace battery), `HB` (high battery), and `BYPASS` (battery protection unavailable). Alert on `LB` (low battery), `OVER`, `OFF`, `FSD`, `ALARM`, or a nonempty `ups.alarm`. Retain unknown tokens in telemetry. Ordinary charging and voltage regulation stay quiet. Notify on newly active conditions, a confirmed return to mains after `OB`, and fault clearance. Repeated samples and changes in token order stay quiet. [NUT status and alarm definitions](https://networkupstools.org/historic/v2.8.4/docs/developer-guide.chunked/new-drivers.html#_status_data).
- On a failed or timed-out command, stale data, or missing status, publish unavailable telemetry, issue one logged warning and INDI message per outage, and keep polling. Treat `WAIT` as unavailable and allow up to 10 seconds for it to clear at initial startup before warning. Retain the last confirmed alarm state only for transition detection. After a reported outage, log and message recovery once on the first usable sample. Clear or raise UPS conditions only from confirmed data. [NUT status initialization](https://networkupstools.org/historic/v2.8.4/docs/developer-guide.chunked/new-drivers.html#_status_data), [NUT stale-data FAQ](https://networkupstools.org/docs/FAQ.html).
- Speak only on confirmed power events. Use “RTC you pee us is on battery” as the example text when battery power is first confirmed and “RTC UPS ac power restored” when line power is confirmed after a battery episode. Configure the two utterances independently in the active `audibleAlerts` personality so pronunciation can be adjusted after deployment.
- Record status and alarm text, battery charge, runtime, voltage and temperature, UPS load, real and apparent power, UPS temperature, input quality, voltage and frequency, output voltage, frequency and current, and the reported battery lifetime and self-test results. Preserve per-field availability for missing or malformed values. Log static identity and configuration once on the first usable poll, including available model, serial, firmware, driver/version, battery dates, transfer limits, and nominal ratings. Allowlist the startup fields so driver internals and authentication diagnostics stay out of the logs. [NUT variable definitions and units](https://networkupstools.org/historic/v2.8.4/docs/developer-guide.chunked/_variables.html).
- Log changes to `experimental.statistics.battery.transfers`. Use the first valid count as the baseline and compare subsequent valid counts, including across communication gaps. Report the previous and current totals so a counter reset is visible. Omit the counter from periodic telemetry.

## Questions and Points of Clarification

- Are the usual MagAO-X warning and alert messages sufficient, or should an existing audible notification also be wired up?

Good idea.  Not for unavailable and loss of connection, but "RTC you pee us is on battery" "RTC UPS ac power restored"

- Is the proposed first telemetry set sufficient? The captures also expose cumulative energy and transfer counters, input quality, and outlet-group states. The proposed set covers UPS health, power and battery behavior.

input quality yes.  I think transfer counters can be logged when they change instead of telemetered.

## Tests

- Parse both supplied captures after removing the transcript prompts. Check the device identity, status, input quality, transfer count, and units. Verify that the unloaded RTC UPS reports valid zero load and power and that the AOC online fixture has no runtime. Exercise a minimal HID response, extra keys, values containing colons, blank or malformed status, and malformed, non-finite, or out-of-range numeric values. Verify that an optional field which disappears becomes unavailable on that poll. Use synthetic `OB` samples with and without runtime to verify both are usable and runtime is recorded when supplied.
- Drive startup on battery, `OL` → `OB` → `OB LB` → `OL`, fault addition and clearance, `ups.alarm` text with and without `ALARM`, unknown flags, and reordered flags. Verify notification severity and count, one speech trigger per confirmed battery or AC restoration event, quiet routine operation, and one static startup summary. Verify that communication loss and recovery with unchanged power state produce logs and INDI messages with no speech. Verify that editing and reloading the personality changes the requested utterance for each event. Verify that transfer counts log only when a reported total changes, including after a gap or counter reset.
- Use fake `upsc` commands to exercise benign stderr on success, nonzero exit with partial stdout, `WAIT`, `Data stale`, refusal, missing executable, timeout, and recovery. Verify one notification per outage, prompt invalidation, no synthetic UPS recovery during an outage, and resumed polling. Cover initial `WAIT` with a controlled clock.
- Round-trip `telem_ups` through logger verification, member access, and `logdump`. Check periodic emission, immediate status/outage records, and the distinction between missing and zero. Build the app and register the offline Catch2 suites in the standard runner and Doxygen groups.

## Implementation Plan

1. Add a header-only `upsMonitor` app with a small `.cpp` entry point. Follow the `sysMonitor` diagnostics pattern and reuse `sys::boundedCommand` for bounded capture, child cleanup, and direct execution. Configure the target, absolute `upsc` path (default `/usr/bin/upsc`), poll interval, and timeout. Validate configuration before polling and use a monotonic clock to schedule polls. Run the query in the app loop outside any INDI mutex. [Existing bounded command API](../../../libMagAOX/sys/boundedCommand.hpp), [Existing `sysMonitor` use](../../sysMonitor/sysMonitor.hpp#L2337).
2. Parse stdout by splitting each line at its first colon. Build a fresh sample on every poll. Validate numbers with the project's finite-value check and represent availability explicitly, including in telemetry. Use the previous confirmed state for transition detection and the normal app FSM to show whether live samples are available. Use the reported alarm text in operator messages when present.
3. Publish a read-only INDI power-event property for `audibleAlerts` personality rules. Initialize it to a neutral value and update it on confirmed battery and AC restoration events. Leave it at its last event during communication outages so an unchanged power state after recovery produces no replay. Give each event a `speak` action with its own `text` field in the example personality TOML. Document how to edit the text and reload the active personality with `reload_personality`. [Audible alert configuration example](../../audibleAlerts/xapp/audibleAlerts/test.toml), [Personality reload handler](../../audibleAlerts/xapp/audibleAlerts/core.py#L75).
4. Add a FlatBuffers `telem_ups` record with a unique event code, `lastRecord`, display and member accessors, and verification support. Wire up the `TELEMETER_*` lifecycle macros and use the normal `checkRecordTimes()` path for periodic emission. Emit a record on the first poll and on changes to status, alarms, or availability. [MagAO-X telemetry integration guide](../../../libMagAOX/logger/doc/telemeter.dox).
5. Add the binary to the AOC, RTC, and generic build lists. Document the two local targets and the `nut-client` dependency. Add the offline tests and validate the new logger type with the built app and reader. Save live process-list and audible alert enablement for deployment review.

## Follow-up and Edge Cases

- Both captures show `OL` and a passing self-test. Base alerts on documented NUT status and alarm fields. Confirm which additional battery lifetime or self-test values the deployed drivers report before assigning vendor-specific severity to those strings.
- Schneider documents an estimated runtime for the Smart-UPS X 3000. NUT documents that `apcmicrolink` publishes runtime when the device exposes a supported runtime object in its Microlink descriptor. The saved SMX3000LVNC sample was taken on line power (`OL`) with Microlink active. It exposes a low-runtime warning threshold and omits `battery.runtime`. Whether this UPS and firmware expose runtime through `upsc` on battery remains unverified. Keep runtime optional and check for it in a future operator-supplied `OB` capture. [Schneider runtime FAQ](https://www.se.com/us/en/faqs/FAQ000246147/), [SMX3000LVNC operation guide](https://www.se.com/us/en/download/document/SPD_SCON-8SLHME_EN/), [NUT Microlink driver manual](https://networkupstools.org/docs/man/apcmicrolink.html#_implemented_features), [AOC capture](aoc_upsc_smc3000.txt).
- After implementation, the operator can verify polling and startup diagnostics after a normal RTC reboot and confirm the AOC lab process profile. Exercise battery and fault transitions with offline fixtures or an isolated `dummy-ups` instance. The installation notes remain the reference for RTC Microlink recovery. [NUT `dummy-ups` manual](https://networkupstools.org/historic/v2.8.5/docs/man/dummy-ups.html), [RTC recovery notes](nut-apcmicrolink-install.md#10-recover-rtc-from-error-data-stale).

## Implementation and Verification

- Implemented on `jrmales/ups-monitor` from `dev`. The first record and changes in status, alarm text, or field availability are recorded immediately. Other readings use the standard telemetry interval. The RTC speech example uses a separate text setting for each confirmed power event.
- The offline Catch2 suite passed 223 assertions across five cases using the saved captures and fake clients. The captures retain their measurement fields and redact the Microlink password echo.
- The existing bounded command and PDU telemetry suites passed 78 and 77 assertions, respectively.
- The built app ran an `OL` → `OB` → `OL` sequence with a fake `upsc` and private INDI FIFOs. The rebuilt `logdump` decoded the telemetry in text and JSON. An offline test of the existing `audibleAlerts` reload path confirmed that changing both configured phrases changes the subsequent speech requests.

### Live INDI readings

- The operator reported that the monitor is running on AOC for the SMX3000. The follow-up exposes each numeric telemetry field as a read-only INDI Number and groups the text fields in `ups_status`. `battery_runtime.current` is in seconds, with `-1` for an unavailable reading. Poll failures invalidate the live readings and publish the current error.
- The offline suite passed 514 assertions across six cases. A separate check of the built executable over private INDI FIFOs verified the runtime sentinel at startup, a reported runtime, and invalidation after a stale-data error.
