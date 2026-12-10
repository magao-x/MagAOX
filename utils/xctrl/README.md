xctrl
=====

`xctrl` runs the MagAO-X apps of a MAGAOX\_ROLE as systemd services. Systemd starts, watches and restarts each app;
`xctrl` turns the proclist and the apps' configuration into systemd units and drives `systemctl`.

# Terms

| Term          | Meaning                                                                                       |
|---------------|-----------------------------------------------------------------------------------------------|
| `xctrl`       | this program: the one command for syncing, starting, stopping and checking the apps           |
| sentinel      | the systemd supervision of a role's apps: the units `xctrl sync` generates, and their watchdog and restart policy |
| watchdog      | systemd's check that an app is alive: the app sends `WATCHDOG=1` at least every `watchdogSec`, or systemd restarts it |
| `[systemd]`   | the configuration section, in `magaox.conf` or an app's `.conf`, holding the sentinel settings |

Each app reports to systemd with the `sd_notify` protocol (see `libMagAOX/sys/sdNotify.hpp` and
`magaox/indi/device.py`): `READY=1` once started, `WATCHDOG=1` from its main loop, and `STOPPING=1` on the way out.

`xctrl sync` parses the role's proclist, registers new and changed apps with systemd, and unregisters apps that are
no longer in the proclist and not running. It never starts or stops an app.

# Generated files

For `MAGAOX_ROLE=ICC`, `xctrl sync` writes:

```
/etc/systemd/system/
    magaox-icc-app@.service               template shared by all apps of the role, without settings
    magaox-icc.target                     wants the apps enabled for automatic startup
    magaox-icc.target.wants/              one link per enabled app (systemctl enable)
    magaox-icc-app@camsci1.service.d/
        override.conf                     camsci1's command, and its settings: magaox.conf's
                                          [systemd] with camsci1.conf's in their place
/etc/magaox-icc/
    environment                           optional, not generated: extra environment for all apps

/etc/magaox/
    systemd-directives.txt                default allow list of [systemd] directives, replaced by every `make install`
    systemd-directives.local.txt          the site's override: [allowed] and [disallowed] directives. Users edit this
```

The proclist says what should be registered; the drop-ins and links are what is registered. An app is registered when
it has a drop-in: its name is the drop-in's directory, its executable is in `ExecStart=`, and `Type=simple` marks the
`-` prefix. Its link in `magaox-<role>.target.wants/` makes it start automatically. There is no other registry: the
first `sync` removes the `/etc/magaox-<role>/apps` registry and the `sys/sentinel_proclist/proclist_<ROLE>.txt.active`
record of earlier versions, and rewrites every drop-in once, as their header changed.

`sync` writes a file only if its content changed, and runs `systemctl daemon-reload` only if it wrote or removed one.

Each app runs as `/opt/MagAOX/bin/<executable> -n <name>`, as user `xsup`, with `MAGAOX_ROLE` set, and
`PYTHONUNBUFFERED=1` so that Python apps' output is not held back. Its output goes to the journal
(`xctrl peek NAME`); its binary logs are unchanged (`logdump NAME`). `xctrl inspect` shows `journald`
 output for an app and requires a user with `adm`, `systemd-journal`, or `sudo` to view.

Unit names use the role in lower case. App names may contain `-`; units use them as is (`%i`).

# Proclist

`/opt/MagAOX/config/proclist_<role>.txt` has one app per line, `NAME EXECUTABLE`.

| Line                     | Meaning                                                                          |
|--------------------------|----------------------------------------------------------------------------------|
| `camsci1  picamCtrl`     | an app, registered and started automatically, with a watchdog                    |
| `-camsci1  picamCtrl`    | an app, registered and started automatically, without a watchdog                 |
| `#!camsci1  picamCtrl`   | a disabled app: registered, but started only by hand                             |
| `#!-camsci1  picamCtrl`  | a disabled app without a watchdog                                                |
| `#camsci1  picamCtrl`    | a comment, like any line starting with `#` but not `#!`                          |
| `#-camsci1  picamCtrl`   | a comment too                                                                    |

`#!` may be followed by spaces: `#! camsci1 picamCtrl` is the same disabled app. A `#!` line that is not
`NAME EXECUTABLE` is reported by `sync` and otherwise ignored. Comments are never touched by `enable`, `disable`,
`add` or `delete`.

Every app, enabled or disabled, needs its `.conf` in `/opt/MagAOX/config`, even an empty one. An app without one is
not registered, so it is never started, and `sync` says:

```
error: camsci1 has no camsci1.conf - not registering to systemd
```

An app that was registered and loses its `.conf` is unregistered by the next `sync`, as if removed from the proclist;
if it is still running it stays registered, with autostart off, until it is stopped.

| Prefix      | Meaning                                                                         |
|-------------|---------------------------------------------------------------------------------|
| none        | the app notifies systemd: `Type=notify`, with a watchdog                        |
| `-`         | the app does not notify systemd: `Type=simple`, no watchdog, still restarted if it exits |

On the command line, `--` lets a name start with `-`: `xctrl add -- -camsci1 picamCtrl`.

The app run by `xindiserver` is the role's INDI server. `sshDigger` tunnels start first, then the INDI server,
then regular apps on `startup`, and on `shutdown` apps stop first, then INDI server, then ssh tunnels. 

`xctrl` calls to `systemctl` would execute: 

```
$ xctrl startup
+ systemctl start magaox-<role>-app@<sshDigger>.service 
+ systemctl start magaox-<role>-app@is<role>.service
+ systemctl start magaox-<role>-app@<app>.service
+ systemctl start magaox-<role>.target

$ xctrl shutdown --all
+ systemctl stop magaox-<role>.target
+ systemctl stop magaox-<role>-app@<app>.service
+ systemctl stop magaox-<role>-app@is<role>.service
+ systemctl stop magaox-<role>-app@<sshDigger>.service 
```

# Settings

xctrl sets no defaults of its own. `magaox.conf` sets the default `[systemd]` configuration for every app of the 
role, and an app's `.conf` overrides them for that app. Settings go into the app's drop-in, the app's value in place of 
the role's, so each directive is set once. If a directive is not present in either the `magaox.conf` or the app's 
.conf, the app would inherit systemd's own default, which is typically not what MagAOX desires, e.g.: `Restart=no`,
providing no watchdog.

### Recommended baseline `magaox.conf`

Every role's `magaox.conf` should set these, so that every app has a watchdog and is restarted however it fails. Set
other values in an app's `.conf` where that app needs them, e.g. a longer `TimeoutStartSec` for a camera that takes
more than 10 s to start:

```
[systemd]
Restart = always
RestartSec = 7
StartLimitBurst = 10
StartLimitIntervalSec = 60
WatchdogSec = 5
TimeoutStartSec = 10
TimeoutStopSec = 30
```

| Directive               | Baseline | Meaning, and why this value                                                         |
|-------------------------|----------|-------------------------------------------------------------------------------------|
| `Restart`               | `always` | restart the app however it stops: exit, crash, watchdog or start timeout, but not `xctrl stop`. systemd's default is `no` |
| `RestartSec`            | `7`      | wait before a restart. It also spaces restarts out: see below                       |
| `StartLimitBurst`       | `10`     | starts allowed within `StartLimitIntervalSec`; one more leaves the app failed, not restarted, until `xctrl start NAME` |
| `StartLimitIntervalSec` | `60`     | the interval for `StartLimitBurst`; `0` turns the limit off                         |
| `WatchdogSec`           | `5`      | longest time allowed between `WATCHDOG=1`s once the app is ready; past it systemd aborts the app (SIGABRT, with a core dump) and restarts it. `0`, systemd's default, is no watchdog |
| `TimeoutStartSec`       | `10`     | time allowed from start to `READY=1`; past it the start fails and the app is restarted |
| `TimeoutStopSec`        | `30`     | time allowed to stop after the stop signal (`KillSignal`, SIGTERM by default) before SIGKILL, so an app can close its hardware cleanly |

**Restarts forever, at most about 9 a minute.** A start limit does not space restarts out: once it is reached systemd
stops restarting the app altogether. So the spacing comes from `RestartSec`, chosen longer than
`StartLimitIntervalSec / StartLimitBurst` (60 s / 10 = 6 s): restarts at least 7 s apart are at most 9 in any 60 s,
below the 10 allowed, so automatic restarts never reach the limit and an app that keeps failing is restarted forever.
The limit then only stops something starting the app faster than that, e.g. repeated `xctrl start` while it crashes
at once; `xctrl start NAME` clears it. Keep `RestartSec` above `StartLimitIntervalSec / StartLimitBurst` if either is
changed, or set `StartLimitIntervalSec = 0` for no limit at all.

**`WatchdogSec` is a few times the ping interval, not equal to it.** MagAOX apps send `WATCHDOG=1` once per pass of
their main loop: `loopPause` (1 s by default) plus the app's own work, so about once a second. A `WatchdogSec` of 1
would restart nearly every app, as each ping arrives a little after 1 s; systemd advises pinging at least every half
of `WatchdogSec`. 5 s tolerates a few slow passes and apps with a longer `loopPause`, e.g. `trippLitePDU` (2 s), while
still catching a hung app within 5 s. An app whose main loop can take longer needs a larger `WatchdogSec` in its
`.conf`.

`WatchdogSec` and `TimeoutStartSec` take effect when an app starts: after changing them, `xctrl sync`, then
`xctrl restart` the apps.

**`WatchdogSec` is needed for the watchdog.** An app that reports to systemd (`sd_notify`, no `-` prefix in the
proclist) is watched only if `WatchdogSec` is set, in `magaox.conf` or its `.conf`, and above 0. An app that does not
report to systemd must have the `-` prefix: it then gets no watchdog whatever is set. `xctrl status` shows
`no watchdog` for an app without one, and `status -v` shows `none` in its WATCHDOG column:

```
maths_s: running (pid: 4242), no watchdog
```

A key is a systemd directive. These are case-insensitive. `runtimeMaxSec`, `RuntimeMaxSec` and `runtimemaxsec` all set
`RuntimeMaxSec`. Any directive in the allow list may be set via an app `.conf` or `magaox.conf`, and loaded, e.g. for
`runtimeMaxSec`, `nice`, `cpuAffinity`, `memoryMax`, `limitMEMLOCK` or `environment`; `xctrl` writes each in the
right category (`systemd.unit`, `systemd.service`, `systemd.exec`, `systemd.kill`, `systemd.resource-control`).
`xctrl` learns which directives exist, and in which section, from the host's systemd itself via
`systemd --dump-configuration-items` so new directives with a `systemd` or OS update can be picked up automatically. 
If that call fails (e.g. if --dump-configuration-items becomes deprecated in future systemd versions) `sync` stops with
 an error. Values are written as given, in any form systemd accepts, e.g. `500ms`, `2min`, `infinity` or `SIGABRT`,
after checking via `systemd-analyze verify` on a scratch unit, run as the caller for all values.

## The allow list

Many [systemd] directives are powerful and could alter desired system behavior or allow a malicious user to run with 
elevated privileged, so a set of allow-list files specify which directives are permitted. An app `.conf` or `magaox.conf`
`[systemd]` key is only used if its directive is in the allow list, otherwise it is ignored and a user is warned. There 
are two files, the default directive allow list, and a local override which acts as a system-local modification to the 
default allow-list. Both files and their parent directory are root:root.  

| File                                        | Contents                                              | `make install` in `utils/xctrl` |
|---------------------------------------------|-------------------------------------------------------|----------------------------------|
| `/etc/magaox/systemd-directives.txt`        | default directives, one per line                      | replaced on every install, from `utils/xctrl/systemd-directives.txt`; DO NOT EDIT THE INSTALLED FILE. any per-system changes belong in the .local file. |
| `/etc/magaox/systemd-directives.local.txt`  | local system override, section for `[allowed]` and `[disallowed]` | installed from `utils/xctrl/systemd-directives.local.txt` if it does not exist, otherwise not touched to prevent overwriting custom edits. |

Valid directives are the defaults, plus those under `[allowed]`, minus those under `[disallowed]`. Entries in both
files are case-insensitive, like `[systemd]` keys: `runtimeMaxSec` under `[disallowed]` removes `RuntimeMaxSec`. A directive in the
default, but under `[disallowed]` is not allowed, even if it is also in the `[allowed]` section. Directives not 
present in the default nor `[allowed]` are by default not allowed. Edit the .local file for modifications. 
Example format:

```
# Comments

[allowed]
RestrictRealtime

[disallowed]
MemoryMax
```

`sync` says what it read, and warns about entries, under `[allowed]` or `[disallowed]`, that this version of
systemd does not have, which are often typos: 

```
parsed allow list /etc/magaox/systemd-directives.txt, taking 35 valid [systemd] directives from its 35 defaults; /etc/magaox/systemd-directives.local.txt override removed 3 directives, and added 1 additional directives
warning: /etc/magaox/systemd-directives.local.txt allows adsfasdfasd, which does not exist on this version of systemd
warning: /etc/magaox/systemd-directives.local.txt disallows ladkjfaasdfadf, which does not exist on this version of systemd: a typo?
```

Without the override only the defaults are used. Without the defaults, `sync`, and an editor's `start` or `startup`,
stop with:

```
error: no directive allow list /etc/magaox/systemd-directives.txt: install it with sudo make install in utils/xctrl; nothing synced
```

## Directives

The table lists the directives considered for MagAO-X apps, whether the default allow list has them, the values
systemd accepts, and what they do. Times are seconds (`10`), or with units (`500ms`, `2min`), or `infinity`; sizes are
bytes, or with `K`, `M`, `G`, `T` (`1G`), or `infinity`. `Limit...` values are one number for both the soft and hard
limit, or `soft:hard`. A directive set in neither `magaox.conf` nor the app's `.conf` has systemd's default, given
below. Any directive not in the default list can be added on a host under `[allowed]` in
`systemd-directives.local.txt`. See `man systemd.service`, `systemd.exec`, `systemd.kill`, `systemd.resource-control`.

**Set by the apps themselves.** The C++ apps (MagAOXApp) set the real-time priority (`SCHED_FIFO`) of each of their
worker threads, from options such as `framegrabber.threadPrio`, and move those threads to cpusets, from options such
as `framegrabber.cpuset`, using their setuid root privileges. `CPUSchedulingPolicy`, `CPUSchedulingPriority`,
`CPUAffinity` and `Nice` only set how the whole app starts: every thread it creates inherits them, and the app then
changes its own threads as configured. So `CPUSchedulingPolicy=fifo` would make the app's INDI, logging and main
threads real-time too; leave thread priorities and cpusets to the app's own configuration unless the whole app should
change. Python apps do not set these, and need `LimitRTPRIO` to make a thread real-time without root.

### Watchdog, timing and restarts

| Directive | Default list | Values (systemd's default) | What it does |
|---|---|---|---|
| `WatchdogSec` | yes | time; `0` (default) | The app must send `WATCHDOG=1` this often once ready, or systemd kills it with SIGABRT, a core dump, and restarts it per `Restart`. `0` is no watchdog. |
| `TimeoutStartSec` | yes | time, `infinity` (90s) | Time from launch to `READY=1`; past it, the start fails and the app is killed and restarted per `Restart`. `infinity` waits forever. |
| `TimeoutStopSec` | yes | time, `infinity` (90s) | Time from the stop signal to exit; past it, SIGKILL. |
| `TimeoutAbortSec` | yes | time, `infinity` (`TimeoutStopSec`) | Time a watchdog-aborted app has to write its core dump before SIGKILL. Raise it for apps with large memory. |
| `RuntimeMaxSec` | yes | time, `infinity` (`infinity`) | Longest the app may run; then it is stopped as failed and restarted per `Restart`. |
| `Restart` | yes | `no`, `always`, `on-success`, `on-failure`, `on-abnormal`, `on-watchdog`, `on-abort` (`no`) | When systemd restarts the app after it exits. An app stopped with `xctrl stop` is never restarted. `on-failure` covers a non-zero exit, a signal, a timeout and the watchdog. |
| `RestartSec` | yes | time (100ms) | Wait before a restart. |
| `RestartSteps` | yes | number (`0`) | With `RestartMaxDelaySec`, grow the wait from `RestartSec` to `RestartMaxDelaySec` over this many restarts, e.g. while hardware is missing. `0` keeps a constant wait. |
| `RestartMaxDelaySec` | yes | time, `infinity` (`infinity`) | The longest wait reached by `RestartSteps`. |
| `StartLimitIntervalSec` | yes | time (10s) | With `StartLimitBurst`: more than `StartLimitBurst` starts within this interval leave the app failed, not restarted, until `xctrl start` clears it. `0` disables the limit: the app restarts forever. |
| `StartLimitBurst` | yes | number (5) | Starts allowed within `StartLimitIntervalSec`. `0` also disables the limit, so `StartLimitBurst=0` or `StartLimitIntervalSec=0` restarts forever. |
| `KillSignal` | yes | signal name or number (SIGTERM) | First signal systemd sends on stop (`xctrl stop`, `shutdown`, `restart`); after `TimeoutStopSec`, SIGKILL. See SIGTERM and SIGINT below. |
| `WatchdogSignal` | no | signal (SIGABRT) | Signal sent when the watchdog expires; SIGABRT already gives a core dump. |
| `TimeoutStartFailureMode`, `TimeoutStopFailureMode` | no | `terminate`, `abort`, `kill` (`terminate`) | Signal sent when a start or stop times out; `abort` dumps core of a hung app. |
| `RuntimeRandomizedExtraSec` | no | time (0) | Random extra time added to `RuntimeMaxSec`. |
| `RestartPreventExitStatus` | no | exit codes, signals | Exits that are never restarted, e.g. an app's configuration-error code. |
| `RestartForceExitStatus` | no | exit codes, signals | Exits that are always restarted. |
| `SuccessExitStatus` | no | exit codes, signals | Extra exits that count as clean. |
| `RestartKillSignal` | no | signal (`KillSignal`) | Stop signal for restarts only. |
| `FinalKillSignal` | no | signal (SIGKILL) | Signal sent after `TimeoutStopSec`. |
| `SendSIGKILL` | no | `yes`, `no` (`yes`) | `no` leaves an app that will not stop running forever. |
| `SendSIGHUP` | no | `yes`, `no` (`no`) | Also send SIGHUP on stop, for shell-like programs. |
| `OOMPolicy` | no | `continue`, `stop`, `kill` (`stop`) | What happens to the app when the kernel kills one of its processes for lack of memory; `stop` then restarts it per `Restart`. |

**SIGTERM and SIGINT.** SIGTERM is the standard "please terminate" signal, the one systemd sends by default; SIGINT
is the signal Ctrl-C sends in a terminal. A program may treat them alike or differently:

- C++ apps (MagAOXApp) treat SIGTERM, SIGINT and SIGQUIT alike: each starts the same clean shutdown, so `KillSignal`
  makes no difference to them.
- Python apps (`magaox.indi.device`) catch SIGTERM for a clean shutdown. SIGINT instead raises Python's
  `KeyboardInterrupt` wherever the app happens to be, which may skip its clean shutdown, so leave them on SIGTERM.
- Programs that only stop cleanly on Ctrl-C, e.g. some vendor tools or scripts written to be run by hand, want
  SIGINT.

So keep the default, SIGTERM, unless an app shuts down cleanly only on SIGINT. Example, in that app's `.conf`:

```
[systemd]
killSignal = SIGINT
timeoutStopSec = 60
```

`xctrl stop` then sends SIGINT, as Ctrl-C would, and SIGKILL if the app has not exited after 60 s.

### CPU

| Directive | Default list | Values (systemd's default) | What it does |
|---|---|---|---|
| `Nice` | yes | -20 to 19 (0) | Normal-scheduling priority of the whole app; lower is higher priority. No effect on real-time threads. |
| `CPUAffinity` | yes | CPU list, e.g. `0 2-5` (all) | Cores the app starts on; its threads inherit them, and the app may change them (cpusets). |
| `CPUSchedulingPolicy` | yes | `other`, `batch`, `idle`, `fifo`, `rr` (`other`) | Scheduling of the whole app; `fifo` and `rr` are real-time, for every thread, see above. |
| `CPUSchedulingPriority` | yes | 1 to 99, for `fifo` and `rr` | Real-time priority of the whole app. |
| `CPUSchedulingResetOnFork` | no | `yes`, `no` (`no`) | New threads and child processes do not inherit real-time scheduling. |
| `NUMAPolicy`, `NUMAMask` | no | `default`, `preferred`, `bind`, `interleave`, `local`; node list | Which NUMA nodes the app's memory comes from, on multi-socket hosts. |
| `IOSchedulingClass`, `IOSchedulingPriority` | no | `realtime`, `best-effort`, `idle`; 0 to 7 | Disk priority; no effect with the `none` scheduler NVMe disks often use. |
| `TimerSlackNSec` | no | nanoseconds (50000) | How late a sleep may wake; real-time threads already get none. |
| `CPUWeight`, `StartupCPUWeight` | no | 1 to 10000 (100) | Share of CPU when the host is busy; the second during boot only. |
| `CPUQuota`, `CPUQuotaPeriodSec` | no | percent, e.g. `50%`; time (100ms) | Hard CPU cap; throttling adds latency spikes. |
| `AllowedCPUs`, `StartupAllowedCPUs`, `AllowedMemoryNodes` | no | CPU or node list | Cores and NUMA nodes the kernel confines the app to; the app can not widen them, which may clash with its cpusets. |

### Memory

| Directive | Default list | Values (systemd's default) | What it does |
|---|---|---|---|
| `MemoryMax` | yes | size, percent of RAM, `infinity` (`infinity`) | Hard cap: above it the kernel kills the app for lack of memory, and `OOMPolicy` applies. Guards the host against a leak. |
| `MemoryHigh` | yes | size, percent, `infinity` (`infinity`) | Soft cap: above it the app is slowed and its memory reclaimed, not killed. |
| `MemorySwapMax` | yes | size, `infinity` (`infinity`) | Swap the app may use; `0` keeps it out of swap, for steady latency. |
| `OOMScoreAdjust` | no | -1000 to 1000 (0) | How likely the kernel is to kill this app when the host runs out of memory; -1000 never. **Dangerous at -1000**: see below. |
| `MemoryMin`, `MemoryLow` | no | size | Memory protected from being reclaimed (hard, soft). |
| `MemoryZSwapMax` | no | size | Compressed swap the app may use. |
| `TasksMax` | no | number, percent, `infinity` | Most threads and processes; the default is high enough for MagAO-X apps. |
| `IOWeight` | no | 1 to 10000 (100) | Share of disk bandwidth when contended. |
| `ManagedOOMPreference` | no | `none`, `avoid`, `omit` | Only with `systemd-oomd` running. |

**`OOMScoreAdjust = -1000` can crash the host.** At -1000 the kernel's out-of-memory killer never picks the app, even
if the app itself is what is using up the memory, e.g. through a leak. The kernel then kills other processes instead,
such as other apps, `sshd` or the INDI server, and when nothing killable is left it panics: the computer stops
(`Kernel panic - not syncing: Out of memory and no killable processes`) until it is rebooted. `MemoryMax` does not
prevent this either, since the killer still can not pick the app when it reaches its cap. Use a small negative value,
e.g. -500, to make the app less likely to be picked, never -1000; and leave `OOMScoreAdjust` out of the allow list
unless a host needs it.

### Resource limits (ulimit)

| Directive | Default list | Values (systemd's default) | What it does |
|---|---|---|---|
| `LimitCORE` | yes | size, `infinity` (host's) | Core dump size: `0` none, `infinity` full dumps of crashes and watchdog aborts. |
| `LimitNOFILE` | yes | number (1024 soft) | Open files and sockets; raise it for apps with many clients, FIFOs or files. |
| `LimitMEMLOCK` | yes | size, `infinity` (8M) | Memory the app may lock in RAM (`mlock`); real-time apps that lock their buffers need `infinity`. |
| `LimitRTPRIO` | yes | 0 to 99 (0) | Highest real-time priority a thread may take without root; Python apps need it to use `fifo`. |
| `LimitRTTIME` | yes | microseconds or time, `infinity` (`infinity`) | CPU time a real-time thread may use without blocking before SIGXCPU; catches a runaway loop, but kills apps that busy-wait on purpose. |
| `LimitSTACK` | yes | size, `infinity` (8M) | Stack of the main thread, and the default stack of new threads. |
| `LimitNICE` | no | number | How high the app may raise its own priority without root. |
| `LimitCPU`, `LimitFSIZE`, `LimitDATA`, `LimitSIGPENDING`, `LimitMSGQUEUE` | no | number, size | CPU seconds, file size, heap, queued signals, message queue bytes. |
| `LimitAS` | no | size | Address space; breaks CUDA apps, which reserve large address ranges. |
| `LimitNPROC` | no | number | Counts all of `xsup`'s processes, not just the app's. |
| `LimitRSS`, `LimitLOCKS` | no | | No effect on Linux. |

### Environment

| Directive | Default list | Values | What it does |
|---|---|---|---|
| `Environment` | no | `NAME=value ...` | Sets variables, e.g. `CUDA_VISIBLE_DEVICES=1` to choose a GPU. A variable can change what code the app loads, e.g. `LD_PRELOAD`, so allow it per host. |
| `UnsetEnvironment` | no | names | Removes variables the template or `/etc/magaox-<role>/environment` sets. |

### Accounting

| Directive | Default list | Values (systemd's default) | What it does |
|---|---|---|---|
| `IOAccounting` | yes | `yes`, `no` (`no`) | Counts the app's disk reads and writes, shown by `status -vv` as IO. Negligible cost. |
| `IPAccounting` | yes | `yes`, `no` (`no`) | Counts the app's network traffic, shown by `status -vv` as NET. A small per-packet cost (a BPF program on the app's sockets). |
| `MemoryAccounting` | yes | `yes`, `no` (on with cgroup v2) | Tracks the app's memory use, behind MEM, MEMPEAK and SWAP. `MemoryMax` and `MemoryHigh` turn it on themselves; `no` leaves those columns blank. |
| `TasksAccounting` | yes | `yes`, `no` (`yes`, the host's `DefaultTasksAccounting`) | Counts the app's threads and processes, shown by `status -vv` as TASKS, and needed for `TasksMax`. Negligible cost. |

## Dangerous directives

xctrl sets any directive in the allow list, and can then be set via an app `.conf` or `magaox.conf` 
The following are not recommended to be included to the allow list: 

| Directives | Why they are dangerous |
|---|---|
| `ExecStart`, `ExecStartPre`, `ExecStartPost`, `ExecStop`, `ExecStopPost`, `ExecReload`, `ExecCondition` | run any command; a `+` prefix runs it as root, so a proclist editor could become root |
| `User`, `Group`, `DynamicUser`, `SupplementaryGroups`, `PAMName` | change who the app runs as, e.g. root |
| `AmbientCapabilities`, `CapabilityBoundingSet`, `SecureBits`, `NoNewPrivileges` | give the app privileges |
| `StandardInput`, `StandardOutput`, `StandardError` (`file:...`), `TTYPath`, `PIDFile`, `RootDirectory`, `RootImage`, `BindPaths`, `ReadWritePaths`, `LoadCredential`, `StateDirectory`, `LogsDirectory`, `PermissionsStartOnly`, `RootDirectoryStartOnly` | make systemd open, create or mount files and paths as root, e.g. overwrite any file |
| `FailureAction`, `SuccessAction`, `StartLimitAction`, `JobTimeoutAction` | act on the whole host, e.g. reboot it |
| `Type`, `NotifyAccess`, `ExecStart`, `User` | set by xctrl itself, setting them alters system behavior |

## Directives that can not be used

The apps ignore the `[systemd]` section in their `.conf` files- only `xctrl` reads it. A key that can not be 
used is a warning, and the app is registered without it, so with the role's value or systemd's default:

```
warning: [systemd] runtimeMaxSec directive for maths_CO2 not in systemd-directives allow list; ignoring directive
warning: [systemd] fooSec directive for maths_CO2 does not exist on this version of systemd; ignoring directive
warning: [systemd] WatchdogSec = ten for maths_CO2 is an invalid value (systemd: Failed to parse sec value, ignoring: ten); ignoring directive
```

`sync` also warns about entries in the allow list that this systemd version does not have. Without `systemd-analyze`,
`sync` warns that values are not checked, and systemd ignores any it can not use when it loads the units. Only a
missing executable or missing `.conf` keeps an app from being registered. An empty `[systemd]` will use the defaults.

Another valid example `.conf`:

```
[systemd]
timeoutStartSec = 180
watchdogSec = 20
restart = on-failure
killSignal = SIGINT
memoryMax = 4G
limitMEMLOCK = infinity
```

# Commands

Any user can run `xctrl`. It is installed setuid root, and decides from who ran it what it does for them:

- **Looking** (`status`, `peek`): anyone. `inspect` follows the journal as the caller, so it needs `sudo` or
  membership in group `systemd-journal` or `adm`; `peek` shows the last few lines of the binary log (trimmed 
  `logdump`).
- **Starting and stopping** registered apps (`start`, `stop`, `startup`, `shutdown`, `restart`): operators, meaning
  root, `xsup` and members of group `magaox`. `xsup` can start a disabled (`#!`) app by hand.
- **Changing what is registered or enabled** (`sync`, `add`, `enable`, `disable`, `delete`, `boot`, `clean`): editors,
  meaning root (e.g. through `sudo`) or a user who may write the role's proclist. The config checkout is normally
  group `magaox-dev` writable, so its members qualify. `xsup` who is not able to write the proclist, would get
  an error running these, for example:

  ```
  error: cannot enable camsci1 as user xsup: enable needs write access to /opt/MagAOX/config/proclist_ICC.txt (group magaox-dev), or sudo
  ```

- **Changing the allow list**: root only, with `sudo`.

The proclist and the apps' `.conf` files are protected only by their own permissions, so they should not be writable
by regular users.

xctrl gives up root as soon as it starts: it runs as the caller, and reads the proclist, `magaox.conf` and the apps'
`.conf` files with the caller's permissions. It takes root back only for a moment, to open its log, to write or remove
a generated file (only the role's template, target, links and `magaox-<role>-app@NAME.service.d/override.conf`), and
to run the `systemctl` commands that change something. Files it writes are owned by root:root. `status`, `peek`,
`inspect` and `--help` give up root for good. This guards against mistakes in what xctrl parses and builds, but does
not make it safe against a memory-safety bug as root can still be taken back while it runs.

| Who                         | Command                | What it does                                                             |
|-----------------------------|------------------------|--------------------------------------------------------------------------|
| anyone                      | `status [NAME...]`     | Every registered app, one line each, `name: state (pid: N)`, colored and sorted by state: running green, manually started (running with autostart off) blue, disabled (`#!`, not running) yellow, not started cyan, starting/stopping magenta, dead red. `-v` for verbose options adds a table with autostart, restarts, uptime, seconds since the last watchdog notification, watchdog timeout (WATCHDOG), the time allowed from start to `READY=1` (WATCHSTARTUP, `TimeoutStartSec`; `none` for an app with the `-` prefix), CPU % now, memory and GPU memory. `-vv` shows each app in detail instead, see "Status in detail" below. With names, only those apps. `-q` for quiet hushes warnings and is a usable option with all other commands. It does not hush errors. |
| anyone                      | `peek [NAME...]`       | State and the last `logdump` lines of the apps (`-n LINES`, default 10), with the console output of an app that is not running. |
| anyone                      | `inspect NAME`         | Follow the app's console output. `journalctl` on the .service will show similar output. |
| xsup, group magaox          | `startup [NAME...]`    | Start the INDI server, then the apps enabled for automatic startup; with names, start those apps, the INDI server first. An editor's `startup` syncs first if the proclist or a `.conf` changed. |
| xsup, group magaox          | `start NAME...`        | Start apps, enabled or not. The sentinel supervises them either way. An editor's `start` syncs first, as `startup` does, so a new app can be started at once. |
| xsup, group magaox          | `stop NAME...`         | Stop apps. They stay stopped until started again: systemd does not restart an app that was stopped on purpose, but `startup` or a reboot with `boot on` starts enabled ones. |
| xsup, group magaox          | `shutdown NAME...\|--all` | As `stop`; `--all` stops every running app of the role, enabled or not, then the INDI server. |
| xsup, group magaox          | `restart NAME...\|--all` | Restart apps; `--all` is `shutdown --all` then `startup`.              |
| editors                     | `sync`                 | Bring systemd in line with the proclist and the `.conf` files: register new apps, rewrite the drop-ins of apps whose executable, `-` prefix or `[systemd]` settings changed, and set autostart from `#!`. Every app needs its `NAME.conf`, even an empty one, or it is not registered. Disabled apps (`#!`) are registered but not enabled: `start NAME` runs them, `startup` does not. Apps no longer in the proclist are unregistered, unless they are running: those are kept, with a warning to stop them first, but their autostart is turned off. Starts and stops nothing: an app newly disabled (`#!`) keeps running, with autostart off; a running app gets new settings when it is restarted. |
| editors                     | `add NAME EXECUTABLE`  | Add the app to the proclist, disabled (`#!NAME EXECUTABLE`), and register it, to start by hand or `enable`. It needs `NAME.conf`, and must not be in the proclist already; otherwise nothing changes. `add -- -NAME EXECUTABLE` adds an app without a watchdog. |
| editors                     | `enable NAME...\|--all` | Autostart on: remove the app's `#!` in the proclist, or add it, and register it if needed. `--all` enables every app in the proclist and every registered app. Does not start them. |
| editors                     | `disable NAME...\|--all` | Autostart off: disable the app with `#!` in the proclist. It stays registered, to start by hand. `--all` disables every app. Does not stop them. |
| editors                     | `delete NAME...\|--all` | Remove the app's lines from the proclist, stop it and unregister it. `--all` empties the role's proclist of apps, keeping `#` comments, and unregisters every app. |
| editors                     | `boot on\|off`         | Start the role's enabled apps at boot, or not. Off is the default.        |
| editors                     | `clean ROLE`           | Unregister the apps another role has registered on this host, e.g. after switching `MAGAOX_ROLE`. See "Other roles on the same host". |

For example, to take an app out and put it back later:

```
xctrl delete maths_CO2            # stopped, out of the proclist and unregistered; maths_CO2.conf stays
xctrl add maths_CO2 magAOXMaths   # back as #!maths_CO2 magAOXMaths, registered, autostart off
xctrl start maths_CO2             # run it now
xctrl enable maths_CO2            # and at every startup
```

If the proclist differs from what is registered, e.g. after editing it by hand, `status`, `start`, `startup` and
`restart` warn, naming the apps that are not registered, registered but no longer in the proclist, or have a
different autostart (`#!`), watchdog (`-`) or executable:

```
warning: /opt/MagAOX/config/proclist_CO4.txt differs from what is synced with systemd; not registered: maths_new; registered, no longer in the proclist: maths_old; autostart (#!), watchdog (-) or executable changed: camsci1
warning: xctrl sync applies it, by a user who can edit the proclist
```

`add`, `enable`, `disable` and `delete` change the registration along with the proclist, so they cause no warning. 
An app removed from the proclist while running stays registered until it is stopped; `status` and `sync` say so. 
`sync` also turns its autostart off, so neither `startup` nor a reboot with `boot on` starts it again, and does the
 same for a running app newly disabled (`#!`), without stopping either:

```
warning: camsci1 removed from proclist but still running, so still registered; stop it first (xctrl stop camsci1), then xctrl sync unregisters it
camsci1: autostart turned off (now removed from proclist); however the app is still running.
```

or after `disable` while running:
```
camsci1: autostart turned off (now #! disabled in proclist); however the app is still running.
```

The role comes from `-r ROLE`, `MAGAOX_ROLE`, or `/etc/profile.d/magaox_role.sh`, since `sudo` can drop the
environment.

An operator's `start`, `startup` or `restart`, e.g. by `xsup`, starts an app with its registered settings. If its
`.conf` or `magaox.conf` changed since the last sync, `xctrl` warns, as only an editor's `sync` applies them; an
editor's `start` and `startup` sync first, so the app starts with the new settings:

```
warning: maths_CO4 starts with its synced settings; WatchdogSec=20 from maths_CO4.conf is not synced yet (synced: 10); xctrl sync, by a user who can edit the proclist, applies them
```

`status` also warns about running apps whose settings differ from what `sync` would write now, directive by
directive, naming where each comes from and, for a setting that is ignored now, why. Each difference is shown once,
with every running app it affects; apps that are not running get the synced settings when they start. `status`
also shows the `[systemd]` settings of running apps that are ignored, as `sync` does:

```
warning: MemoryMax=1G from magaox.conf is not synced yet; running with the synced settings: isCO2 maths_a; xctrl sync, then xctrl restart isCO2 maths_a, applies it
warning: WatchdogSec=20 from maths_a.conf is not synced yet (synced: 10); running with the synced settings: maths_a; xctrl sync, then xctrl restart maths_a, applies it
warning: MemoryMax=1G is synced, but no longer set in magaox.conf or the app's .conf; running with the synced settings: isCO2 maths_a; xctrl sync, then xctrl restart isCO2 maths_a, applies it
warning: [systemd] MemoryMax directive for magaox.conf not in systemd-directives allow list; ignoring directive
warning: MemoryMax=1G is synced, but magaox.conf's MemoryMax = 1G is ignored now: not in systemd-directives allow list; running with the synced settings: isCO2 maths_a; xctrl sync, then xctrl restart isCO2 maths_a, applies it
warning: maths_CO4: runs with settings registered before it started (watchdog 2s, now 0.5s); xctrl restart maths_CO4 applies the new ones
```

The last is an app synced again while it kept running: systemd fixes the settings when an app starts, so only a
restart applies them.

The generated files under `/etc/systemd/system` are readable by everyone (files 0644, directories 0755, whatever the
caller's umask), so any user can compare them.

## Status in detail: `status -vv`

`xctrl status -vv [NAME...]` shows each app, or only the apps named, as a block of lines instead of a table row:
what `status -v` shows, then what its processes and cgroup say about how it runs. It takes about a quarter of a
second longer than `-v` (a second more with NVIDIA GPUs), as rates are measured over that time. Apps that are not
running show only the first lines and CORES.

```
maths_a: running (pid: 329)
  AUTOSTART    enabled
  RESTARTS     2
  LAST         watchdog: dumped core (SIGABRT)
  UPTIME       1234 s
  WATCHDOG     10s, last ping 0.6 s ago
  WATCHSTARTUP 2min
  TASKS        12 threads in 1 process
  CPU          3.2%
  RTPRIO       fifo 90 (2 of 12 threads real-time)
  THROTTLED    0 times, 0.0 s
  PSI          cpu 0.00%, memory 0.00%, io 0.00% of the last 10 s stalled
  INVCS        1234 involuntary context switches (5.0/s)
  MEM          10.0 MiB
  MEMPEAK      50.0 MiB
  LOCKED       0.0 MiB
  SWAP         0.0 MiB
  MAJFLT       12 major page faults (0.0/s)
  OOM          0 kills, 0 times at MemoryMax, 0 times at MemoryHigh
  FDS          23 of 1024
  GPU          GPU 0: 512 MiB, cores (SM) 34%, memory 5%
  IO           read 1.0 MiB, write 3.0 MiB
  NET          - (IPAccounting off)
  CORES        2
```

| Line | Source | What it tells you |
|---|---|---|
| AUTOSTART, RESTARTS, UPTIME, WATCHDOG, WATCHSTARTUP, CPU, MEM | as `status -v` | See the `status` command. WATCHDOG adds the time since the last `WATCHDOG=1`. |
| LAST | systemd `Result`, `ExecMainCode`, `ExecMainStatus` | Why the app last stopped: `watchdog`, `oom-kill`, `exit-code` and its status, `signal` and which, `timeout`, `start-limit-hit`, or `success`. |
| TASKS | systemd `TasksCurrent`, else `/proc` | Threads and processes; a count that keeps rising is a thread leak. |
| RTPRIO | `/proc/PID/task/*/stat` | The highest real-time priority among the app's threads, its policy, and how many threads are real-time. Confirms the app's `threadPrio` settings took effect. |
| THROTTLED | cgroup `cpu.stat` | Times, and time, the app was held back by `CPUQuota`; `0` without a quota. |
| PSI | cgroup `cpu.pressure`, `memory.pressure`, `io.pressure` ("some avg10") | Percent of the last 10 s some of the app's threads were stalled waiting for CPU, memory or disk. The best single sign an app is starved. |
| INVCS | `/proc/PID/task/*/status` `nonvoluntary_ctxt_switches` | Times the app's threads were preempted, in total and per second now. Real-time threads should see few; many mean a shared core or a wrong priority. |
| MEMPEAK | systemd `MemoryPeak`, else cgroup `memory.peak` | Highest memory use since the app started; for sizing `MemoryMax` and spotting leaks. |
| LOCKED | `/proc/PID/status` `VmLck` | Memory locked in RAM; confirms `mlock` and `LimitMEMLOCK` took effect. |
| SWAP | systemd `MemorySwapCurrent`, else cgroup `memory.swap.current` | Memory in swap; any swap hurts real-time latency. |
| MAJFLT | cgroup `memory.stat` `pgmajfault`, else `/proc/PID/stat` | Major page faults, where the app waited for memory to be read back from disk, in total and per second now. Real-time loops should see none. |
| OOM | cgroup `memory.events` | Times the kernel killed a process of the app for lack of memory, and times it reached `MemoryMax` or was throttled at `MemoryHigh`. |
| FDS | `/proc/PID/fd`, systemd `LimitNOFILESoft` | Open files and sockets, and the limit; a count that keeps rising is a leak. Only root and `xsup` may count them: `-` for others. |
| GPU | `nvidia-smi --query-compute-apps`, `nvidia-smi pmon` | GPU memory, which GPUs, and the app's use of their cores (SM) and memory bandwidth, if the host has NVIDIA GPUs. |
| IO | systemd `IOReadBytes`, `IOWriteBytes` | Disk read and written, if the app has `IOAccounting = yes` in `[systemd]`; else `- (IOAccounting off)`. |
| NET | systemd `IPIngressBytes`, `IPEgressBytes` | Network traffic, if the app has `IPAccounting = yes`; else `- (IPAccounting off)`. |
| CORES | `coredumpctl` | Core dumps systemd-coredump keeps for the app. Reading them needs `sudo` or group `systemd-journal`, else `-`. |

Everything is read from systemd, `/proc` and the cgroup files, none needs root (but FDS and CORES, above), and
nothing is changed. `-` means a value is not known, e.g. on a host without cgroup v2 pressure files.

## Other roles on the same host

A host can have the apps of several roles registered, e.g. after switching `MAGAOX_ROLE`. `xctrl` works on one role at
a time, but finds the others from their drop-ins and from systemd's
`magaox-<role>-app@NAME.service` units. `startup`, `start` and `status` warn about apps of another role still running:

```
warning: 4 app(s) of role AOCTest still running: isAOCTest tcsi sysMonAOC labCool; xctrl -r AOCTest shutdown --all stops them
```

`status` also warns about another role whose target starts at boot (`xctrl -r ROLE boot on`) with apps enabled, as
they would start after a reboot alongside, and perhaps in conflict with, the current role's:

```
warning: role AOCTest starts 2 app(s) at boot, which may conflict with role AOC after a reboot; xctrl -r AOCTest boot off stops that
```

`sync` first lists every other role, as a warning if any of its apps are running, then the current one:

```
warning: role AOCTest: 5 app(s) registered, 4 running
apps of another role are registered: AOCTest; sudo xctrl clean ROLE unregisters them
Current role: AOC: 0 app(s) registered, 0 running
```

`xctrl clean ROLE` unregisters the apps of another role, e.g. `sudo xctrl clean CO3` on a host now running role
`CO4`. Like `sync`, it needs `sudo` or write access to the current role's proclist. The role is matched in any case,
and tab completion offers the roles that have apps registered. Without a role, or with one that has none, it lists
them:

```
error: clean needs the role whose apps to unregister, e.g. xctrl clean ROLE; roles with apps registered: CO2 CO3
```

It never stops an app. A running app of that role stays registered, with its autostart turned off, until it is
stopped (`xctrl -r CO3 stop NAME` or `xctrl -r CO3 shutdown --all`) and `clean` is run again:

```
role CO3: unregistered isCO3 maths_b
warning: maths_a of role CO3 is still running, so still registered, with autostart off; stop it first (xctrl -r CO3 stop maths_a), then xctrl clean CO3 unregisters it
```

Once no app of the role is left, its template and target are removed too, and it no longer starts at boot:

```
role CO3: unregistered maths_a; the role is removed from systemd
```

`clean` does not touch the role's proclist or `.conf` files, so `xctrl -r CO3 sync` registers its apps again.
It refuses the current role: `sync` and `delete` change that one.

Stopping and disabling are separate: `stop`/`shutdown` never change what starts automatically, and
`enable`/`disable` never start or stop anything. The proclist always says what starts automatically: `enable`,
`disable`, `add` and `delete` edit the app's lines in it, leaving the rest of the file as it is, so the next `sync`
keeps their effect. Editing the proclist by hand and running `xctrl sync` does the same.

An app that stops sending `WATCHDOG=1` within `watchdogSec` gets SIGABRT (with a core dump) and is restarted per its
`restart` policy. `restart NAME` does not restart the INDI server: apps reconnect to it through the control FIFO.

After the start limit (`startLimitBurst` starts within `startLimitIntervalSec`) an app is left failed;
`xctrl start NAME` clears that and tries again.

# Tab completion

`make install` also installs `xctrl.bash-completion` as `/usr/share/bash-completion/completions/xctrl`, and
`/etc/profile.d/xctrl_completion.sh`, which loads it in every bash login shell. So completion works for every user
in a new login shell, e.g. a new ssh session or `su - USER`, whether or not their `~/.bashrc` enables the
`bash-completion` package. In a shell opened before the install, `source /etc/profile.d/xctrl_completion.sh`.
`xctrl <TAB>` lists the commands, and `xctrl start AOC<TAB>` completes, or lists, the registered apps of the role
starting with `AOC`; likewise for every command that takes app names, also after `sudo`. `enable`, `disable` and
`delete` also offer the apps in the proclist, `add` the apps with a `.conf` not yet in the proclist and then the
executables, `boot` on and off, `clean` the other roles with apps registered, and `-r` the roles with a proclist. The role is the one xctrl would use: `-r`, else
`MAGAOX_ROLE`, else `/etc/profile.d/magaox_role.sh`. Names come from the apps' drop-ins and the proclist, never from
systemd, so completion is instant.

# Output and logging

Messages are colored on a terminal (unless `NO_COLOR` is set): errors red, as `error: ...`, warnings yellow, as
`warning: ...`, the `systemctl` commands xctrl runs blue, as `+ systemctl ...`, and completed changes green.
Errors and warnings go to stderr, the rest to stdout. `-q` (`--quiet`) leaves warnings off the console, showing the
normal output and errors only, e.g. `xctrl status -vq`; warnings are still logged. Single-letter flags combine: `-vq`
is `-v -q`.

The journal lines that `peek` and `inspect` show are colored as `journalctl` colors them, warnings yellow and errors
red, on a terminal and unless `NO_COLOR` is set.

Every command except `status`, `peek` and `inspect` is also logged, with all its messages, timestamped, in the
standard MagAO-X binary log format, so it reads like any app's log:

```
logdump xctrl
```

The log is `/opt/MagAOX/logs/xctrl/YYYY_MM_DD/xctrl_<timestamp>.binlog`: one file per day, appended to by every
run, and a new one if it passes the usual 10 MB. Each run starts with its command line and the user who ran it;
`systemctl`'s own output and each command's success or failure are logged too. xctrl, setuid root, opens the log
as root, so every user's commands go to the same file, which, like its directories, is
owned by `xsup` and group `magaox` and readable by everyone. Entries are standard `text_log`s, written with the
flatlogs format and the `text_log` code and schema generated by the libMagAOX build, so `make` in `utils/xctrl`
needs libMagAOX built first.

# Testing without systemd

`--dry-run` prints the files and `systemctl` commands instead, and logs nothing; with `--top DIR`, xctrl logs under `DIR/logs`, as the calling user. `--sysroot DIR --top DIR` writes the units under
`DIR/etc` from a test MagAO-X tree, reads the allow list from `DIR/etc/magaox`, and runs only the `systemctl --root` commands that work offline (enable,
disable). Check the generated units with
`SYSTEMD_UNIT_PATH=DIR/etc/systemd/system: systemd-analyze verify magaox-<role>-app@NAME.service`.
