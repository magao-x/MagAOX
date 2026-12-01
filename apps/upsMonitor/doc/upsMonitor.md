# UPS monitor

`upsMonitor` polls the local NUT server with the read-only `upsc` client from the `nut-client` package. It records UPS measurements and reports power, UPS fault, and communication transitions through the standard MagAO-X logs and INDI messages.

## Instance configuration

Use one app instance per UPS. Install and verify NUT first. [NUT installation and recovery](nut-apcmicrolink-install.md).

| Host and profile | Instance | `ups.target` |
|---|---|---|
| RTC | `upsMonRTC` | `smc1500@localhost` |
| AOC in the lab | `upsMonAOC` | `smx3000@localhost` |

For example, `upsMonRTC.conf` can contain:

```ini
[ups]
target=smc1500@localhost
upsc=/usr/bin/upsc
interval=2
timeout=1
```

`target` is required. The example shows the defaults for the absolute `upsc` path, poll interval in seconds, and per-query timeout in seconds. `telemeter.maxInterval` controls the periodic telemetry interval in seconds and defaults to 10. The first sample, status and alarm transitions, and changes in field availability also produce telemetry records.

## Spoken alerts

Add this reaction to the active `audibleAlerts` personality TOML when enabling the RTC instance:

```toml
[[react]]
indi_id = "upsMonRTC.power_event.event"

[[react.transition]]
value = "on_battery"
actions = [{ type = "speak", text = "RTC you pee us is on battery" }]

[[react.transition]]
value = "ac_restored"
actions = [{ type = "speak", text = "RTC UPS ac power restored" }]
```

Edit each `text` independently to tune pronunciation. Use the `audibleAlerts.reload_personality` request to apply the change. Communication loss and recovery are reported through logs and INDI messages. Speech follows confirmed battery and AC restoration events.

## Reading telemetry

```bash
logdump --dir=/opt/MagAOX/telem --ext=.bintel upsMonRTC
```

An unavailable poll has an error string. A successful poll displays the supported measurements with units, including a measured zero. Optional measurements such as AOC battery runtime appear when NUT supplies them. Battery transfer totals are logged when they change.
