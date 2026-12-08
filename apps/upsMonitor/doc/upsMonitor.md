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

## Live INDI readings

Each numeric telemetry field has a read-only Number property with one element, `current`. For the AOC example, remaining runtime in seconds is `upsMonAOC.battery_runtime.current`. A value of `-1` means runtime is unavailable, including before the first poll.

| Number properties | Units |
|---|---|
| `battery_charge`, `load` | % |
| `battery_runtime` | s |
| `battery_temperature`, `temperature` | °C |
| `battery_voltage`, `input_voltage`, `output_voltage` | V |
| `input_frequency`, `output_frequency` | Hz |
| `output_current` | A |
| `real_power`, `apparent_power` | W, VA |

The Number properties use `Ok` for a present reading, `Idle` before the first poll or for a missing field in a usable poll, and `Alert` when the poll failed. Missing values are represented by `-1`. Use the property state to distinguish a valid subzero temperature.

The read-only `ups_status` Text property contains `status`, `alarm`, `input_quality`, `battery_lifetime_status`, `self_test_result`, and `error`. Unavailable text fields are empty, and a failed poll populates `error` and sets the property to `Alert`. Changed readings are published at the poll interval.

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
