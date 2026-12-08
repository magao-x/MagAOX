# APC UPS monitoring with NUT and USB Microlink

Working installation documented 2026-11-29; updated 2026-11-30 with RTC communications recovery. Both hosts use the distribution-packaged NUT server and a locally built `apcmicrolink` driver. Monitoring only: no automatic host shutdown.

## Host-specific settings

| Setting | RTC | AOC |
|---|---|---|
| Hostname | exao2 | exao1 |
| OS | Rocky Linux 9 | Fedora |
| UPS | APC SMC1500-2UC | APC Smart-UPS X 3000 |
| NUT device name | `smc1500` | `smx3000` |
| USB vendor/product | `051d:0003` | `051d:0003` |
| USB serial | `3S1930X11008` | `AS2405336788` |
| Firmware ID | 1018 | 1003 (01003) |
| Working firmware | 18.2 | 08.1 (original) |
| Packaged NUT version | 2.8.2 | 2.8.5 |
| Rated real/apparent power | 900 W / 1440 VA | 2700 W / 2880 VA |

Both use NUT development commit `61b83b635` (driver 0.07). Standard `usbhid-ups` works but does not report load on either UPS.

## 1. Install packages and build dependencies

Avoid upgrading OpenSSL/OpenSSH: installing `openssl-devel` on RTC previously caused an SSH/OpenSSL version mismatch. On Rocky 9, EPEL must already be available. Review the proposed transaction before accepting; do not use `-y`.

```bash
sudo dnf install --exclude='openssl*' --exclude='openssh*' \
    nut nut-client gcc gcc-c++ make git autoconf automake \
    libtool libusb1-devel pkgconf-pkg-config
sudo /usr/sbin/sshd -t
```

## 2. Firmware prerequisites

- **RTC:** Firmware 03.5 failed Microlink descriptor discovery. Upgrade path verified: 03.5 → 04.1 with APC Firmware Upgrade Wizard 4.2.1, then 04.1 → 18.2 with the newer wizard (4.3.8). Disconnect/reconnect USB between wizard attempts; the newer wizard initially could not communicate with the old firmware. Standard HID still did not provide load after the upgrade, but Microlink worked.
- **AOC:** Firmware 08.1 worked without an upgrade.

Firmware upgrades require a maintenance window and safe shutdown of protected equipment. Use official APC firmware for the correct device ID. [APC Firmware Upgrade Wizard](https://www.se.com/us/en/faqs/FA279197/).

## 3. Build the development driver

As the normal user:

```bash
mkdir -p ~/Source
cd ~/Source
git clone https://github.com/networkupstools/nut.git
cd nut
git checkout 61b83b635
./autogen.sh
./configure \
    --prefix=/opt/nut-dev \
    --sysconfdir=/opt/nut-dev/etc \
    --with-user=nut --with-group=nut \
    --with-usb --without-ssl --without-openssl --without-nss \
    --with-drivers=apcmicrolink,usbhid-ups
make -j$(nproc)
ldd drivers/apcmicrolink
```

Check for missing libraries. The SSL-disabled build was used on AOC; RTC's original successful build included OpenSSL dependencies. No need to install the entire development NUT stack.

## 4. Configure and test (optional for an already validated installation)

Set the shell variable for the host being configured:

```bash
UPS=smc1500  # RTC; use UPS=smx3000 on AOC
sudo systemctl mask --now nut-monitor.service
sudo systemctl stop "nut-driver@${UPS}.service"
sudo mkdir -p /opt/nut-dev/{etc,var/state}
sudo chown nut:nut /opt/nut-dev/var/state
```

Use the corresponding stanza from step 6 in `/opt/nut-dev/etc/ups.conf`. Then, from `~/Source/nut`:

```bash
sudo env NUT_CONFPATH=/opt/nut-dev/etc \
    NUT_STATEPATH=/opt/nut-dev/var/state \
    ./drivers/apcmicrolink -a "$UPS" -DDDDD \
    -x showinternals=yes -x showunmapped=yes -x hid_fallback=no \
    2>&1 | tee "/tmp/apcmicrolink-${UPS}.log"
```

Look for `session_established`, `descriptor_ready`, `auth_sent`, `authentication accepted`, and valid `ups.load` / `ups.realpower` / `ups.power` readings. Stop with Ctrl+C before installing. Debug logs may contain device authentication data; redact before sharing.

## 5. Install only the driver binary

From `~/Source/nut`, with the test driver and packaged HID driver stopped:

```bash
DRIVERDIR=$(dirname "$(rpm -ql nut | grep '/usbhid-ups$' | head -1)")
echo "$DRIVERDIR"
# Verify the directory is correct before installing.
sudo install -o root -g root -m 0755 \
    drivers/apcmicrolink "$DRIVERDIR/apcmicrolink"
sudo restorecon -v "$DRIVERDIR/apcmicrolink"
ldd "$DRIVERDIR/apcmicrolink"
```

## 6. Configure packaged NUT

Rocky and Fedora use `/etc/ups/`, not `/etc/nut/`. Back up any existing configuration before editing. Preserve unrelated UPS stanzas/settings.

`/etc/ups/ups.conf` — RTC:

```ini
[smc1500]
    driver = apcmicrolink
    port = auto
    vendorid = 051d
    productid = 0003
    serial = 3S1930X11008
    desc = "APC Smart-UPS C 1500"
    hid_fallback = yes
```

`/etc/ups/ups.conf` — AOC:

```ini
[smx3000]
    driver = apcmicrolink
    port = auto
    vendorid = 051d
    productid = 0003
    serial = AS2405336788
    desc = "APC Smart-UPS X 3000"
    hid_fallback = yes
```

Keep `productid = 0003` even if Microlink telemetry reports a different product ID. Production configuration does not need `showinternals` or `showunmapped`.

Both hosts, `/etc/ups/nut.conf`:

```ini
MODE=netserver
```

Both hosts, `/etc/ups/upsd.conf` (local access only):

```ini
LISTEN 127.0.0.1 3493
```

Do not configure privileged UPS-control users in `/etc/ups/upsd.users`. Keep `nut-monitor.service` masked. This disables NUT automatic host shutdown; other independent shutdown software must also be absent.

## 7. USB permissions and systemd paths

Apply packaged udev rules (needed on RTC after installing NUT with UPS already connected):

```bash
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb --action=change
sudo udevadm settle
```

If access is still denied, inspect `lsusb -d 051d:0003`, the corresponding `/dev/bus/usb/` node, the packaged NUT udev rules and `id nut`. Only if necessary, add `/etc/udev/rules.d/99-nut-apc.rules`:

```udev
SUBSYSTEM=="usb", ATTR{idVendor}=="051d", ATTR{idProduct}=="0003", MODE="0660", GROUP="nut"
```

Reapply udev rules afterward. On RTC, the packaged rule sets `root:dialout` with mode `0664`; the `nut` user belongs to `dialout`, and writable access was verified. No custom rule is needed there.

The locally compiled driver needs the packaged configuration and socket paths. Verify the state directory first:

```bash
cat /usr/lib/tmpfiles.d/nut-common-tmpfiles.conf
```

For `/run/nut` (the path used in the working setup), with `UPS` set as in step 4:

```bash
sudo mkdir -p "/etc/systemd/system/nut-driver@${UPS}.service.d"
sudo tee "/etc/systemd/system/nut-driver@${UPS}.service.d/local-paths.conf" >/dev/null <<'CONF'
[Service]
Environment=NUT_CONFPATH=/etc/ups
Environment=NUT_STATEPATH=/run/nut
Environment=NUT_ALTPIDPATH=/run/nut
CONF
```

## 8. Start and enable persistent monitoring

```bash
sudo systemctl mask --now nut-monitor.service
sudo systemctl daemon-reload
sudo systemctl enable nut-driver-enumerator.service
sudo systemctl restart nut-driver-enumerator.service
sudo systemctl daemon-reload
sudo systemctl enable "nut-driver@${UPS}.service" nut-server.service
sudo systemctl enable --now nut.target nut-driver.target
sudo systemctl start "nut-driver@${UPS}.service"
sudo systemctl restart nut-server.service
sudo systemctl daemon-reload
```

**Both targets must be enabled.** RTC initially failed after reboot because `nut.target` and `nut-driver.target` were disabled even though the individual services were enabled. Enabling both restored monitoring.

## 9. Verify

```bash
upsc "${UPS}@localhost"
systemctl is-enabled nut.target nut-driver.target \
    nut-driver-enumerator.service "nut-driver@${UPS}.service" \
    nut-server.service nut-monitor.service
systemctl is-active "nut-driver@${UPS}.service" nut-server.service nut-monitor.service
```

Expected enablement: five `enabled`, then `masked`. Expected active states: `active`, `active`, `inactive`. The enumerator is a one-shot service and need not remain running.

Check telemetry for `driver.name: apcmicrolink`, `driver.flag.allow_killpower: 0`, `experimental.microlink.diag.auth_status: 0x0001`, `experimental.microlink.diag.hid_fallback.active: 0`, and valid `ups.load`, `ups.realpower`, and `ups.power`. `battery.runtime` is optional. The saved AOC capture from line power omits it.

Live monitoring:

```bash
watch -n 2 "upsc ${UPS}@localhost 2>/dev/null | grep -E '^(ups\.(load|power|realpower|temperature|status)|battery\.(charge|runtime)):'"
```

Troubleshooting:

```bash
sudo journalctl -b -u "nut-driver@${UPS}.service" -u nut-server.service --no-pager
```

`Connection refused` usually means `upsd` is not listening; `Driver not connected` means the server is available but the driver/socket is not. Check parent targets, service state, USB permissions and socket paths. RTC automatic startup was subsequently verified across reboots, but Microlink communication failed after one later reboot (see step 10). Repeat verification after normal reboots on both hosts.

## 10. Recover RTC from `Error: Data stale`

Observed 2026-11-30 on RTC (SMC1500, firmware 18.2, driver commit `61b83b635`). The failure first appeared during startup after a host reboot on November 29. The USB device remained visible and writable, standard HID feature reads worked, but Microlink session establishment failed. AOC remained operational.

### Confirmed recovery (physical USB disconnect)

1. Stop the RTC driver:

   ```bash
   sudo systemctl stop nut-driver@smc1500.service
   ```

2. Physically unplug **only the UPS USB data cable**, leave it disconnected for approximately 30 seconds, then reconnect it. Do not disconnect AC, battery, or protected equipment.
3. Restart the driver (required after reconnecting):

   ```bash
   sudo udevadm settle
   sudo systemctl start nut-driver@smc1500.service
   ```

4. After initialization, verify full telemetry:

   ```bash
   upsc smc1500@localhost | grep -E '^(ups\.(load|realpower|power|status)|experimental\.microlink\.diag\.(auth_status|hid_fallback\.active)):'
   ```

   Expect valid load/power readings, authentication status `0x0001`, and HID fallback inactive (`0`). If `WAIT` persists or `Data stale` returns, collect logs before further changes.

### Diagnosis and limitations

```bash
sudo journalctl -b -u nut-driver@smc1500.service -u nut-server.service --no-pager
lsusb -d 051d:0003
```

| Recovery attempted | Result on RTC |
|---|---|
| Driver restart | Failed |
| Host reboot | Failed |
| USB sysfs unbind/rebind | Failed |
| USB device reset (`USBDEVFS_RESET`) | Failed |
| Standard HID test followed by Microlink restart | Failed to restore Microlink |
| Physical USB disconnect/reconnect followed by driver restart | Successful |

During the failure, Microlink could open USB, claim the interface and discover its tunnel (IN report `0x89`, OUT report `0x90`), but repeated initialization transmissions yielded no decoded records. The standalone packaged `usbhid-ups` driver could still read battery charge and other standard HID features. `hid_fallback = yes` did **not** prevent stale data in this case.

A persistent UPS communications/session state is suspected, but the precise cause and recurrence conditions remain unconfirmed. No UPS output power interruption or full logic reset was needed. A remotely controllable USB hub that actually switches VBUS (e.g., via `uhubctl`) is a potential remote recovery option, not yet tested. Do not reset shared USB controllers or power-cycle the UPS as a routine recovery action. If physical disconnection is unavailable or fails, consider the packaged HID rollback below for basic monitoring; load telemetry will be unavailable. Keep `nut-monitor.service` masked throughout.

## Rollback

Stop the Microlink driver, change its `driver` setting in `/etc/ups/ups.conf` back to `usbhid-ups`, remove `hid_fallback`, and remove only the custom `local-paths.conf` drop-in. Then:

```bash
sudo systemctl stop "nut-driver@${UPS}.service"
# Make the configuration changes described above while stopped.
sudo systemctl daemon-reload
sudo systemctl restart nut-driver-enumerator.service
sudo systemctl daemon-reload
sudo systemctl start "nut-driver@${UPS}.service"
sudo systemctl restart nut-server.service
```

Keep the monitor masked. The packaged HID driver and server were not overwritten. Keep the source checkout at the known working commit until a packaged Microlink driver is available.
