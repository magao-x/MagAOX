# GUImagic

**GUI window management for MagAO-X**

GUImagic manages the positioning, visibility, and launching of MagAO-X instrument GUIs on Linux desktops. It supports KDE Wayland and X11, with configurable GUI matching, saved layouts, groups, and keyboard shortcuts.

**Version:** 0.1.0 (2026-11-26)

## Requirements

- Linux and Python 3.9+ (standard library only).
- MagAO-X instrument GUI applications.
- **KDE Wayland:** kdotool >= 0.2.3.
- **X11:** xdotool and xprop; wmctrl is additionally required for closing windows.
- **Optional:** KDialog or rofi for interactive selectors.

## Installation

From the MagAO-X source tree, enter the GUImagic directory and install the command in your Python environment.

```bash
cd /opt/MagAOX/source/MagAOX/gui/scripts/guiMagic
python3 -m pip install .
```

A regular install includes the man page, Konsole layouts and stylesheets. For development, `python3 -m pip install -e .` reads assets directly from the checkout. Use `man -l man/guimagic.1` from this directory if the editable install skips the man page.

### AOC configuration

The bundled layout uses KDE Wayland, the AOC monitor arrangement and paths under `/home/xsup`. Some Konsole layouts run SSH commands on `icc` and `rtc` when launched. Review the commands and paths before using `show` on another machine.

Preview the files, then install them without opening any windows.

```bash
guimagic init --dry-run
guimagic init
guimagic list
```

This installs `config.json`, four Konsole layout files, and three toolbar stylesheets in `~/.config/guimagic/`. It rewrites the Konsole launch and matching paths to the installed copies. No GUI applications are launched by `init`.

To start from another configuration, pass the source file to `init`.

```bash
guimagic init -c /path/to/my-config.json
```

`-c` (or `--from-config`) chooses the **source** for `init`. The global `--config` option chooses the **destination** config file; assets go beside it. `XDG_CONFIG_HOME` and `GUIMAGIC_CONFIG` still control the default destination.

```bash
guimagic --config /path/to/layout/config.json init -c /path/to/my-config.json
```

If the destination directory already exists, `init` lists the files and asks for confirmation before overwriting them. Press Enter or answer `n` to cancel. Replaced files get `.bak` backups; unrelated files remain untouched. Dry-run previews without prompting or writing any files.

For a custom config, put referenced Konsole layouts and stylesheets beside its JSON file, or use paths to existing files. Bundled files are also available by filename. Missing referenced files or conflicting filenames are reported before installation. Shell commands inside layouts, working directories, hostnames and non-Konsole launch commands are preserved; adjust those machine-specific settings yourself if needed.

## Commands

All commands accept `--dry-run` to preview their effects without applying changes.

| Command | Description |
| --- | --- |
| `init [-c FILE]` | Install the AOC or selected config with Konsole layouts and stylesheets. |
| `add` | Register an open window. |
| `discover` | Automatically register recognized open GUIs. |
| `arrange [GROUP]` | Restore geometry of open registered GUIs. |
| `show [GROUP\|GUI]` | Launch missing GUIs and restore their layout. |
| `hide GROUP` | Minimize a group's windows. |
| `toggle GROUP` | Toggle a group based on the focused window. |
| `save [GUI_ID]` | Save current window geometry. |
| `save --active` | Save the previously focused registered window. |
| `list` | List registered GUIs and groups. |
| `group ID GUI_ID ...` | Create a group. |
| `migrate` | Convert eligible GUI entries to command matching. Preview with `migrate --dry-run` before replacing custom match rules. |
| `menu` | Open the interactive action menu. |
| `close [GROUP]` | Request normal closure of registered windows. |

Use `show` to launch missing applications and restore the layout. Use `arrange` to reposition open windows only.

`show` accepts a group, GUI ID, or exact display name. Use `gui:ID` or `group:ID` to resolve ambiguous names explicitly.

## Build a layout from open windows

For a new desktop, start with an empty catalog by skipping `init`. Both `discover` and `add` can create the config. Discovery preserves existing entries. Use `save` to update their positions.

1. Open and arrange the GUIs whose positions you want to save.
2. Preview discovery, then register recognized windows:

   ```bash
   guimagic discover --dry-run
   guimagic discover --group all
   ```

3. Run `guimagic add` for any windows that discovery missed.
4. Edit `~/.config/guimagic/config.json` to supply missing launch commands and adjust group membership as needed.
5. Set up keyboard shortcuts. On AOC, `F7` runs `guimagic show all` to open and arrange the `all` group; `F8` runs `guimagic show --select --selector kdialog` to select a group.

## Automatic discovery

`discover` can populate the catalog from currently open, recognized MagAO-X windows without interactive selection.

```bash
guimagic discover --dry-run
guimagic discover
guimagic discover --group observing
```

Discovery recognizes known camera, DM, loop, power, offload, mode, and alignment controls, as well as PO4AO, supported rtimv streams, cursesINDI, and CACAO terminals.

It uses executable names and process arguments where available, with window classes and instrument titles as fallbacks.

Discovery:

- Adds only previously unregistered GUIs.
- Captures current geometry, launch arguments, and working directory where available.
- Leaves existing entries unchanged.
- Skips unrelated applications and generic viewer dialogs.
- Does not launch, move, or resize windows.

Windows without launch metadata can still be registered as placement-only entries. Konsole windows launched with `--layout` or `--tabs-from-file` retain their launch commands; other terminals require a manually supplied command.

## Window management

### Show and arrange

These examples use IDs from the AOC configuration. Run `guimagic list` to find the GUI and group IDs in your own catalog.

```bash
guimagic show
guimagic show flowfs
guimagic show camwfs
guimagic arrange
guimagic arrange flowfs
```

`show` launches missing applications, restores saved geometry, unminimizes windows, and raises them.

It accepts a group, GUI ID, or exact case-sensitive display name. Use `list` to inspect available IDs and names.

When a name is ambiguous, specify the target explicitly:

```bash
guimagic show gui:camwfs
guimagic show group:flowfs
```

Only the selected GUI or group is managed.

`arrange` only positions windows that are already open.

### Hide and toggle

```bash
guimagic hide flowfs
guimagic toggle flowfs
```

`hide` minimizes a group's windows without terminating applications.

`toggle` hides the group if the focused window belongs to it; otherwise, it shows, arranges, and raises the group.

Switching groups does not automatically hide other groups. Group membership may overlap.

### Save geometry

```bash
guimagic save
guimagic save camwfs
guimagic save --active
```

Saving updates geometry only. Launch commands, names, matching rules, and group membership remain unchanged.

There is one saved rectangle per logical GUI on each computer. If multiple matching windows exist, they are managed together. Normal `save` uses the first returned duplicate; `save --active` lets you select a particular window.

## Optional popup interface

GUImagic supports three selectors:

- KDialog: Native KDE dialogs.
- Rofi: Themed selection menus using your existing rofi configuration.
- Terminal: Numbered terminal selection.

Automatic selection prefers KDialog on KDE, then rofi, then terminal input.

Install KDialog if necessary, then bind this command to a KDE shortcut:

```bash
guimagic show --select --selector kdialog
```

This displays the configured groups. Selecting a group launches missing applications and restores their layout.

The full action menu is also available:

```bash
guimagic menu --selector kdialog
guimagic menu --selector rofi
```

The menu includes:

- Toggle each configured group.
- Arrange all windows.
- Save all positions.
- Save the focused GUI position.
- Add a GUI.
- Show a selected group.

You can override the selector per command:

```bash
guimagic add --selector terminal
```

Or configure it in the JSON file:

```json
"selector": {
  "mode": "auto",
  "rofi_args": []
}
```

Available modes are `auto`, `kdialog`, `rofi`, and `terminal`.

Optional rofi appearance settings can be supplied through `rofi_args`:

```json
"selector": {
  "mode": "rofi",
  "rofi_args": [
    "-theme",
    "/path/to/your-theme.rasi"
  ]
}
```

## Configuration

The default configuration is:

```text
~/.config/guimagic/config.json
```

GUImagic respects `XDG_CONFIG_HOME`. Set `GUIMAGIC_CONFIG` or pass `--config` to use another file.

```bash
guimagic --config /path/to/config.json list
```

The JSON catalog contains two main sections:

- GUIs: Stable IDs, display names, launch commands, matching rules, working directories, and saved geometry.
- Groups: Named collections of GUI IDs.

A GUI can belong to multiple groups. IDs are stable keys containing letters, digits, dots, underscores, or hyphens. Display names can change independently.

### Example GUI entry

```json
"wfs-image": {
  "name": "WFS image",
  "command": [
    "rtimv",
    "-c",
    "rtimv_camwfs.conf"
  ],
  "cwd": "/opt/MagAOX",
  "match": {
    "executable": "rtimv",
    "args": [
      "-c",
      "/opt/MagAOX/rtimv_camwfs.conf"
    ],
    "exclude_title_regex": "(?i)(control[ ]?panel|region stats|statistics|^settings$)",
    "exclude_class_regex": ""
  },
  "geometry": [5000, 200, 640, 480]
}
```

### Example group entry

```json
"cameras": {
  "name": "Camera viewers",
  "members": [
    "wfs-image"
  ]
}
```

### Matching rules

Supported matching fields:

| Field | Description |
| --- | --- |
| `executable` | Command-line `argv[0]` basename or exact path (relative paths are resolved against the process working directory). |
| `args` | Exact normalized process arguments, excluding `argv[0]`. |
| `window_class` | Exact, case-sensitive window class. |
| `title_regex` | Python regular expression matching the window title. |
| `exclude_title_regex` | Reject windows whose title matches the expression. |
| `exclude_class_regex` | Reject windows whose class matches the expression. |

Positive matching fields are combined with AND. Either exclusion rule rejects a window.

At least `executable` or `window_class` is required; title-only matching is not supported.

Command matching requires readable local process metadata. If this metadata is unavailable, use window class and a narrow title expression instead.

New registrations use command-line `argv[0]` and arguments by default, with editable exclusion rules. Identity comes from `/proc/PID/cmdline`, not `/proc/PID/exe`.

Launch commands and matching arguments are independent. Changing how an application launches does not silently change how existing windows are matched.

For rtimv and rtimvClient, argument normalization ignores `--autoscale`, `--nofpsgage`, and `--quality` (with both value forms supported for `--quality`). Configuration arguments `-c FILE`, `--config FILE`, and `--config=FILE` are treated equivalently.

All other arguments and their order remain significant.

### Konsole layouts

`add` captures Konsole commands with `--layout FILE` or `--tabs-from-file FILE`, including arguments after `-e`. Matching uses the layout path and remaining arguments, so changing the active tab or window title does not change identity. Relative layout paths are resolved against the process working directory; `--layout=FILE` and `--tabs-from-file=FILE` are also supported.

Captured launch commands include `--separate` so a reopened layout has its own process. Matching ignores `--separate`, `--nofork`, and stylesheet options before `-e`, allowing presentation changes without changing window identity. Layout paths and other arguments remain significant. Ordinary Konsole windows and `--new-tab` commands retain title/class matching and no automatic launch command.

`discover` recognizes the instrument layout files `xctrl-konsole-layout.txt`, `cacao-icc-konsole-layout.json`, `cacao-rtc-konsole-layout.json`, and `cursesINDI-konsole-layout.json`. Use `add` for other layout files. Windows sharing the same process command still count as duplicates; command matching cannot distinguish them individually.

`init` installs the AOC, ICC, RTC, and cursesINDI layout files and updates their paths in the selected config. The default AOC config assigns these toolbar colors:

| Terminal | Stylesheet | Toolbar color |
| --- | --- | --- |
| ICC | `icc.qss` | Indigo (`#4B4B8F`) |
| RTC | `rtc.qss` | Muted light red (`#E7B8B8`) |
| AOC / xctrl | `xctrl.qss` | Green (`#356B4B`) |

The styles target the New Tab / Split View toolbar and its buttons. cursesINDI keeps its existing appearance. Edit the installed `.qss` files to adjust colors, then reopen the affected terminals. A custom source config retains its own stylesheet assignments.

Layout paths are part of matching. After switching from old layout paths to the installed copies, close and reopen those terminals once; windows still using the old paths are considered different. `save` and `discover` do not rewrite existing entries. To keep an existing personal catalog, use `init -c` with that config as the source; review the overwrite prompt and keep its `.bak` backup.

### Launch commands

Launch commands are argument arrays and are never automatically executed through a shell.

For example:

```json
"command": [
  "rtimv",
  "-c",
  "rtimv_camwfs.conf"
]
```

Entries with an empty command (`[]`) are placement-only. If such a GUI is missing, `show` reports it and continues with the other group members.

Commands captured from `/proc` should be reviewed for wrappers, shared processes, and special startup requirements.

An explicit shell command is possible when required:

```json
"command": [
  "bash",
  "-lc",
  "your setup and launch command"
]
```

Saving geometry never replaces the launch command.

## Dry runs

Every command supports `--dry-run`, allowing operations to be previewed without writing configuration, backup, lock, or log files, or performing window actions.

Examples:

```bash
guimagic arrange --dry-run
guimagic show --dry-run
guimagic toggle flowfs --dry-run
guimagic save --active --dry-run
guimagic add --dry-run
guimagic menu --dry-run
guimagic discover --dry-run
guimagic close --dry-run
```

Selectors may still appear during dry runs, but the selected operation is only previewed. `add` skips its final Save prompt.

Dry runs do not launch applications or move, resize, minimize, raise, or close managed windows.

## Backend and desktop behavior

GUImagic supports KDE Wayland and X11.

- KDE Wayland: Uses kdotool for window discovery and management.
- X11: Uses xdotool and xprop, with wmctrl additionally required for close operations.

The backend is recorded when `add`, `discover`, or `save` writes the configuration. Configurations are bound to a backend to prevent mixing Wayland and X11 geometry.

Use a separate configuration for each computer.

Coordinates are global desktop coordinates, and large or negative coordinates are preserved.

GUImagic manages ordinary, unmaximized, untiled windows. It does not manage maximization, tiling, monitor arrangements, or virtual desktops.

Window managers and application rules may constrain geometry. Placement is read back and retried, with target and observed rectangles reported on failure.

## Troubleshooting

Use verbose output and a longer timeout for placement diagnostics:

```bash
guimagic show flowfs --verbose --timeout 30
```

The default placement timeout is 15 seconds.

Missing group members are launched concurrently. A failure to launch one GUI does not prevent the remaining group members from being restored.

Window actions and geometry saving share an operation lock. A second such operation is rejected while one is running; retry after it finishes. Configuration writes use a separate lock.

Configuration changes made during an operation are detected before saving rather than overwritten.

Logs are written to:

```text
~/.local/state/guimagic/
```

`XDG_STATE_HOME` is respected.

## Limitations and safety

- One saved rectangle is maintained per logical GUI on each computer.
- Matching duplicate windows are moved, minimized, raised, or closed together.
- Closed GUIs remain in the catalog with their previous geometry.
- `hide` minimizes windows without terminating applications.
- `close` sends normal close requests; it never kills processes.
- Applications may refuse close requests or display confirmation dialogs.
- Maximization, tiling, monitor arrangements, and virtual desktops are not managed.
- Generic viewer dialogs, ordinary terminals, and unrelated applications are excluded from automatic discovery.
- Two windows with identical process commands cannot have independent positions unless additional class or title matching conditions distinguish them.

## Development checks

Run these checks from `gui/scripts/guiMagic`. The optional `dev` extra installs Ruff.

```bash
python3 -m pip install -e '.[dev]'
python3 -m unittest discover -s tests
ruff check .
ruff format --check .
```

The tests use temporary configurations and mock desktop operations. They cover initialization, overwrite confirmation, backups, dry runs, custom assets, and Konsole layout capture, matching and launch arguments. They do not exercise live KDE Wayland or X11 sessions.

## Backend references

- [kdotool](<https://github.com/jinliu/kdotool>)
- [rofi dmenu](<https://davatorium.github.io/rofi/current/rofi-dmenu.5/>)
- [KDialog](<https://develop.kde.org/docs/administration/kdialog/>)
