#!/usr/bin/env python3
"""Launch, arrange and manage groups of MagAO-X GUI windows."""

from __future__ import annotations

import argparse
import copy
import fcntl
import html
import importlib.metadata
import json
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path


VERSION = "0.1.0 (2026-11-26)"
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
WINDOW_ID = re.compile(r"(?:[0-9]+|\{?[a-fA-F0-9-]{36}\}?)\Z")
DEFAULT_EXCLUSIONS = (
    r"(?i)(^cube: |control[ ]?panel|region stats|statistics|rtimvstats|"
    r"^settings(?: <[0-9]+>)?$|^preferences(?: <[0-9]+>)?$)"
)


class Error(Exception):
    pass


class Cancelled(Exception):
    pass


def warn(message):
    print(f"guimagic: {message}", file=sys.stderr)


def default_config():
    return {
        "version": 2,
        "backend": "auto",
        "selector": {"mode": "auto", "rofi_args": []},
        "guis": {},
        "groups": {},
    }


def require(condition, message):
    if not condition:
        raise Error(message)


def text(value):
    return isinstance(value, str) and "\0" not in value


def argv(value):
    return isinstance(value, list) and all(text(v) for v in value)


def validate(config):
    require(
        isinstance(config, dict) and config.get("version") == 2,
        "Expected config version 2.",
    )
    require(
        config.get("backend", "auto") in ("auto", "kdotool", "xdotool"),
        "Invalid backend.",
    )
    selector = config.get("selector", {})
    require(isinstance(selector, dict), "selector must be an object.")
    require(
        selector.get("mode", "auto") in ("auto", "terminal", "rofi", "kdialog"),
        "Invalid selector mode.",
    )
    require(
        argv(selector.get("rofi_args", [])),
        "selector.rofi_args must be an array of strings.",
    )
    require(
        isinstance(config.get("guis"), dict) and isinstance(config.get("groups"), dict),
        "guis and groups must be objects keyed by stable IDs.",
    )
    for key, gui in config["guis"].items():
        require(
            bool(ID.fullmatch(key)) and isinstance(gui, dict),
            f"Invalid GUI entry: {key}",
        )
        require(
            text(gui.get("name")) and gui["name"].strip(), f"{key}: name is required."
        )
        command = gui.get("command", [])
        require(
            argv(command) and (not command or bool(command[0])),
            f"{key}: command must be an argument array.",
        )
        require(text(gui.get("cwd", "")), f"{key}: invalid cwd.")
        match = gui.get("match")
        require(isinstance(match, dict), f"{key}: match must be an object.")
        require(
            all(
                k
                in (
                    "executable",
                    "window_class",
                    "title_regex",
                    "args",
                    "exclude_title_regex",
                    "exclude_class_regex",
                )
                for k in match
            ),
            f"{key}: unsupported match field.",
        )
        require(
            all(argv(v) if k == "args" else text(v) for k, v in match.items()),
            f"{key}: args must be a string array; other match fields must be strings.",
        )
        require(
            "args" not in match or match.get("executable"),
            f"{key}: command matching requires executable.",
        )
        require(
            match.get("executable") or match.get("window_class"),
            f"{key}: title alone is insufficient; set executable or window_class.",
        )
        try:
            for field in ("title_regex", "exclude_title_regex", "exclude_class_regex"):
                re.compile(match.get(field, ""))
        except re.error as exc:
            raise Error(f"{key}: invalid matching/exclusion regex: {exc}") from exc
        geometry = gui.get("geometry")
        require(
            isinstance(geometry, list)
            and len(geometry) == 4
            and all(type(n) is int for n in geometry)
            and min(geometry[2:]) > 0,
            f"{key}: geometry must be [x, y, positive width, positive height].",
        )
    for key, group in config["groups"].items():
        require(
            bool(ID.fullmatch(key)) and isinstance(group, dict),
            f"Invalid group entry: {key}",
        )
        require(
            text(group.get("name")) and group["name"].strip(),
            f"{key}: group name is required.",
        )
        members = group.get("members")
        require(
            argv(members) and len(set(members)) == len(members),
            f"{key}: members must be a unique list of GUI IDs.",
        )
        require(
            all(member in config["guis"] for member in members),
            f"{key}: group references an unknown GUI.",
        )


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


@contextmanager
def lock(path):
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Error(
                "Another guimagic operation is running for this config; try again."
            ) from exc
        yield


class Config:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.original = self.path.read_bytes() if self.path.exists() else None
        try:
            self.data = (
                json.loads(self.original, object_pairs_hook=unique_keys)
                if self.original is not None
                else default_config()
            )
        except (ValueError, UnicodeError) as exc:
            raise Error(f"Cannot read {self.path}: {exc}") from exc
        validate(self.data)

    def write(self, dry_run=False):
        validate(self.data)
        if dry_run:
            print(
                f"Would save {self.path}:\n"
                f"{json.dumps(self.data, indent=2, ensure_ascii=False)}"
            )
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with lock(str(self.path) + ".lock"):
            current = self.path.read_bytes() if self.path.exists() else None
            require(
                current == self.original,
                "Config changed during this operation; reload and retry. "
                "Nothing was overwritten.",
            )
            payload = (
                json.dumps(self.data, indent=2, ensure_ascii=False) + "\n"
            ).encode()
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=self.path.parent, prefix=".guimagic-", delete=False
                ) as handle:
                    temporary = handle.name
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                if self.path.exists():
                    shutil.copy2(self.path, str(self.path) + ".bak")
                    os.chmod(temporary, self.path.stat().st_mode & 0o777)
                os.replace(temporary, self.path)
                self.original = payload
            finally:
                if temporary and os.path.exists(temporary):
                    os.unlink(temporary)
        print(f"Saved {self.path}")


def run(args, *, check=True, timeout=15, input=None):
    try:
        result = subprocess.run(
            [str(a) for a in args],
            input=input,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            env=dict(os.environ, LC_ALL="C"),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Error(f"{args[0]}: {exc}") from exc
    if check and result.returncode:
        raise Error(
            f"{shlex.join([str(a) for a in args])}: "
            f"{result.stderr.strip() or result.stdout.strip() or 'failed'}"
        )
    return result


@dataclass
class Window:
    id: str
    title: str
    executable: str
    window_class: str
    geometry: list[int]
    command: list[str]
    cwd: str


def process_info(pid):
    """Identify local processes by argv; never infer a shell pipeline from it."""
    if pid <= 0:
        return "", [], ""
    root = Path("/proc") / str(pid)
    try:
        command = [
            os.fsdecode(v) for v in (root / "cmdline").read_bytes().split(b"\0") if v
        ]
    except OSError:
        return "", [], ""
    if not command:
        return "", [], ""
    executable = command[0]
    try:
        cwd = os.readlink(root / "cwd")
        if "/" in executable and not os.path.isabs(executable):
            executable = os.path.normpath(os.path.join(cwd, executable))
            command[0] = executable
        if Path(executable).name == "konsole":
            layout_args = konsole_layout_args(command, cwd)
            if layout_args is None:
                return executable, [], cwd
            command = [command[0], "--separate", *layout_args]
        if "/" not in command[0] and not shutil.which(command[0]):
            if os.access(os.path.join(cwd, command[0]), os.X_OK):
                command[0] = os.path.join(cwd, command[0])
            else:
                # Recover a launch path without using it as the matching identity.
                try:
                    launch_path = os.readlink(root / "exe").removesuffix(" (deleted)")
                except OSError:
                    launch_path = ""
                if launch_path and Path(launch_path).name == executable:
                    command[0] = launch_path
        return executable, command, cwd
    except OSError:
        return executable, command, ""


def bundled_config_directory():
    """Locate assets in a source checkout or a normal/user pip installation."""
    source = Path(__file__).resolve().parent / "configs"
    if (source / "AOC_config.json").is_file():
        return source
    try:
        distribution = importlib.metadata.distribution("guimagic")
        for item in distribution.files or []:
            if item.as_posix().endswith("share/guimagic/configs/AOC_config.json"):
                return Path(distribution.locate_file(item)).resolve().parent
    except importlib.metadata.PackageNotFoundError:
        pass
    raise Error("Bundled configs are missing; reinstall guimagic with its data files.")


def initialization_plan(destination, args):
    """Validate and prepare config/assets before asking to overwrite anything."""
    bundled = bundled_config_directory()
    source = (
        Path(args.source_config).expanduser().resolve()
        if args.source_config
        else bundled / "AOC_config.json"
    )
    require(source.is_file(), f"Source config does not exist: {source}")
    data = Config(source).data
    assets = {
        path.name: path.read_bytes()
        for path in sorted(bundled.iterdir())
        if path.suffix == ".qss" or "-konsole-layout." in path.name
    }
    selected_assets = {}

    def copy_reference(reference, cwd):
        name = Path(reference).name
        require(name and name != destination.name, f"Invalid asset path: {reference}")
        candidates = [source.parent / reference, source.parent / name]
        if cwd:
            candidates.append(Path(cwd).expanduser() / reference)
        path = next(
            (candidate for candidate in candidates if candidate.is_file()), None
        )
        if path is not None:
            payload = path.read_bytes()
        else:
            require(
                name in assets, f"Missing Konsole layout or stylesheet: {reference}"
            )
            payload = assets[name]
        require(
            name not in selected_assets or selected_assets[name] == payload,
            f"Different assets use the same filename: {name}",
        )
        selected_assets[name] = payload
        assets[name] = payload
        return str(destination.parent / name)

    def rewrite_arguments(arguments, cwd):
        result, index = [], 0
        while index < len(arguments):
            arg = arguments[index]
            index += 1
            if arg in ("-e", "--"):
                result.extend(arguments[index - 1 :])
                break
            option, separator, reference = arg.partition("=")
            if option not in (
                "--layout",
                "--tabs-from-file",
                "-stylesheet",
                "--stylesheet",
            ):
                result.append(arg)
                continue
            if not separator:
                require(index < len(arguments), f"Missing filename after {option}")
                reference = arguments[index]
                index += 1
            require(
                reference and not reference.startswith("-"),
                f"Invalid filename after {option}",
            )
            result.extend([option, copy_reference(reference, cwd)])
        return result

    for entry in data["guis"].values():
        command = entry.get("command", [])
        cwd = entry.get("cwd", "")
        if command and Path(command[0]).name == "konsole":
            entry["command"] = [command[0], *rewrite_arguments(command[1:], cwd)]
        match = entry["match"]
        if Path(match.get("executable", "")).name == "konsole" and "args" in match:
            arguments = rewrite_arguments(match["args"], cwd)
            match["args"] = command_args("konsole", ["konsole", *arguments], cwd)
    if args.backend:
        data["backend"] = args.backend
    if args.selector:
        data.setdefault("selector", {})["mode"] = args.selector
    validate(data)
    require(
        destination.name not in assets,
        "Config filename conflicts with a bundled asset.",
    )
    for name, payload in assets.items():
        if name.endswith(".json"):
            try:
                json.loads(payload)
            except (ValueError, UnicodeError) as exc:
                raise Error(f"Invalid layout JSON {name}: {exc}") from exc
    files = {destination.parent / name: payload for name, payload in assets.items()}
    files[destination] = (
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    ).encode()
    return source, files


def initialize_config(destination, args):
    """Install the selected config and assets with confirmation and file backups."""
    destination = Path(destination).expanduser().resolve()
    source, files = initialization_plan(destination, args)
    directory = destination.parent
    print(
        f"{'Would initialize' if args.dry_run else 'Initialize'} "
        f"{directory} from {source}"
    )
    for path in files:
        print(f"  {path.name}")
    if args.dry_run:
        if directory.exists():
            print(
                "Would ask before overwriting existing files; "
                "replaced files get .bak backups."
            )
        return 0
    originals = {path: path.read_bytes() if path.exists() else None for path in files}
    if directory.exists():
        try:
            answer = input(
                f"{directory} already exists. "
                "Overwrite the listed files (with .bak backups)? [y/N]: "
            )
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("Cancelled; no files changed.")
            return 0
    directory.mkdir(parents=True, exist_ok=True)
    with lock(str(destination) + ".operations.lock"), lock(str(destination) + ".lock"):
        for path, original in originals.items():
            current = path.read_bytes() if path.exists() else None
            require(
                current == original,
                f"{path} changed during initialization; retry. "
                "Nothing was overwritten.",
            )
        with tempfile.TemporaryDirectory(
            dir=directory, prefix=".guimagic-init-"
        ) as staging:
            for path, payload in files.items():
                (Path(staging) / path.name).write_bytes(payload)
            # Finish backups before replacing assets; publish the config last.
            for path in files:
                if originals[path] is not None:
                    shutil.copy2(path, str(path) + ".bak")
                    staged = Path(staging) / path.name
                    os.chmod(staged, path.stat().st_mode & 0o777)
            for path in files:
                os.replace(Path(staging) / path.name, path)
    print(f"Initialized {destination}. No GUI applications were launched.")
    return 0


class WindowTool:
    def __init__(self, name):
        self.name = name
        require(bool(shutil.which(name)), f"{name} is not installed.")
        if name == "xdotool":
            require(bool(shutil.which("xprop")), "X11 also requires xprop.")
        self.host = socket.gethostname().split(".")[0]

    def call(self, *args, **kwargs):
        return run([self.name, *args], **kwargs)

    def active(self):
        result = self.call("getactivewindow", check=False)
        value = result.stdout.strip()
        return value if result.returncode == 0 and WINDOW_ID.fullmatch(value) else ""

    def snapshot(self):
        # A disappearing window invalidates a snapshot. Retry once before any
        # caller saves geometry or launches missing applications from it.
        for attempt in range(2):
            try:
                return self._snapshot()
            except Error:
                if attempt:
                    raise
        return []

    def _snapshot(self):
        result = self.call("search", "--name", ".*", check=False)
        require(
            result.returncode in (0, 1)
            and not (result.returncode and result.stderr.strip()),
            f"Window search failed: {result.stderr.strip()}",
        )
        ids = result.stdout.splitlines() if result.stdout.strip() else []
        require(
            all(WINDOW_ID.fullmatch(wid) for wid in ids),
            "Invalid window search response.",
        )
        if not ids:
            return []
        records = []
        if self.name == "kdotool":
            query = []
            for wid in ids:
                query.extend(
                    [
                        "getwindowgeometry",
                        wid,
                        "getwindowname",
                        wid,
                        "getwindowpid",
                        wid,
                        "getwindowclassname",
                        wid,
                    ]
                )
            lines = self.call(*query).stdout.splitlines()
            require(
                len(lines) == 6 * len(ids),
                "Incomplete KWin inventory (or a multiline window title); "
                "no reliable snapshot.",
            )
            records = [(wid, lines[i * 6 : i * 6 + 6], "") for i, wid in enumerate(ids)]
        else:
            for wid in ids:
                result = self.call(
                    "getwindowgeometry",
                    wid,
                    "getwindowname",
                    wid,
                    "getwindowpid",
                    wid,
                    check=False,
                )
                lines = result.stdout.splitlines()
                require(len(lines) in (4, 5), f"Incomplete X11 inventory for {wid}.")
                if len(lines) == 4:
                    lines.append("0")  # xdotool exits nonzero when the PID is absent
                props = run(
                    [
                        "xprop",
                        "-id",
                        wid,
                        "_NET_FRAME_EXTENTS",
                        "WM_CLASS",
                        "WM_CLIENT_MACHINE",
                    ]
                ).stdout
                classes = re.search(r'WM_CLASS[^=]*=\s*"([^"]*)",\s*"([^"]*)"', props)
                lines.append(classes[2] if classes else "")
                records.append((wid, lines, props))
        windows, cache = [], {}
        for wid, lines, props in records:
            require(
                lines[0].strip() == f"Window {wid}",
                f"Window inventory order mismatch for {wid}.",
            )
            position = re.search(r"Position:\s*(-?[\d.]+),(-?[\d.]+)", lines[1])
            size = re.search(r"Geometry:\s*([\d.]+)x([\d.]+)", lines[2])
            require(
                position and size and lines[4].isdigit(),
                f"Invalid geometry/PID for {wid}.",
            )
            try:
                geometry = [
                    round(float(v)) for v in (*position.groups(), *size.groups())
                ]
            except ValueError as exc:
                raise Error(f"Invalid geometry for {wid}.") from exc
            pid = int(lines[4])
            if self.name == "xdotool":
                host = re.search(r'WM_CLIENT_MACHINE[^=]*=\s*"([^"]+)"', props)
                if host and host[1].split(".")[0] != self.host:
                    pid = 0
                border = re.search(
                    r"_NET_FRAME_EXTENTS[^=]*=\s*(\d+),\s*\d+,\s*(\d+),", props
                )
                if border:
                    geometry[0] -= int(border[1])
                    geometry[1] -= int(border[2])
            if min(geometry[2:]) <= 0:
                continue
            if pid not in cache:
                cache[pid] = process_info(pid)
            executable, command, cwd = cache[pid]
            windows.append(
                Window(wid, lines[3], executable, lines[5], geometry, command, cwd)
            )
        return windows

    def restore(self, wid):
        if self.name == "kdotool":
            self.call("windowstate", "--remove", "MINIMIZED", wid)
        else:
            self.call("windowactivate", wid)

    def place(self, targets):
        # Separate calls prevent a move from replacing a pending Wayland resize.
        moves, sizes = [], []
        for wid, geometry in targets:
            moves.extend(["windowmove", wid, *geometry[:2]])
            sizes.extend(["windowsize", wid, *geometry[2:]])
        errors = []
        for commands, step in ((moves, 4), (sizes, 4)):
            if not commands:
                continue
            try:
                self.call(*commands)
            except Error:
                # A failed chain may stop before later windows. Retry them
                # individually so a refusal cannot block the rest of a group.
                for offset in range(0, len(commands), step):
                    try:
                        self.call(*commands[offset : offset + step])
                    except Error as exc:
                        errors.append(str(exc))
        if errors:
            raise Error("; ".join(errors))

    def close(self, wid):
        if self.name == "kdotool":
            self.call("windowclose", wid)
        else:
            run(["wmctrl", "-ic", hex(int(wid))])


def konsole_layout_args(command, cwd, *, for_matching=False):
    """Normalize explicit Konsole layouts without interpreting the child command."""
    args, result, index, found = command[1:], [], 0, False
    while index < len(args):
        arg = args[index]
        index += 1
        if arg in ("-e", "--"):
            result.extend(args[index - 1 :])
            break
        if arg == "--new-tab":
            return None  # An existing window may belong to another process/layout.
        if arg in ("--separate", "--nofork"):
            continue
        option, separator, resource = arg.partition("=")
        if option not in (
            "--layout",
            "--tabs-from-file",
            "-stylesheet",
            "--stylesheet",
        ):
            result.append(arg)
            continue
        if not separator:
            if index == len(args) or args[index].startswith("-"):
                return None
            resource = args[index]
            index += 1
        if not resource or (not os.path.isabs(resource) and not cwd):
            return None
        resource = os.path.normpath(os.path.join(cwd, resource))
        is_layout = option in ("--layout", "--tabs-from-file")
        if is_layout or not for_matching:
            result.extend([option, resource])
        found = found or is_layout
    return result if found else None


def command_args(executable, command, cwd):
    """Keep identifying argv; normalize known viewer and Konsole layout options."""
    args = command[1:]
    if Path(executable).name == "konsole":
        layout_args = konsole_layout_args(command, cwd, for_matching=True)
        return layout_args if layout_args is not None else args
    if Path(executable).name not in ("rtimv", "rtimvClient"):
        return args
    result, index = [], 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg in ("--autoscale", "--nofpsgage") or arg.startswith("--quality="):
            continue
        if arg == "--quality" and index < len(args):
            index += 1
            continue
        if arg in ("-c", "--config") and index < len(args):
            resource = args[index]
            index += 1
        elif arg.startswith("--config="):
            resource = arg.partition("=")[2]
        else:
            result.append(arg)
            continue
        if cwd and not os.path.isabs(resource):
            resource = os.path.normpath(os.path.join(cwd, resource))
        result.extend(["-c", resource])
    return result


def command_match(executable, command, cwd):
    return {
        "executable": executable,
        "args": command_args(executable, command, cwd),
        "exclude_title_regex": DEFAULT_EXCLUSIONS,
        "exclude_class_regex": "",
    }


def gui_matches(gui, window):
    match = gui["match"]
    executable = match.get("executable", "")
    if (
        executable
        and executable != window.executable
        and not ("/" not in executable and executable == Path(window.executable).name)
    ):
        return False
    if match.get("window_class") and match["window_class"] != window.window_class:
        return False
    for field, value in (
        ("exclude_title_regex", window.title),
        ("exclude_class_regex", window.window_class),
    ):
        if match.get(field) and re.search(match[field], value):
            return False
    if "args" in match and (
        not window.command
        or match["args"] != command_args(window.executable, window.command, window.cwd)
    ):
        return False
    return re.search(match.get("title_regex", ".*"), window.title) is not None


def match_windows(config, windows):
    found = {key: [] for key in config["guis"]}
    for window in windows:
        matches = [
            key for key, gui in config["guis"].items() if gui_matches(gui, window)
        ]
        require(
            len(matches) < 2,
            f"Window {window.id} ({window.title}) matches several GUI IDs: "
            f"{', '.join(matches)}. Narrow their rules.",
        )
        if matches:
            found[matches[0]].append(window)
    return found


def registration(window):
    name = re.sub(r"\s+<[0-9]+>$", "", window.title)
    name = re.sub(r" (?:\(disconnected\)|disconnected)$", "", name)
    key = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "gui"
    gui = {
        "name": name or key,
        "command": window.command,
        "cwd": window.cwd,
        "match": {
            "executable": Path(window.executable).name if window.executable else "",
            "window_class": window.window_class,
            "title_regex": "^"
            + re.escape(name)
            + r"( \(disconnected\)| disconnected)?( <[0-9]+>)?$",
        },
        "geometry": window.geometry,
    }
    executable = gui["match"]["executable"]
    if (
        executable
        and window.command
        and (
            executable != "konsole"
            or konsole_layout_args(window.command, window.cwd) is not None
        )
    ):
        gui["match"] = command_match(executable, window.command, window.cwd)
    return key, gui


def instrument_window(window):
    # Prefer process identity and stream/config argv. Titles are only the fallback
    # when process metadata is unavailable, and for shared terminal processes.
    patterns = {
        "cameraGUI": r"cam\w*Ctrl",
        "dmCtrlGUI": r"dm(?:woofer|tweeter|ncpc)",
        "loopCtrlGUI": r"[hl]oloop",
        "pwrGUI": r"pwrCtrl",
        "offloadCtrlGUI": r"Offloading Ctrl",
        "dmModeGUI": r"(?:wooferModes|ncpcModes|.+ DM modes)",
        "pupilGuideGUI": r"Alignment",
        "coronAlignGUI": r"Coronagraph Alignment",
        "po4aoGUI": r"PO4AO / NN",
        "rtimv": (
            r"(?:cam(?:tip|wfs|acq|sci[12]|flowfs|llowfs|scc)|"
            r"cam\w*_avg|dm0[012]disp(?:[01][0-9])?|fdpr_(?:phase|amp))"
        ),
        "konsole": r"(?:.*cursesINDI.*|CACAO [A-Z]{3} — Konsole)",
    }
    app = Path(window.executable).name if window.executable else window.window_class
    app = {"rtimvClient": "rtimv", "org.kde.konsole": "konsole"}.get(app, app)
    pattern = patterns.get(app)
    _, gui = registration(window)
    if re.search(DEFAULT_EXCLUSIONS, window.title):
        return False
    if window.command and app == "konsole":
        args = konsole_layout_args(window.command, window.cwd)
        if args is not None:
            layouts = {
                "xctrl-konsole-layout.txt",
                "cacao-icc-konsole-layout.json",
                "cacao-rtc-konsole-layout.json",
                "cursesINDI-konsole-layout.json",
            }
            for index, arg in enumerate(args):
                if arg in ("-e", "--"):
                    break
                if arg in ("--layout", "--tabs-from-file"):
                    if Path(args[index + 1]).name in layouts:
                        return True
    if window.command and app in patterns and app != "konsole":
        if app != "rtimv":
            return True
        # Recognize a stream/config from argv even when the main title changes.
        for arg in command_args(window.executable, window.command, window.cwd):
            resource = Path(arg).name.removeprefix("rtimv_").removesuffix(".conf")
            if re.fullmatch(pattern, resource):
                return True
        return False
    return bool(pattern and re.fullmatch(pattern, gui["name"]))


class Selector:
    def __init__(self, config, mode=None):
        settings = config.get("selector", {})
        self.mode = mode or settings.get("mode", "auto")
        if self.mode == "auto":
            display = os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
            if (
                display
                and "kde" in os.getenv("XDG_CURRENT_DESKTOP", "").lower()
                and shutil.which("kdialog")
            ):
                self.mode = "kdialog"
            else:
                self.mode = "rofi" if display and shutil.which("rofi") else "terminal"
        self.extra = settings.get("rofi_args", [])

    def choose(self, prompt, choices, message=""):
        require(bool(choices), f"No choices available for {prompt}.")
        if self.mode == "kdialog":
            command = [
                "kdialog",
                "--title",
                "GUI management",
                "--menu",
                prompt + ("\n\n" + message if message else ""),
            ]
            for index, label in enumerate(choices):
                command.extend([str(index), re.sub(r"[\r\n\0]", " ", label)])
            result = run(command, timeout=None, check=False)
            if result.returncode == 1:
                raise Cancelled()
            require(
                result.returncode == 0 and result.stdout.strip().isdigit(),
                f"kdialog failed: {result.stderr.strip() or result.stdout.strip()}",
            )
            index = int(result.stdout.strip())
        elif self.mode == "rofi":
            command = [
                "rofi",
                *self.extra,
                "-dmenu",
                "-i",
                "-no-custom",
                "-format",
                "i",
                "-no-show-icons",
                "-l",
                "10",
                "-p",
                prompt,
            ]
            if message:
                command += ["-mesg", html.escape(message)]
            labels = [re.sub(r"[\r\n\0]", " ", label) for label in choices]
            result = run(
                command, input="\n".join(labels) + "\n", timeout=None, check=False
            )
            if result.returncode == 1:
                raise Cancelled()
            require(
                result.returncode == 0 and result.stdout.strip().isdigit(),
                f"rofi failed: {result.stderr.strip() or result.stdout.strip()}",
            )
            index = int(result.stdout.strip())
        else:
            if message:
                print(message)
            for index, label in enumerate(choices, 1):
                print(f"{index}) {label}")
            answer = self.input(f"{prompt} (blank cancels)")
            if not answer:
                raise Cancelled()
            require(answer.isdigit(), "Enter a number from the list.")
            index = int(answer) - 1
        require(0 <= index < len(choices), "Selection is outside the list.")
        return index

    def input(self, prompt):
        if self.mode == "kdialog":
            result = run(
                ["kdialog", "--title", "GUI management", "--inputbox", prompt],
                timeout=None,
                check=False,
            )
            if result.returncode == 1:
                raise Cancelled()
            require(result.returncode == 0, f"kdialog failed: {result.stderr.strip()}")
            return result.stdout.strip()
        if self.mode == "rofi":
            result = run(
                ["rofi", *self.extra, "-dmenu", "-format", "s", "-p", prompt],
                input="",
                timeout=None,
                check=False,
            )
            if result.returncode == 1:
                raise Cancelled()
            require(result.returncode == 0, f"rofi failed: {result.stderr.strip()}")
            return result.stdout.strip()
        try:
            return input(prompt + ": ").strip()
        except EOFError as exc:
            raise Cancelled() from exc


class Controller:
    def __init__(self, store, args):
        self.store, self.config, self.args = store, store.data, args
        selected = args.backend or self.config.get("backend", "auto")
        if selected == "auto":
            session = os.getenv("XDG_SESSION_TYPE")
            selected = (
                "kdotool"
                if session == "wayland"
                or (session != "x11" and os.getenv("WAYLAND_DISPLAY"))
                else "xdotool"
            )
        require(
            self.config.get("backend", "auto") in ("auto", selected),
            "This config uses the other backend's geometry. "
            "Use a separate config on this computer.",
        )
        desktop = os.getenv("XDG_CURRENT_DESKTOP", "")
        require(
            not (selected == "kdotool" and desktop and "kde" not in desktop.lower()),
            "kdotool requires KDE/KWin.",
        )
        self.tool = WindowTool(selected)
        self.selector = Selector(self.config, args.selector)

    def ids(self, group=None):
        if group is None:
            return list(self.config["guis"])
        require(group in self.config["groups"], f"Unknown group: {group}")
        return self.config["groups"][group]["members"]

    def show_ids(self, target=None):
        if target is None:
            return self.ids()
        # Explicit prefixes resolve collisions between IDs and display names.
        if target.startswith("group:"):
            return self.ids(target.removeprefix("group:"))
        if target.startswith("gui:"):
            key = target.removeprefix("gui:")
            require(key in self.config["guis"], f"Unknown GUI ID: {key}")
            return [key]
        matches = [
            (f"gui:{key}", [key])
            for key, gui in self.config["guis"].items()
            if target == key or target == gui["name"]
        ]
        if target in self.config["groups"]:
            matches.append((f"group:{target}", self.ids(target)))
        require(
            bool(matches),
            f"Unknown GUI or group: {target}. Use list to see available IDs and names.",
        )
        require(
            len(matches) == 1,
            f"Ambiguous show target {target!r}; use one of: "
            f"{', '.join(name for name, _ in matches)}",
        )
        return matches[0][1]

    def save(self, key=None, active=None):
        windows = self.tool.snapshot()
        found = match_windows(self.config, windows)
        if active is not None:
            selected = next((w for w in windows if w.id == active), None)
            require(
                selected is not None,
                "The previously focused window is no longer available.",
            )
            keys = [k for k, values in found.items() if selected in values]
            require(bool(keys), "Focused window is not registered; use add --active.")
            found[keys[0]] = [selected]
        else:
            require(key is None or key in found, f"Unknown GUI: {key}")
            keys = [key] if key else list(found)
        changed = 0
        for item in keys:
            if not found[item]:
                if key:
                    warn(f"{item} is not open; its saved geometry is unchanged.")
                continue
            if len(found[item]) > 1:
                warn(
                    f"{item}: {len(found[item])} duplicates; "
                    f"saving geometry from {found[item][0].id} only."
                )
            if self.args.dry_run:
                print(
                    f"Would save geometry for {item}: "
                    f"{self.config['guis'][item]['geometry']} -> "
                    f"{found[item][0].geometry}"
                )
            self.config["guis"][item]["geometry"] = found[item][0].geometry
            changed += 1
        if changed:
            self.config["backend"] = self.tool.name
            if not self.args.dry_run:
                self.store.write()
        print(
            f"{'Would save' if self.args.dry_run else 'Saved'} "
            f"geometry for {changed} GUI(s); "
            "other settings were preserved."
        )

    def add(self, active=None):
        windows = self.tool.snapshot()
        if active is not None:
            window = next((w for w in windows if w.id == active), None)
            require(window is not None, "Focused window is no longer available.")
        else:
            choices = [
                f"{w.title} — "
                f"{Path(w.executable).name or w.window_class or 'unknown'} [{w.id}]"
                for w in windows
            ]
            window = windows[self.selector.choose("Add GUI", choices)]
        matches = [
            key for key, gui in self.config["guis"].items() if gui_matches(gui, window)
        ]
        require(
            not matches,
            f"Window already registered as {', '.join(matches)}; "
            "edit that entry instead.",
        )
        require(
            window.executable or window.window_class,
            "No readable executable or window class; "
            "title alone cannot identify this GUI.",
        )
        key, gui = registration(window)
        key = getattr(self.args, "id", None) or key
        require(
            bool(ID.fullmatch(key)) and key not in self.config["guis"],
            f"GUI ID {key!r} is invalid or already exists; use add --id NAME.",
        )
        gui["name"] = getattr(self.args, "name", None) or gui["name"]
        require(
            gui_matches(gui, window),
            "This window is excluded by the default auxiliary-window rules; "
            "edit the config to manage it explicitly.",
        )
        candidate = copy.deepcopy(self.config)
        candidate["guis"][key] = gui
        match_windows(candidate, windows)
        group = getattr(self.args, "group", None)
        if group is None:
            groups = list(self.config["groups"])
            choices = [
                "No group",
                *[self.config["groups"][g]["name"] for g in groups],
                "New group…",
            ]
            index = self.selector.choose("Group", choices)
            if index == len(choices) - 1:
                group = self.selector.input("New group ID")
                require(
                    bool(ID.fullmatch(group)),
                    "Use letters, digits, dots, underscores or hyphens for group IDs.",
                )
            elif index:
                group = groups[index - 1]
        if group:
            require(bool(ID.fullmatch(group)), f"Invalid group ID: {group}")
        preview = (
            f"{gui['name']} [{key}]\n"
            f"Executable: {gui['match']['executable'] or '(class only)'}; "
            f"class: {window.window_class or '(unused)'}\n"
            f"Match: {json.dumps(gui['match'], ensure_ascii=False)}\n"
            f"Position/size: {window.geometry}; group: {group or '(none)'}\n"
            f"Launch: {shlex.join(window.command) or '(not recovered)'}"
        )
        if not window.command:
            preview += (
                "\nNo launch command recovered; "
                "edit command in the config to enable reopening."
            )
        preview += "\nThis rule also makes matching windows eligible for close."
        if self.args.dry_run:
            print("Would register:\n" + preview)
            return
        if self.selector.choose("Register GUI?", ["Cancel", "Save"], preview) == 0:
            raise Cancelled()
        self.config["guis"][key] = gui
        if group:
            self.config["groups"].setdefault(
                group, {"name": group.replace("-", " ").title(), "members": []}
            )["members"].append(key)
        self.config["backend"] = self.tool.name
        self.store.write()

    def discover(self):
        group = self.args.group
        require(not group or bool(ID.fullmatch(group)), f"Invalid group ID: {group}")
        windows = self.tool.snapshot()
        existing = match_windows(self.config, windows)
        registered = {w.id for values in existing.values() for w in values}
        candidate = copy.deepcopy(self.config)
        added = []
        for window in windows:
            if window.id in registered or not instrument_window(window):
                continue
            duplicate = next(
                (key for key in added if gui_matches(candidate["guis"][key], window)),
                None,
            )
            if duplicate:
                warn(
                    f"{duplicate}: duplicate window {window.id}; "
                    "keeping the first window's geometry."
                )
                continue
            base, gui = registration(window)
            key, suffix = base, 2
            while key in candidate["guis"]:
                key = f"{base}-{suffix}"
                suffix += 1
            candidate["guis"][key] = gui
            added.append(key)
        match_windows(candidate, windows)
        if group and added:
            candidate["groups"].setdefault(
                group, {"name": group.replace("-", " ").title(), "members": []}
            )["members"].extend(added)
        candidate["backend"] = self.tool.name
        validate(candidate)
        for key in added:
            gui = candidate["guis"][key]
            print(
                f"{'Would register' if self.args.dry_run else 'Registering'} "
                f"{key}: {gui['name']} — {gui['geometry']}"
            )
            if self.args.dry_run:
                print(f"  Match: {json.dumps(gui['match'], ensure_ascii=False)}")
                print(
                    f"  Launch: {shlex.join(gui['command']) or '(not recovered)'}; "
                    f"cwd={gui['cwd'] or '(current directory)'}"
                )
            if not gui["command"]:
                warn(
                    f"{key}: no launch command recovered; "
                    "placement only until command is edited."
                )
        if added and not self.args.dry_run:
            self.store.data = candidate
            self.store.write()
            self.config = candidate
        print(
            f"{'Found' if self.args.dry_run else 'Registered'} "
            f"{len(added)} new GUI(s); "
            "existing entries unchanged."
        )

    def launch(self, key):
        gui = self.config["guis"][key]
        require(
            bool(gui.get("command")),
            f"{key}: no launch command; edit command in the config.",
        )
        if self.args.dry_run:
            print(
                f"Would launch {key}: {shlex.join(gui['command'])}; "
                f"cwd={gui.get('cwd') or '(current directory)'}"
            )
            return
        log_dir = (
            Path(os.getenv("XDG_STATE_HOME", str(Path.home() / ".local/state")))
            / "guimagic"
        )
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{key}.log"
        try:
            with log_path.open("ab") as log:
                subprocess.Popen(
                    gui["command"],
                    cwd=os.path.expanduser(gui.get("cwd", "")) or None,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                )
        except OSError as exc:
            raise Error(f"{key}: launch failed: {exc}") from exc
        print(f"Launching {key}; log: {log_path}")

    def arrange(self, group=None, show=False, gui_ids=None):
        ids = self.ids(group) if gui_ids is None else gui_ids
        found = match_windows(self.config, self.tool.snapshot())
        pending, failures, restored = set(), [], set()
        if self.args.dry_run:
            for key in ids:
                gui = self.config["guis"][key]
                if not found[key]:
                    if show:
                        try:
                            self.launch(key)
                            print(
                                f"Would wait for {key}, restore, "
                                f"arrange to {gui['geometry']} and raise its windows."
                            )
                        except Error as exc:
                            failures.append(str(exc))
                    else:
                        print(f"Would skip {key}: not open (arrange does not launch).")
                for window in found[key]:
                    print(
                        f"Would {'restore, arrange and raise' if show else 'arrange'} "
                        f"{key}: {window.id}; "
                        f"{window.geometry} -> {gui['geometry']}"
                    )
            if show and ids:
                print("Would focus the first available selected GUI after arranging.")
            for message in failures:
                warn(message)
            return not failures
        for key in ids:
            if found[key]:
                pending.add(key)
            elif show:
                try:
                    self.launch(key)
                    pending.add(key)
                except Error as exc:
                    failures.append(str(exc))
        deadline, attempted, last, reported = (
            time.monotonic() + self.args.timeout,
            False,
            {},
            set(),
        )
        while pending:
            targets = []
            try:
                found = match_windows(self.config, self.tool.snapshot())
                for key in ids:
                    if key not in pending:
                        continue
                    expected = self.config["guis"][key]["geometry"]
                    current = found[key]
                    last[key] = (
                        "; ".join(f"{w.id}: {w.geometry}" for w in current)
                        or "no matching window"
                    )
                    ready = bool(current)
                    for window in current:
                        if show and window.id not in restored:
                            try:
                                self.tool.restore(window.id)
                                restored.add(window.id)
                            except Error as exc:
                                if str(exc) not in reported:
                                    warn(str(exc))
                                    reported.add(str(exc))
                            # Verify geometry again after unminimizing.
                            ready = False
                        if window.geometry != expected:
                            ready = False
                            targets.append((window.id, expected))
                    if ready:
                        pending.remove(key)
                    elif self.args.verbose:
                        message = f"{key}: target {expected}; observed {last[key]}"
                        if message not in reported:
                            print(message)
                            reported.add(message)
            except Error as exc:
                if str(exc) not in reported:
                    warn(str(exc))
                    reported.add(str(exc))
            if not pending or (attempted and time.monotonic() >= deadline):
                break
            try:
                self.tool.place(targets)
            except Error as exc:
                if str(exc) not in reported:
                    warn(str(exc))
                    reported.add(str(exc))
            attempted = True
            time.sleep(0.15)
        for key in ids:
            if key in pending:
                failures.append(
                    f"{key}: geometry not restored within {self.args.timeout:g}s; "
                    f"target {self.config['guis'][key]['geometry']}; "
                    f"observed {last.get(key, 'inventory unavailable')}."
                )
        if show:
            # Raise in group order; focus its first member after all raises.
            visible = [w for key in ids for w in found.get(key, [])]
            for window in visible:
                try:
                    self.tool.call("windowraise", window.id)
                except Error as exc:
                    failures.append(str(exc))
            if visible:
                try:
                    self.tool.call("windowactivate", visible[0].id)
                except Error as exc:
                    failures.append(str(exc))
        for message in failures:
            warn(message)
        return not failures

    def window_action(self, action, group=None):
        ids = self.ids(group)
        found = match_windows(self.config, self.tool.snapshot())
        if not any(found[key] for key in ids):
            print("No matching open GUI windows found.")
        failures = []
        for key in ids:
            for window in found[key]:
                try:
                    if self.args.dry_run:
                        print(f"Would {action} {key}: {window.id} ({window.title})")
                    elif action == "close":
                        self.tool.close(window.id)
                        print(f"Requested close for {key}: {window.id}")
                    else:
                        self.tool.call("windowminimize", window.id)
                except Error as exc:
                    failures.append(str(exc))
        for message in failures:
            warn(message)
        return not failures

    def toggle(self, group, active):
        ids = self.ids(group)
        found = match_windows(self.config, self.tool.snapshot())
        if any(w.id == active for key in ids for w in found[key]):
            return self.window_action("hide", group)
        return self.arrange(group, show=True)


def parser():
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--config", default=argparse.SUPPRESS, help="config path (destination for init)"
    )
    shared.add_argument(
        "--backend", choices=("kdotool", "xdotool"), default=argparse.SUPPRESS
    )
    shared.add_argument(
        "--selector",
        choices=("auto", "terminal", "rofi", "kdialog"),
        default=argparse.SUPPRESS,
    )
    shared.add_argument("--timeout", type=float, default=argparse.SUPPRESS)
    shared.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS)
    shared.add_argument(
        "--dry-run",
        action="store_true",
        default=argparse.SUPPRESS,
        help=(
            "preview without writing files, launching apps or changing managed windows"
        ),
    )
    root = argparse.ArgumentParser(description=__doc__, parents=[shared])
    root.add_argument(
        "--version",
        action="version",
        version=f"guimagic {VERSION} ({Path(__file__).resolve()})",
    )
    commands = root.add_subparsers(dest="action", required=True)
    sub = commands.add_parser(
        "init",
        parents=[shared],
        help="install a config, Konsole layouts and stylesheets",
    )
    sub.add_argument(
        "-c",
        "--from-config",
        dest="source_config",
        help="source config to copy (default: bundled AOC config)",
    )
    for action in ("list", "menu", "migrate"):
        commands.add_parser(action, parents=[shared])
    for action in ("show", "hide", "toggle", "arrange", "close"):
        sub = commands.add_parser(action, parents=[shared])
        sub.add_argument(
            "group",
            nargs="?" if action in ("arrange", "show", "close") else None,
            metavar="TARGET" if action == "show" else "GROUP",
            help="GUI ID, exact GUI name, or group ID; omitted means all"
            if action == "show"
            else "group ID",
        )
        if action == "show":
            sub.add_argument(
                "--select",
                action="store_true",
                help="select a group to open and arrange",
            )
    sub = commands.add_parser("save", parents=[shared])
    sub.add_argument("gui", nargs="?")
    sub.add_argument("--active", action="store_true")
    sub = commands.add_parser("add", parents=[shared])
    sub.add_argument("--active", action="store_true")
    sub.add_argument("--id")
    sub.add_argument("--name")
    sub.add_argument("--group")
    sub = commands.add_parser(
        "discover", parents=[shared], help="register recognized open MagAO-X GUIs"
    )
    sub.add_argument("--group", help="group for newly registered GUIs only")
    sub = commands.add_parser(
        "group", parents=[shared], help="create a named group of registered GUI IDs"
    )
    sub.add_argument("id")
    sub.add_argument("members", nargs="*")
    sub.add_argument("--name")
    return root


def run_command(argv):
    """Parse arguments and dispatch a single GUI management command."""
    args = parser().parse_args(argv)
    defaults = {
        "backend": None,
        "selector": None,
        "timeout": 15.0,
        "verbose": False,
        "dry_run": False,
    }
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    require(
        math.isfinite(args.timeout) and 0 <= args.timeout <= 3600,
        "Timeout must be from 0 to 3600 seconds.",
    )
    default_path = (
        Path(os.getenv("XDG_CONFIG_HOME", str(Path.home() / ".config")))
        / "guimagic/config.json"
    )
    config_path = getattr(
        args, "config", os.getenv("GUIMAGIC_CONFIG", str(default_path))
    )
    if args.action == "init":
        return initialize_config(config_path, args)
    store = Config(config_path)
    if args.action == "list":
        for key, group in store.data["groups"].items():
            print(f"{key}: {group['name']} — {', '.join(group['members'])}")
        for key, gui in store.data["guis"].items():
            print(f"  {key}: {gui['name']} — {gui['geometry']}")
        return 0
    if args.action == "migrate":
        require(store.original is not None, f"No config at {store.path}.")
        changed = 0
        for key, gui in store.data["guis"].items():
            match, command = gui["match"], gui.get("command", [])
            executable = match.get("executable", "")
            if "args" in match:
                continue
            if (
                not executable
                or Path(executable).name == "konsole"
                or not command
                or Path(command[0]).name != Path(executable).name
            ):
                print(
                    f"Keeping {key}: title/class matching "
                    "(terminal, wrapper, or missing process command)."
                )
                continue
            gui["match"] = command_match(executable, command, gui.get("cwd", ""))
            print(
                f"{'Would convert' if args.dry_run else 'Converting'} "
                f"{key} to command matching: {gui['match']}"
            )
            changed += 1
        if changed:
            store.write(args.dry_run)
        print(f"{'Would convert' if args.dry_run else 'Converted'} {changed} GUI(s).")
        return 0
    if args.action == "group":
        require(
            args.id not in store.data["groups"],
            f"Group {args.id} exists; edit its members in {store.path}.",
        )
        store.data["groups"][args.id] = {
            "name": args.name or args.id,
            "members": args.members,
        }
        store.write(args.dry_run)
        return 0
    require(
        store.original is not None or args.action in ("add", "discover"),
        f"No config at {store.path}; run init, add or discover first.",
    )
    controller = Controller(store, args)
    active = (
        controller.tool.active()
        if args.action in ("menu", "toggle") or getattr(args, "active", False)
        else None
    )
    if args.action == "menu":
        groups = list(store.data["groups"])
        actions = [("toggle", group) for group in groups] + [
            ("arrange", None),
            ("save", None),
            ("save-active", None),
            ("add", None),
            ("show-select", None),
        ]
        labels = [f"Toggle · {store.data['groups'][g]['name']}" for g in groups] + [
            "Arrange all",
            "Save all positions",
            "Save focused GUI position",
            "Add GUI…",
            "Show group…",
        ]
        args.action, args.group = actions[controller.selector.choose("GUIs", labels)]
        if args.action == "save-active":
            args.action, args.active = "save", True
        elif args.action == "show-select":
            args.action, args.select = "show", True
    if args.action == "show" and getattr(args, "select", False):
        require(args.group is None, "Use a GUI/group name or --select, not both.")
        groups = list(store.data["groups"])
        require(
            bool(groups),
            "No groups configured; create one with group or discover --group first.",
        )
        labels = [f"{store.data['groups'][g]['name']} [{g}]" for g in groups]
        args.group = (
            "group:"
            + groups[controller.selector.choose("Show and arrange group", labels)]
        )
    if args.action == "add":
        controller.add(active if getattr(args, "active", False) else None)
        return 0
    if args.action == "discover":
        controller.discover()
        return 0
    with nullcontext() if args.dry_run else lock(str(store.path) + ".operations.lock"):
        if args.action == "save":
            require(
                not (getattr(args, "gui", None) and getattr(args, "active", False)),
                "Use a GUI ID or --active, not both.",
            )
            controller.save(
                getattr(args, "gui", None),
                active if getattr(args, "active", False) else None,
            )
            return 0
        if args.action == "toggle":
            success = controller.toggle(args.group, active)
        elif args.action == "show":
            success = controller.arrange(
                show=True, gui_ids=controller.show_ids(args.group)
            )
        elif args.action == "arrange":
            success = controller.arrange(args.group)
        else:
            success = controller.window_action(args.action, args.group)
    return 0 if success else 1


def main(argv=None):
    """Return a CLI exit status for both the installed command and the script."""
    try:
        return run_command(argv)
    except (Cancelled, KeyboardInterrupt):
        print("Cancelled.")
        return 0
    except (Error, OSError) as exc:
        warn(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
