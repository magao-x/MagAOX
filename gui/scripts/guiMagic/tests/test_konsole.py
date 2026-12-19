"""Konsole layout registration and launch checks; no desktop is contacted."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SCRIPT = Path(
    os.environ.get(
        "GUIMAGIC_TEST_SCRIPT", str(Path(__file__).resolve().parents[1] / "guimagic.py")
    )
)
spec = importlib.util.spec_from_file_location("guimagic", SCRIPT)
gui = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gui
spec.loader.exec_module(gui)


class KonsoleTests(unittest.TestCase):
    def capture(self, command):
        raw = b"\0".join(arg.encode() for arg in command) + b"\0"
        with (
            patch.object(Path, "read_bytes", return_value=raw),
            patch.object(gui.os, "readlink", return_value="/home/xsup"),
            patch.object(gui.shutil, "which", return_value="/usr/bin/konsole"),
        ):
            executable, captured, cwd = gui.process_info(123)
        return gui.Window(
            "1",
            "Changing tab title",
            executable,
            "org.kde.konsole",
            [0, 0, 800, 600],
            captured,
            cwd,
        )

    def test_four_layouts_capture_match_and_launch(self):
        commands = [
            [
                "konsole",
                "--tabs-from-file",
                "bin/gui_config/xctrl-konsole-layout.txt",
                "-e",
                "bash",
                "-c",
                "exit",
            ],
            *[
                [
                    "konsole",
                    "--layout",
                    "/home/xsup/bin/gui_config/" + name + "-konsole-layout.json",
                ]
                for name in ("cacao-icc", "cacao-rtc", "cursesINDI")
            ],
        ]
        for command in commands:
            with self.subTest(command=command):
                window = self.capture(command)
                _, entry = gui.registration(window)
                self.assertTrue(entry["command"])
                self.assertIn("--separate", entry["command"])
                self.assertIn("args", entry["match"])
                self.assertNotIn("title_regex", entry["match"])
                window.title = "Another tab"
                self.assertTrue(gui.gui_matches(entry, window))
                self.assertTrue(gui.instrument_window(window))
                self.assertTrue(gui.gui_matches(entry, self.capture(entry["command"])))
                with (
                    tempfile.TemporaryDirectory() as state,
                    patch.dict(os.environ, {"XDG_STATE_HOME": state}),
                    patch.object(gui.subprocess, "Popen") as launch,
                ):
                    controller = object.__new__(gui.Controller)
                    controller.config = {"guis": {"layout": entry}}
                    controller.args = SimpleNamespace(dry_run=False)
                    controller.launch("layout")
                    self.assertEqual(launch.call_args.args[0], entry["command"])
                    self.assertEqual(launch.call_args.kwargs["cwd"], "/home/xsup")
                if "-e" in command:
                    self.assertEqual(
                        entry["command"][-4:], ["-e", "bash", "-c", "exit"]
                    )

    def test_distinct_layouts_do_not_match(self):
        first = self.capture(["konsole", "--layout", "/layouts/icc.json"])
        second = self.capture(["konsole", "--layout", "/layouts/rtc.json"])
        _, entry = gui.registration(first)
        self.assertFalse(gui.gui_matches(entry, second))

    def test_option_forms_and_relative_paths(self):
        relative = self.capture(
            ["konsole", "--layout=bin/gui_config/cacao-icc-konsole-layout.json"]
        )
        absolute = self.capture(
            [
                "konsole",
                "--nofork",
                "--layout",
                "/home/xsup/bin/gui_config/cacao-icc-konsole-layout.json",
            ]
        )
        _, entry = gui.registration(relative)
        self.assertTrue(gui.gui_matches(entry, absolute))

    def test_plain_terminal_and_child_flags_are_not_layouts(self):
        for command in (
            ["konsole"],
            ["konsole", "-e", "app", "--layout", "/child/file.json"],
            ["konsole", "--layout"],
            ["konsole", "--layout="],
            ["konsole", "--new-tab", "--layout", "/layouts/file.json"],
        ):
            with self.subTest(command=command):
                window = self.capture(command)
                _, entry = gui.registration(window)
                self.assertEqual(entry["command"], [])
                self.assertIn("title_regex", entry["match"])
                self.assertFalse(gui.instrument_window(window))

    def test_child_arguments_remain_significant(self):
        base = ["konsole", "--tabs-from-file", "/layouts/tabs.txt", "-e", "bash", "-c"]
        first, second = (
            self.capture(base + ["exit"]),
            self.capture(base + ["different"]),
        )
        _, entry = gui.registration(first)
        self.assertFalse(gui.gui_matches(entry, second))
        self.assertEqual(first.command[-4:], ["-e", "bash", "-c", "exit"])

    def test_unrelated_layout_not_auto_discovered(self):
        window = self.capture(["konsole", "--layout", "/layouts/personal.json"])
        self.assertTrue(window.command)
        self.assertFalse(gui.instrument_window(window))

    def test_existing_window_show_does_not_launch(self):
        window = self.capture(["konsole", "--layout", "/layouts/icc.json"])
        _, entry = gui.registration(window)
        window.title = "Different title"
        controller = object.__new__(gui.Controller)
        controller.config = {"guis": {"icc": entry}, "groups": {}}
        controller.args = SimpleNamespace(dry_run=True)
        controller.tool = SimpleNamespace(snapshot=lambda: [window])
        with patch.object(controller, "launch") as launch:
            self.assertTrue(controller.arrange(show=True))
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
