"""Initialization checks using temporary configs; no desktop is contacted."""

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "guimagic.py"
spec = importlib.util.spec_from_file_location("guimagic_init_tests", SCRIPT)
gui = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gui
spec.loader.exec_module(gui)


class InitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="guimagic-init-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.directory = self.root / "xdg/guimagic"
        self.config = self.directory / "config.json"
        self.env = {
            **os.environ,
            "XDG_CONFIG_HOME": str(self.root / "xdg"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self.env.pop("GUIMAGIC_CONFIG", None)

    def cli(self, *args, answer="", ok=True):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            env=self.env,
            input=answer,
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result

    def test_default_installs_assets_and_rebases_commands_and_matches(self):
        self.cli("init")
        data = json.loads(self.config.read_text())
        original = json.loads((SCRIPT.parent / "configs/AOC_config.json").read_text())
        self.assertEqual(data["groups"], original["groups"])
        for key in data["guis"]:
            self.assertEqual(
                data["guis"][key]["geometry"], original["guis"][key]["geometry"]
            )
        for name in (
            "cacao-icc-konsole-layout.json",
            "cacao-rtc-konsole-layout.json",
            "cursesINDI-konsole-layout.json",
            "xctrl-konsole-layout.txt",
            "icc.qss",
            "rtc.qss",
            "xctrl.qss",
        ):
            self.assertTrue((self.directory / name).is_file())
        for key, style in (
            ("icc-konsole", "icc"),
            ("rtc-konsole", "rtc"),
            ("aoc-konsole", "xctrl"),
            ("cursesindi-konsole", None),
        ):
            entry = data["guis"][key]
            command = entry["command"]
            layout_option = "--tabs-from-file" if key == "aoc-konsole" else "--layout"
            layout = Path(command[command.index(layout_option) + 1])
            self.assertEqual(layout.parent, self.directory)
            self.assertIn(str(layout), entry["match"]["args"])
            self.assertNotIn("-stylesheet", entry["match"]["args"])
            if style:
                self.assertEqual(
                    command[command.index("-stylesheet") + 1],
                    str(self.directory / (style + ".qss")),
                )
            self.assertEqual(
                gui.command_args("konsole", command, entry["cwd"]),
                entry["match"]["args"],
            )
        self.assertEqual(
            data["guis"]["aoc-konsole"]["command"][-4:], ["-e", "bash", "-c", "exit"]
        )
        self.cli("list")

    def test_existing_directory_decline_is_unchanged(self):
        self.directory.mkdir(parents=True)
        self.config.write_text("old config, even if invalid")
        result = self.cli("init", answer="n\n")
        self.assertIn("already exists", result.stdout)
        self.assertEqual(self.config.read_text(), "old config, even if invalid")
        self.assertEqual([p.name for p in self.directory.iterdir()], ["config.json"])

    def test_confirmation_also_applies_to_empty_directory_and_eof(self):
        self.directory.mkdir(parents=True)
        result = self.cli("init")
        self.assertIn("Cancelled", result.stdout)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_confirmed_overwrite_backs_up_and_preserves_unrelated_files(self):
        self.directory.mkdir(parents=True)
        self.config.write_text("old config")
        (self.directory / "icc.qss").write_text("old style")
        (self.directory / "notes.txt").write_text("keep")
        self.cli("init", answer="yes\n")
        self.assertEqual((self.directory / "config.json.bak").read_text(), "old config")
        self.assertEqual((self.directory / "icc.qss.bak").read_text(), "old style")
        self.assertEqual((self.directory / "notes.txt").read_text(), "keep")
        gui.validate(json.loads(self.config.read_text()))

    def test_dry_run_never_writes_or_prompts(self):
        result = self.cli("init", "--dry-run")
        self.assertIn("Would initialize", result.stdout)
        self.assertFalse(self.directory.exists())
        self.directory.mkdir(parents=True)
        self.config.write_text("old")
        self.cli("init", "--dry-run")
        self.assertEqual(self.config.read_text(), "old")
        self.assertEqual([p.name for p in self.directory.iterdir()], ["config.json"])

    def custom(self, command):
        source = self.root / "source"
        source.mkdir()
        data = gui.default_config()
        data["guis"]["custom"] = {
            "name": "Custom",
            "command": command,
            "cwd": str(source),
            "match": gui.command_match("konsole", command, str(source)),
            "geometry": [1, 2, 300, 400],
        }
        path = source / "custom.json"
        path.write_text(json.dumps(data))
        return source, path

    def test_custom_source_assets_and_destination_override(self):
        source, config = self.custom(
            [
                "konsole",
                "--layout=custom-layout.json",
                "-stylesheet",
                "custom.qss",
                "-e",
                "echo",
                "--layout",
                "child-not-a-file",
            ]
        )
        (source / "custom-layout.json").write_text('{"Widgets": []}')
        (source / "custom.qss").write_text("QToolBar { background: blue; }")
        dest = self.root / "another/layout.json"
        self.cli(
            "--config",
            str(dest),
            "init",
            "-c",
            str(config),
            "--backend",
            "xdotool",
            "--selector",
            "terminal",
        )
        data = json.loads(dest.read_text())
        self.assertEqual(data["backend"], "xdotool")
        self.assertEqual(data["selector"]["mode"], "terminal")
        entry = data["guis"]["custom"]
        self.assertEqual(entry["command"][2], str(dest.parent / "custom-layout.json"))
        self.assertEqual(entry["command"][4], str(dest.parent / "custom.qss"))
        self.assertEqual(
            entry["command"][-4:], ["-e", "echo", "--layout", "child-not-a-file"]
        )
        self.assertEqual(
            (dest.parent / "custom.qss").read_text(),
            (source / "custom.qss").read_text(),
        )

    def test_selector_override_without_selector_settings(self):
        source = self.root / "minimal.json"
        source.write_text('{"version": 2, "guis": {}, "groups": {}}')
        self.cli("init", "-c", str(source), "--selector", "terminal")
        self.assertEqual(
            json.loads(self.config.read_text())["selector"]["mode"], "terminal"
        )

    def test_missing_source_reports_cli_error(self):
        source = self.root / "missing.json"
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            status = gui.main(["init", "-c", str(source)])
        self.assertEqual(status, 1)
        self.assertEqual(
            stderr.getvalue().strip(),
            f"guimagic: Source config does not exist: {source}",
        )

    def test_missing_asset_and_bad_source_fail_before_writing(self):
        source, config = self.custom(["konsole", "--layout", "missing.json"])
        self.cli("init", "-c", str(config), ok=False)
        self.assertFalse(self.directory.exists())
        config.write_text("invalid json")
        self.cli("init", "-c", str(config), ok=False)
        self.assertFalse(self.directory.exists())

    def test_style_changes_do_not_change_layout_identity(self):
        plain = ["konsole", "--layout", "/layouts/icc.json"]
        styled = ["konsole", "-stylesheet", "/styles/icc.qss", *plain[1:]]
        self.assertEqual(
            gui.command_args("konsole", plain, "/"),
            gui.command_args("konsole", styled, "/"),
        )
        captured = gui.konsole_layout_args(styled, "/")
        self.assertIn("/styles/icc.qss", captured)
        child = [*plain, "-e", "app", "-stylesheet", "child.qss"]
        self.assertEqual(
            gui.command_args("konsole", child, "/")[-2:], ["-stylesheet", "child.qss"]
        )

    def test_installed_asset_lookup_uses_distribution_file_location(self):
        class Distribution:
            files = [Path("../../../share/guimagic/configs/AOC_config.json")]

            def locate_file(self, item):
                return self_root / "share/guimagic/configs/AOC_config.json"

        self_root = self.root
        with (
            patch.object(gui, "__file__", str(self.root / "site-packages/guimagic.py")),
            patch.object(
                gui.importlib.metadata, "distribution", return_value=Distribution()
            ),
        ):
            self.assertEqual(
                gui.bundled_config_directory(), self.root / "share/guimagic/configs"
            )


if __name__ == "__main__":
    unittest.main()
