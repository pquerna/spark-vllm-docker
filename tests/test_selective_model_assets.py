#!/usr/bin/env python3
"""Consumer-level selective recipe downloads with a local Hugging Face CLI stub."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = "test.invalid/primary"
ADDITIONAL = "test.invalid/additional"
PRIMARY_REVISION = "a" * 40
ADDITIONAL_REVISION = "b" * 40
SELECTED_FILES = [
    "model-00047-of-00048.safetensors",
    "model-00048-of-00048.safetensors",
    "model.safetensors.index.json",
    "config.json",
]
MOCK_UVX = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
with Path(os.environ["TEST_UVX_LOG"]).open("a") as log:
    log.write(json.dumps(args) + "\n")
if args[:3] == ["hf", "cache", "ls"]:
    print("[]")
    sys.exit(0)
assert args[:2] == ["hf", "download"], args
model = args[2]
revision = args[args.index("--revision") + 1] if "--revision" in args else "f" * 40
files = args[args.index("--include") + 1:] if "--include" in args else ["config.json", "full-model.safetensors"]
repo = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + model.replace("/", "--"))
snapshot = repo / "snapshots" / revision
snapshot.mkdir(parents=True, exist_ok=True)
for filename in files:
    path = snapshot / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    path.write_text("downloaded fixture")
print(snapshot)
'''


class SelectiveModelAssetsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="selective-model-assets-")
        self.addCleanup(temporary.cleanup)
        self.fixture = Path(temporary.name)
        self.home = self.fixture / "home"
        self.hub = self.home / ".cache/huggingface/hub"
        self.hub.mkdir(parents=True)
        self.bin = self.fixture / "bin"
        self.bin.mkdir()
        uvx = self.bin / "uvx"
        uvx.write_text(MOCK_UVX)
        uvx.chmod(0o755)
        self.log = self.fixture / "uvx.jsonl"
        self.log.touch()
        self.config = self.fixture / "test.env"
        self.config.touch()
        self.backup = self.fixture / "backup"
        self.backup.mkdir()
        self.env = dict(os.environ)
        for key in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"):
            self.env.pop(key, None)
        self.env.update({
            "HOME": str(self.home),
            "HF_HOME": str(self.hub.parent),
            "HF_HUB_CACHE": str(self.hub),
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "USER": "fixture-user",
            "TEST_UVX_LOG": str(self.log),
        })
        self.recipe_path = self.fixture / "recipe.yaml"
        self.recipe = {
            "name": "Selective asset fixture",
            "recipe_version": "2",
            "container": "unused-fixture-image",
            "command": "echo fixture",
            "model": PRIMARY,
            "additional_models": [ADDITIONAL],
            "model_revisions": {
                PRIMARY: PRIMARY_REVISION,
                ADDITIONAL: ADDITIONAL_REVISION,
            },
            "model_files": {ADDITIONAL: SELECTED_FILES},
        }
        # Preserve the full-model directory-based cache behavior for the primary.
        self.snapshot(PRIMARY, PRIMARY_REVISION).mkdir(parents=True)

    def snapshot(self, model=ADDITIONAL, revision=ADDITIONAL_REVISION):
        return self.hub / ("models--" + model.replace("/", "--")) / "snapshots" / revision

    def complete_selection(self, revision=ADDITIONAL_REVISION):
        snapshot = self.snapshot(revision=revision)
        snapshot.mkdir(parents=True, exist_ok=True)
        for filename in SELECTED_FILES:
            (snapshot / filename).write_text("cached fixture")
        return snapshot

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def run_recipe(self, *flags, recipe=None, success=True):
        self.recipe_path.write_text(yaml.safe_dump(self.recipe if recipe is None else recipe))
        result = subprocess.run(
            [sys.executable, str(ROOT / "run-recipe.py"), str(self.recipe_path),
             "--solo", "--config", str(self.config), "--download-only", *flags],
            cwd=self.fixture, env=self.env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=20,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode == 0, success, output)
        return output

    def run_hf(self, *flags, success=True):
        result = subprocess.run(
            ["bash", str(ROOT / "hf-download.sh"), "--config", str(self.config), *flags],
            cwd=self.fixture, env=self.env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=20,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode == 0, success, output)
        return output

    def expected_selected_call(self):
        return ["hf", "download", ADDITIONAL, "--revision", ADDITIONAL_REVISION,
                "--include", *SELECTED_FILES]

    def test_missing_selected_snapshot_downloads_only_required_files(self):
        self.run_recipe()
        self.assertEqual(self.calls(), [self.expected_selected_call()])
        self.assertEqual(sorted(path.name for path in self.snapshot().iterdir()),
                         sorted(SELECTED_FILES))

    def test_partial_snapshot_downloads_missing_required_files(self):
        snapshot = self.complete_selection()
        (snapshot / SELECTED_FILES[-1]).unlink()
        output = self.run_recipe()
        self.assertIn("Downloading Model", output)
        self.assertEqual(self.calls(), [self.expected_selected_call()])
        self.assertTrue((snapshot / SELECTED_FILES[-1]).is_file())

    def test_empty_selected_snapshot_is_not_treated_as_cached(self):
        self.snapshot().mkdir(parents=True)
        self.run_recipe()
        self.assertEqual(self.calls(), [self.expected_selected_call()])

    def test_broken_selected_symlink_triggers_download(self):
        snapshot = self.complete_selection()
        path = snapshot / SELECTED_FILES[-1]
        path.unlink()
        path.symlink_to("../../blobs/missing")
        self.run_recipe()
        self.assertEqual(self.calls(), [self.expected_selected_call()])
        self.assertTrue(path.is_file())

    def test_complete_symlinked_selection_skips_download(self):
        snapshot = self.complete_selection()
        blobs = snapshot.parent.parent / "blobs"
        blobs.mkdir()
        blob = blobs / "config-blob"
        blob.write_text("cached blob")
        path = snapshot / "config.json"
        path.unlink()
        path.symlink_to("../../blobs/config-blob")
        output = self.run_recipe()
        self.assertIn("already exists in cache", output)
        self.assertEqual(self.calls(), [])

    def test_selected_directory_does_not_count_as_file(self):
        snapshot = self.complete_selection()
        path = snapshot / SELECTED_FILES[-1]
        path.unlink()
        path.mkdir()
        output = self.run_recipe("--dry-run")
        self.assertIn(f"Would download model: {ADDITIONAL}@{ADDITIONAL_REVISION}", output)
        self.assertEqual(self.calls(), [])

    def test_complete_other_revision_does_not_satisfy_selection(self):
        self.complete_selection(revision="c" * 40)
        self.run_recipe()
        self.assertEqual(self.calls(), [self.expected_selected_call()])

    def test_dry_run_states_selection_without_invoking_download(self):
        output = self.run_recipe("--dry-run")
        self.assertIn("selected files: " + ", ".join(SELECTED_FILES), output)
        self.assertIn(f"Would download model: {ADDITIONAL}@{ADDITIONAL_REVISION}", output)
        self.assertEqual(self.calls(), [])

    def test_cached_dry_run_still_states_selection(self):
        self.complete_selection()
        output = self.run_recipe("--dry-run")
        self.assertIn("selected files: " + ", ".join(SELECTED_FILES), output)
        self.assertNotIn("Would download model:", output)
        self.assertEqual(self.calls(), [])

    def test_force_download_retains_selection(self):
        self.complete_selection()
        self.run_recipe("--force-download")
        self.assertEqual(self.calls()[0], ["hf", "download", PRIMARY,
                                         "--revision", PRIMARY_REVISION])
        self.assertEqual(self.calls()[1], self.expected_selected_call())

    def test_omitted_mapping_preserves_full_model_download(self):
        recipe = copy.deepcopy(self.recipe)
        del recipe["model_files"]
        self.run_recipe(recipe=recipe)
        self.assertEqual(self.calls(), [["hf", "download", ADDITIONAL,
                                        "--revision", ADDITIONAL_REVISION]])
        self.assertTrue((self.snapshot() / "full-model.safetensors").is_file())

    def test_primary_can_be_selected_while_additional_model_downloads_in_full(self):
        recipe = copy.deepcopy(self.recipe)
        recipe["model_files"] = {PRIMARY: ["config.json"]}
        self.run_recipe(recipe=recipe)
        self.assertEqual(self.calls(), [
            ["hf", "download", PRIMARY, "--revision", PRIMARY_REVISION,
             "--include", "config.json"],
            ["hf", "download", ADDITIONAL, "--revision", ADDITIONAL_REVISION],
        ])
        self.assertTrue((self.snapshot(PRIMARY, PRIMARY_REVISION) / "config.json").is_file())
        self.assertTrue((self.snapshot() / "full-model.safetensors").is_file())

    def test_schema_v1_full_model_download_is_unchanged(self):
        recipe = {"name": "Legacy fixture", "recipe_version": "1",
                  "container": "unused-fixture-image", "command": "echo fixture",
                  "model": ADDITIONAL}
        self.run_recipe(recipe=recipe)
        self.assertEqual(self.calls(), [["hf", "download", ADDITIONAL]])

    def test_invalid_model_file_mappings_fail_before_download(self):
        invalid = [None, [], "not-a-mapping", {"unknown/model": ["config.json"]},
                   {ADDITIONAL: []}, {ADDITIONAL: "config.json"},
                   {ADDITIONAL: None}, {ADDITIONAL: [None]},
                   {ADDITIONAL: [1]}]
        for mapping in invalid:
            with self.subTest(mapping=mapping):
                recipe = copy.deepcopy(self.recipe)
                recipe["model_files"] = mapping
                output = self.run_recipe("--dry-run", recipe=recipe, success=False)
                self.assertIn("model_files", output)
        self.assertEqual(self.calls(), [])

    def test_invalid_selected_paths_fail_before_download(self):
        invalid = ["", " ", "/config.json", "../config.json", "weights/../../config.json",
                   ".", "..", "./config.json", "weights/./config.json", "weights//config.json",
                   "weights/", "weights\\config.json", "C:/config.json", "*.safetensors",
                   "weights/?.json", "weights/[ab].json", "config\x00.json", "config\n.json"]
        for filename in invalid:
            with self.subTest(filename=filename):
                recipe = copy.deepcopy(self.recipe)
                recipe["model_files"] = {ADDITIONAL: [filename]}
                output = self.run_recipe("--dry-run", recipe=recipe, success=False)
                self.assertIn("exact relative filenames", output)
        self.assertEqual(self.calls(), [])

    def test_schema_v1_rejects_selection_even_when_mapping_is_empty(self):
        recipe = {"name": "Legacy fixture", "recipe_version": "1",
                  "container": "unused-fixture-image", "command": "echo fixture",
                  "model": ADDITIONAL, "model_files": {}}
        output = self.run_recipe("--dry-run", recipe=recipe, success=False)
        self.assertIn("require recipe schema version '2'", output)
        self.assertEqual(self.calls(), [])

    def test_nested_and_space_containing_selected_names_are_preserved(self):
        recipe = copy.deepcopy(self.recipe)
        files = ["weights/model.safetensors", "tokenizer assets/config.json"]
        recipe["model_files"] = {ADDITIONAL: files}
        self.run_recipe(recipe=recipe)
        self.assertEqual(self.calls(), [["hf", "download", ADDITIONAL,
                                        "--revision", ADDITIONAL_REVISION,
                                        "--include", *files]])
        self.assertTrue(all((self.snapshot() / filename).is_file() for filename in files))

    def test_download_model_forwards_repeated_includes_with_worker_sync(self):
        spec = importlib.util.spec_from_file_location("selective_run_recipe", ROOT / "run-recipe.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.object(module.subprocess, "run") as run:
            run.return_value.returncode = 0
            self.assertTrue(module.download_model(ADDITIONAL, ADDITIONAL_REVISION,
                                                 ["peer-one", "peer-two"], SELECTED_FILES))
        expected = [str(ROOT / "hf-download.sh"), ADDITIONAL,
                    "--revision", ADDITIONAL_REVISION]
        for filename in SELECTED_FILES:
            expected.extend(["--include", filename])
        expected.extend(["--copy-to", "peer-one,peer-two", "--copy-parallel"])
        run.assert_called_once_with(expected)

    def test_hf_download_passes_branch_revision_to_hub(self):
        self.run_hf(ADDITIONAL, "--revision", "main", "--include", "config.json")
        self.assertEqual(self.calls(), [["hf", "download", ADDITIONAL,
                                        "--revision", "main", "--include", "config.json"]])

    def test_include_requires_value(self):
        for flags in ((ADDITIONAL, "--include"),
                      (ADDITIONAL, "--include", "--revision", ADDITIONAL_REVISION)):
            with self.subTest(flags=flags):
                output = self.run_hf(*flags, success=False)
                self.assertIn("--include requires a value", output)
        self.assertEqual(self.calls(), [])

    def test_include_rejected_for_every_management_action(self):
        actions = [
            ["--list"], ["--cleanup"], ["--delete", ADDITIONAL],
            ["--backup", ADDITIONAL, "--backup-dir", str(self.backup)],
            ["--backup", ADDITIONAL, "--backup-dir", str(self.backup), "--delete"],
            ["--restore", ADDITIONAL, "--backup-dir", str(self.backup)],
            ["--list-backup", "--backup-dir", str(self.backup)],
        ]
        for flags in actions:
            with self.subTest(flags=flags):
                output = self.run_hf(*flags, "--include", "config.json", success=False)
                self.assertIn("--include requires a download", output)
        self.assertEqual(self.calls(), [])

    def test_revision_keeps_management_action_restrictions(self):
        actions = [["--list"], ["--cleanup"],
                   ["--restore", ADDITIONAL, "--backup-dir", str(self.backup)],
                   ["--list-backup", "--backup-dir", str(self.backup)]]
        for flags in actions:
            with self.subTest(flags=flags):
                output = self.run_hf(*flags, "--revision", "main", success=False)
                self.assertIn("--revision requires a download, --backup, or --delete", output)
        self.assertEqual(self.calls(), [])

    def test_backup_and_delete_still_resolve_cached_revision_selectors(self):
        for flags in (["--delete", ADDITIONAL],
                      ["--backup", ADDITIONAL, "--backup-dir", str(self.backup)]):
            with self.subTest(flags=flags):
                output = self.run_hf(*flags, "--revision", "main", success=False)
                self.assertIn("is not cached", output)
                self.assertNotIn("--revision requires", output)
        self.assertTrue(self.calls())
        self.assertTrue(all(args[:3] == ["hf", "cache", "ls"] for args in self.calls()))


if __name__ == "__main__":
    unittest.main()
