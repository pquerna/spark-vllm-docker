import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ds41_runtime as ds


class TestDS41(unittest.TestCase):
    def cli(self, *flags):
        return subprocess.run([sys.executable, "run-recipe.py",
            "recipes/4x-spark-cluster/deepseek-v4.1-flash-ds41.yaml", *flags],
            cwd=ROOT, capture_output=True, text=True)

    def test_setup_dry_run(self):
        result = self.cli("--setup", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        for key in (ds.LOCK["commit"], ds.LOCK["revision"], "cluster sync", "--unqualified-shape"):
            self.assertIn(key, result.stdout)
        self.assertNotIn("launch-cluster", result.stdout)

    def test_incompatible_options(self):
        for arg in ("--solo", "--discover", "--force-build", "--unknown"):
            self.assertNotEqual(self.cli("--dry-run", arg).returncode, 0)

    def test_stop_never_starts(self):
        self.assertEqual(ds.plan("stop")[0][-5:], ["cluster", "stop", "--parallel", "--remove", "--apply"])

    def test_bad_snapshot_and_shared_links(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ds, "HUB", Path(tmp)):
            repo = ds.HUB/("models--"+ds.LOCK["model"].replace("/", "--"))
            snap = repo/"snapshots"/ds.LOCK["revision"]
            snap.mkdir(parents=True)
            (snap/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{"x":"shard"}}))
            (snap/"config.json").write_text("{}")
            with self.assertRaises(ValueError):
                ds.snapshot_files()
            (repo/"blobs").mkdir()
            (ds.HUB/"blobs").mkdir()
            (ds.HUB/"blobs/content").write_text("model")
            (repo/"blobs/hash").symlink_to("../../blobs/content")
            (snap/"shard").symlink_to("../../blobs/hash")
            paths = ds.snapshot_files()
            self.assertIn("blobs/content", paths)
            self.assertIn(repo.name+"/blobs/hash", paths)

    def test_failure_stops_setup(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ds,"ROOT",Path(tmp)), \
                patch.object(ds,"check_site",return_value=[]), patch.object(ds.subprocess,"run",
                side_effect=subprocess.CalledProcessError(7,"doctor")) as run:
            (Path(tmp)/".git").mkdir()
            self.assertEqual(ds.execute("setup",False),7)
            self.assertEqual(run.call_count,1)
