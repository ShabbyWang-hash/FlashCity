"""CPU-only checks for published replay records and input preparation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest


BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load_tool("prepare_matrixcity")
runner = load_tool("run")


class ReplayTests(unittest.TestCase):
    def test_archived_replays(self):
        records = json.loads((BENCH / "archived-results.json").read_text())
        replay = json.loads((BENCH / "replay.json").read_text())
        self.assertEqual(records.keys(), replay["scenes"].keys())
        for scene, ref in records.items():
            archive = replay["archives"][ref["dataset"]]
            self.assertEqual(runner.digest(BENCH / archive["file"]), archive["sha256"])
            runs = replay["scenes"][scene]["runs"]
            self.assertEqual([r["build"] for r in runs], ["manual", "manual", "automatic"])
            for run in runs:
                self.assertEqual(run["mesh_sha256"], ref["mesh_sha256"])
                self.assertEqual(run["views_sha256"], ref["image_list_sha256"])
                self.assertGreater(run["process_seconds"], 0)

    def test_current_results(self):
        records = json.loads((BENCH / "results.json").read_text())
        replay = json.loads((BENCH / "replay.json").read_text())
        self.assertEqual(records.keys(), replay["scenes"].keys())
        self.assertEqual(len({r["executable_sha256"] for r in records.values()}), 1)
        for scene, ref in records.items():
            recipe = "gauu" if ref["dataset"] == "GauU-Scene" else scene
            self.assertEqual(ref["config"], f"configs/{recipe}.json")
            self.assertEqual(runner.digest(BENCH.parent / ref["config"]), ref["config_sha256"])
            self.assertEqual(ref["selected_images_sha256"],
                             replay["scenes"][scene]["selected_images_sha256"])
            self.assertEqual(ref["native"]["samples"], ref["vertices"] + ref["triangles"])
            runs = ref["measured_runs"]
            self.assertEqual(len(runs), 3)
            self.assertEqual(sorted(r["process_seconds"] for r in runs)[1], ref["process_seconds"])
            self.assertEqual(runs[ref["median_trial"] - 1]["process_seconds"], ref["process_seconds"])
            for run in runs:
                self.assertFalse(run["warmup"])
                self.assertEqual(run["mesh_sha256"], ref["mesh_sha256"])
                self.assertEqual(run["executable_sha256"], ref["executable_sha256"])

    def test_pose_only(self):
        count = struct.pack("<Q", 2)
        first = bytes(range(64)) + b"b.png\0"
        second = bytes(reversed(range(64))) + b"a.png\0"
        data = count + first + count + bytes(48) + second + bytes(8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.bin"
            path.write_bytes(data)
            self.assertEqual(prepare.pose_only(path, 2), count + first + bytes(8) + second + bytes(8))
            with self.assertRaises(ValueError):
                prepare.pose_only(path, 1)
            for invalid in (data[:90], data[:-1], data + b"x"):
                path.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    prepare.pose_only(path, 2)

    def test_photo_content_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            views = folder / "views.txt"
            views.write_text("a\nb\n")
            (folder / "a").write_bytes(b"one")
            (folder / "b").write_bytes(b"two")
            original = runner.selected_images_digest(folder, views)
            expected = hashlib.sha256(hashlib.sha256(b"one").digest() + hashlib.sha256(b"two").digest())
            self.assertEqual(original, expected.hexdigest())
            views.write_text("b\na\n")
            self.assertNotEqual(runner.selected_images_digest(folder, views), original)
            views.write_text("a\nb\n")
            (folder / "b").write_bytes(b"Two")
            self.assertNotEqual(runner.selected_images_digest(folder, views), original)

    def test_reject_bad_archive_before_build(self):
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            runner.recorded_binary("MatrixCity", {"file": "matrixcity-source.tar.gz", "sha256": "0" * 64})


if __name__ == "__main__":
    unittest.main()
