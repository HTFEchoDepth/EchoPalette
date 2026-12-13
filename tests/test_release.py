import os, sys, unittest, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from reader import MATERIALS, load_pose
from frontend import make_source, rir_to_input
from metrics import aggregate_metrics, sample_metrics
from results import compute, macro, read
from coherence import compare
import json


class TestRelease(unittest.TestCase):
    def test_poses(self):
        rooms = [
            set((ROOT / "splits" / (s + ".txt")).read_text().splitlines())
            for s in ("train", "val", "test")
        ]
        self.assertEqual([len(r) for r in rooms], [60, 11, 11])
        self.assertEqual(len(set.union(*rooms)), 82)
        for split, allowed in zip(("train", "val"), rooms):
            ids = (ROOT / "splits" / (split + "_poses.txt")).read_text().splitlines()
            self.assertEqual(len(set(ids)), len(allowed) * 160)
            self.assertEqual(set(q.split("__")[0] for q in ids), allowed)

    def test_frontend(self):
        u = make_source()[0]
        h = np.zeros((2, 4096))
        h[:, 0] = [1, 2]
        h[:, 3087] = 1e3
        v = rir_to_input(h, u, intermediates=True)
        self.assertEqual(v["model_input"].shape, (2, 256, 256))
        self.assertEqual(v["stft"].shape, (2, 180, 66))
        self.assertEqual(v["echo"].shape, (2, 8378))
        np.testing.assert_allclose(v["echo"][0, :5292], u * 0.1, atol=1e-14)
        np.testing.assert_array_equal(v["model_input"], rir_to_input(h[:, :3087], u)["model_input"])

    def test_metrics(self):
        rows = []
        for room, error in [("a", 1), ("a", 1), ("b", 4)]:
            r = sample_metrics(
                [np.nan, 0.01, 1.0, 30.0, 31.0], [1, 2, 1.0 + error, 30.0 + error, 1]
            )
            self.assertEqual(r["valid_pixels"], 2)
            rows.append(dict(room_id=room, **r))
        self.assertEqual(aggregate_metrics(rows)["room_macro"]["rmse"], 2.5)
        self.assertEqual(sample_metrics([1], [1.25])["delta1"], 0)
        with self.assertRaises(ValueError):
            sample_metrics([0], [np.nan])
        with self.assertRaises(ValueError):
            macro([{"room_id": "a", "poses": 160}] * 2, [], [], {"a"})

    def test_gamma(self):
        h = np.random.default_rng(42).normal(size=3087)
        v = compare(h, 2 * h, json.loads((ROOT / "configs/analysis.json").read_text()))
        self.assertLess(abs(v["bands"][-1]["gamma"]), 1e-12)

    def test_signal_metadata(self):
        from results import SIGNALS, MODELS

        baseline = {s + "_" + n: (s, n) for s in SIGNALS for n in MODELS}
        labels = dict(baseline)
        for r in read(ROOT / "results/selection.csv"):
            labels[r["weight_id"]] = ("lfm", r["model"])
        found = set()
        for row in read(ROOT / "results/room_metrics.csv"):
            key = row["weight_id"]
            self.assertEqual((row["signal"], row["model"]), labels[key])
            found.add(key)
        self.assertEqual(found, set(labels))
        self.assertEqual(len(found), 21)

    def test_results(self):
        with tempfile.TemporaryDirectory() as out:
            report = compute(ROOT / "results", Path(out))
            self.assertEqual(report["conditions"], 120)
            values = read(Path(out) / "values.csv")
            self.assertEqual(len({(r["group"], r["key"]) for r in values}), 271)

    @unittest.skipUnless(
        os.environ.get("ECHOPALETTE_DATA"), "set ECHOPALETTE_DATA for the real-room test"
    )
    def test_matched(self):
        folder = Path(os.environ["ECHOPALETTE_DATA"])
        pairs = [
            load_pose(folder / "test_ROOM_P2V1_03.h5", "ROOM_P2V1_03__Q1_03__YAW45", m)
            for m in MATERIALS
        ]
        for h, rgb, gt in pairs:
            self.assertEqual(h.shape, (2, 3087))
            self.assertTrue(np.isfinite(h).all())
            np.testing.assert_array_equal(gt, pairs[0][2])
            np.testing.assert_array_equal(rgb, pairs[0][1])
        self.assertFalse(np.array_equal(pairs[0][0], pairs[3][0]))


if __name__ == "__main__":
    unittest.main()
