"""Recompute the two descriptors for each matched pair in the test split."""
import csv, json, sys, argparse
from pathlib import Path
import numpy as np
import h5py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coherence import compare, transform, compare_transforms
from reader import MATERIALS

SPEC = json.loads((ROOT / "configs/analysis.json").read_text())


def pairs(file):
    with h5py.File(file) as f:
        names = list(f["material_slug"].asstr()[:])
        if names != MATERIALS or f.attrs["split"] != "test" or f.attrs["fs_hz"] != 44100:
            raise ValueError(file)
        for pose, h in zip(f["pose_id"].asstr()[:], f["rir70"]):
            ref = [transform(ear, SPEC) for ear in h[0]]
            energy = np.sum(h * h, axis=(1, 2)) / SPEC["fs_hz"]
            for j, mat in enumerate(names[1:], 1):
                g = []
                for ear, (y, freq) in zip(h[j], ref):
                    x, _ = transform(ear, SPEC)
                    result = compare_transforms(x, y, freq, SPEC)["bands"][-1]
                    if result["status"] != "OK":
                        raise ValueError((pose, mat, result))
                    g.append(result["gamma"])
                yield dict(
                    pose_id=pose,
                    room_id=f.attrs["room_id"],
                    material=mat,
                    delta_E_dB=10 * np.log10(energy[j] / energy[0]),
                    Gamma=np.mean(g),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.output.open("x", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["pose_id", "room_id", "material", "delta_E_dB", "Gamma"]
        )
        writer.writeheader()
        for k in (ROOT / "splits/test.txt").read_text().splitlines():
            a = list(pairs(args.data / ("test_" + k + ".h5")))
            if len({(r["pose_id"], r["material"]) for r in a}) != 1440:
                raise ValueError(k)
            writer.writerows(a)
            print(k, len(a), flush=True)
