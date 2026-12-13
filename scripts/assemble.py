"""Convert complete evaluation folders or test acoustics into new room tables."""
from pathlib import Path
import csv, argparse, shutil, math
from collections import defaultdict
from results import ROOT, read, write, METRICS


def reduce(rows, fields, poses):
    by = defaultdict(dict)
    for r in rows:
        k, q = r["room_id"], r["sample_id"]
        if q in by[k] or poses.get(q) != k:
            raise ValueError((k, q))
        by[k][q] = r
    if sum(map(len, by.values())) != len(poses):
        raise ValueError("Incomplete evaluation")
    for room, items in sorted(by.items()):
        vals = {f: math.fsum(float(r[f]) for r in items.values()) / len(items) for f in fields}
        yield dict(room_id=room, poses=len(items), **vals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--evaluations", type=Path)
    p.add_argument("--acoustic", type=Path)
    a = p.parse_args()
    if not (a.evaluations or a.acoustic):
        p.error("Provide evaluation or acoustic results")
    poses = {r["pose_id"]: r["room_id"] for r in read(a.data / "poses.csv") if r["split"] == "test"}
    if len(poses) != 1760:
        raise ValueError("Test keys")
    a.output.mkdir(parents=True, exist_ok=False)
    for f in ["selection.csv", "materials.csv"]:
        shutil.copyfile(ROOT / "results" / f, a.output / f)
    if a.evaluations:
        import json

        rows = []
        for r in read(ROOT / "results/room_metrics.csv"):
            if r["room_id"] != min(poses.values()):
                continue
            group = {k: r[k] for k in ["weight_id", "model", "material", "signal"]}
            folder = a.evaluations / r["weight_id"]
            run = json.loads((folder / "run.json").read_text())
            if any(run[k] != r[k] for k in ("model", "signal")):
                raise ValueError(folder)
            rows.extend(
                {**group, **x}
                for x in reduce(read(folder / (r["material"] + ".csv")), METRICS, poses)
            )
        write(a.output / "room_metrics.csv", rows)
    else:
        shutil.copyfile(ROOT / "results/room_metrics.csv", a.output / "room_metrics.csv")
    if a.acoustic:
        by = defaultdict(list)
        for r in read(a.acoustic):
            by[r["material"]].append(
                dict(
                    sample_id=r["pose_id"],
                    room_id=r["room_id"],
                    Gamma=r["Gamma"],
                    mean_abs_delta_E=abs(float(r["delta_E_dB"])),
                )
            )
        if len(by) != 9:
            raise ValueError("Material coverage")
        out = [
            dict(material=m, **x)
            for m, rr in sorted(by.items())
            for x in reduce(rr, ["mean_abs_delta_E", "Gamma"], poses)
        ]
        write(a.output / "acoustic_rooms.csv", out)
    else:
        shutil.copyfile(ROOT / "results/acoustic_rooms.csv", a.output / "acoustic_rooms.csv")


if __name__ == "__main__":
    main()
