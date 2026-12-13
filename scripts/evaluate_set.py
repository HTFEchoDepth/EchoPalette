"""Evaluate all unique selected weights. No training or network access."""
from pathlib import Path
import argparse, csv, subprocess, sys
from run import digest, MATERIALS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--check-only", action="store_true", help="Verify weight files and print planned jobs"
    )
    a = p.parse_args()
    with (a.weights / "weights.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 21 or len({r["id"] for r in rows}) != 21:
        raise ValueError("Expected all unique checkpoints")
    jobs = []
    for r in rows:
        ident = r["id"]
        if not ident.replace("_", "").isalnum() or r["file"] != ident + ".safetensors":
            raise ValueError(ident)
        path = a.weights / r["file"]
        if path.is_symlink() or digest(path) != r["sha256"]:
            raise ValueError(path)
        baseline = r["kind"] == "baseline"
        signal = ident.rsplit("_", 1)[0] if baseline else "lfm"
        materials = MATERIALS if baseline else ["gypsum", "acoustic_tile", "concrete_block"]
        jobs.append(
            [
                sys.executable,
                str(Path(__file__).with_name("run.py")),
                "evaluate",
                str(a.data),
                str(a.output / ident),
                "--model",
                r["model"],
                "--signal",
                signal,
                "--checkpoint",
                str(path),
                "--device",
                a.device,
                "--materials",
                *materials,
            ]
        )
    if a.check_only:
        for job in jobs:
            print(job)
        return
    a.output.mkdir(parents=True, exist_ok=False)
    for job in jobs:
        subprocess.run(job, check=True)


if __name__ == "__main__":
    main()
