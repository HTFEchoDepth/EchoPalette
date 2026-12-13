"""Export the scientific arrays for one of the three observation figures."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reader import load_pose
from frontend import rir_to_input
from coherence import compare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure", choices=["3", "6", "7"])
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    if a.figure == "6":
        import torch
        from networks import build_model, forward_meters
        from safetensors.torch import load_file

        if not a.weights:
            p.error("Figure 6 requires --weights")
        net = build_model("echonet").eval()
        net.load_state_dict(load_file(a.weights / "lfm_echonet.safetensors"), strict=True)
    a.output.mkdir(parents=True, exist_ok=False)
    with (ROOT / "results/figure_samples.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["figure"] != a.figure:
            continue
        q = r["pose_id"]
        k = q.split("__")[0]
        file = next(a.data.glob("*_" + k + ".h5"))
        h, rgb, gt = load_pose(file, q, "gypsum")
        arrays = {"depth_m": gt}
        if a.figure == "3":
            stages = rir_to_input(h, np.load(a.data / "lfm.npy"), intermediates=True)
            arrays.update(
                habitat_rgb=rgb,
                display_rgb=np.load(a.data / "figure3_rgb.npy")[int(r["row"]) - 1],
                rir70=h,
                linear_stft=stages["stft"],
                echo=stages["echo"],
            )
        elif a.figure == "6":
            for m in ["gypsum", "acoustic_tile", "brick"]:
                hh = load_pose(file, q, m)[0]
                x = rir_to_input(hh, np.load(a.data / "lfm.npy"))["model_input"]
                with torch.no_grad():
                    arrays[m] = forward_meters(net, torch.from_numpy(x)[None], "echonet")[
                        0, 0
                    ].numpy()
        else:
            spec = json.loads((ROOT / "configs/analysis.json").read_text())
            for m in ["acoustic_tile", "concrete_block"]:
                for i, ear in enumerate(load_pose(file, q, m)[0]):
                    v = compare(ear, h[i], spec)
                    arrays[m + ("_left" if i == 0 else "_right")] = v["rho2"]
                    arrays.update(hz=v["frequencies_hz"], center_ms=v["center_ms"])
        for name, x in arrays.items():
            np.save(a.output / (q + "_" + name + ".npy"), x, allow_pickle=False)
        print(q, sorted(arrays))


if __name__ == "__main__":
    main()
