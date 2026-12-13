"""Read one matched observation and reconstruct its input on the CPU."""
from pathlib import Path
import argparse
import h5py
import numpy as np
from frontend import rir_to_input

MATERIALS = "gypsum wood_thin glass acoustic_tile concrete_block concrete_block_painted brick concrete concrete_rough plaster_cmu".split()
SIGNALS = ["lfm", "ess", "mls_finite", "speech_fixed"]


def load_pose(room_file, pose_id, material):
    with h5py.File(room_file, "r") as f:
        names = list(f["material_slug"].asstr()[:])
        if names != MATERIALS or f.attrs["fs_hz"] != 44100 or f.attrs["channels"] != "left,right":
            raise ValueError("Incompatible room schema")
        ids = list(f["pose_id"].asstr()[:])
        if len(ids) != len(set(ids)) or len(ids) != 160:
            raise ValueError("Invalid pose list")
        i = ids.index(pose_id)
        return (f["rir70"][i, names.index(material)], f["rgb"][i], f["depth_m"][i])


def inputs(room_file, pose_id, material):
    h, _, depth = load_pose(room_file, pose_id, material)
    for name in SIGNALS:
        u = np.load(Path(room_file).parent / (name + ".npy"), allow_pickle=False)
        yield name, rir_to_input(h, u, intermediates=True), depth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room", type=Path)
    parser.add_argument("pose")
    parser.add_argument(
        "--materials", nargs="+", choices=MATERIALS, default=["gypsum", "acoustic_tile"]
    )
    args = parser.parse_args()
    for mat in args.materials:
        for signal, stages, depth in inputs(args.room, args.pose, mat):
            print(
                mat,
                signal,
                stages["echo"].shape,
                stages["stft"].shape,
                stages["model_input"].shape,
                depth.shape,
                float(np.linalg.norm(stages["model_input"])),
            )
