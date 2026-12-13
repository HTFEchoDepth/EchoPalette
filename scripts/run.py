"""Evaluate a selected checkpoint or run the original training schedules."""
import sys, os, json, random, argparse, csv, hashlib
from pathlib import Path
from functools import partial
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from networks import build_model, forward_meters
from metrics import sample_metrics, aggregate_metrics
from learning import make_optimizer, learning_rate, train_epoch
from frontend import rir_to_input
from reader import MATERIALS, SIGNALS

TARGETS = ["acoustic_tile", "concrete_block"]


def config(name):
    return json.loads((ROOT / "configs" / (name + ".json")).read_text())


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


class Observations(Dataset):
    """Each training item uses a single paired pose and material."""

    def __init__(self, data, split, signal, material, room=None, pose=None):
        if split not in ("train", "val", "test") or signal not in SIGNALS:
            raise ValueError("Unknown partition or signal")
        self.j = MATERIALS.index(material)
        p = data / (signal + ".npy")
        if digest(p) != config(signal)["sha256"]:
            raise ValueError("Excitation SHA-256 mismatch")
        self.u = np.load(p, allow_pickle=False)
        rooms = (ROOT / "splits" / (split + ".txt")).read_text().splitlines()
        if room:
            if split != "test" or room not in rooms:
                raise ValueError("Expected a test room")
            rooms = [room]
        index = {}
        for k in rooms:
            p = data / (split + "_" + k + ".h5")
            with h5py.File(p) as f:
                if (
                    f.attrs["room_id"] != k
                    or f.attrs["split"] != split
                    or f.attrs["channels"] != "left,right"
                    or f.attrs["fs_hz"] != 44100
                    or list(f["material_slug"].asstr()[:]) != MATERIALS
                    or f["rir70"].shape != (160, 10, 2, 3087)
                ):
                    raise ValueError(p)
                for i, q in enumerate(f["pose_id"].asstr()[:]):
                    if q in index or not q.startswith(k + "__"):
                        raise ValueError(q)
                    index[q] = (p, i, k)
        ordered = (
            list(index)
            if split == "test"
            else (ROOT / "splits" / (split + "_poses.txt")).read_text().splitlines()
        )
        if len(ordered) != 160 * len(rooms) or set(ordered) != set(index):
            raise ValueError("Pose coverage")
        if pose and (split != "test" or pose not in index):
            raise ValueError(pose)
        self.rows = [(q, *index[q]) for q in ([pose] if pose else ordered)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        q, p, row, k = self.rows[i]
        with h5py.File(p) as f:
            h = f["rir70"][row, self.j]
            gt = f["depth_m"][row]
        x = rir_to_input(h, self.u)["model_input"]
        return dict(
            audio=torch.from_numpy(x), depth_m=torch.from_numpy(gt[None]), sample_id=q, room_id=k
        )


@torch.inference_mode()
def evaluate(net, ds, forward, batch_size, output=None):
    net.eval()
    device = next(net.parameters()).device
    rows = []
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(42),
    )
    for b in loader:
        pred = forward(net, b["audio"].to(device)).cpu().numpy()[:, 0]
        for q, k, p, g in zip(b["sample_id"], b["room_id"], pred, b["depth_m"].numpy()[:, 0]):
            rows.append(dict(sample_id=q, room_id=k, **sample_metrics(g, p)))
    if output:
        with output.open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return aggregate_metrics(rows)


def save_best(path, net):
    tmp = path.with_suffix(".tmp")
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in net.state_dict().items()}, tmp)
    os.replace(tmp, path)


def train(a, cfg, net, forward):
    adaptation = a.mode != "baseline"
    material = a.target if a.mode == "adapt" else "gypsum"
    selectors = (
        [a.target] if a.mode == "adapt" else (TARGETS if a.mode == "continue" else ["gypsum"])
    )
    gen = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(
        Observations(a.data, "train", a.signal, material),
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=gen,
        num_workers=0,
        drop_last=False,
    )
    val = {
        m: Observations(a.data, "val", a.signal, m)
        for m in (["gypsum"] + TARGETS if adaptation else ["gypsum"])
    }
    opt = make_optimizer(net, cfg)
    best = {}
    for ep in range(0 if adaptation else 1, cfg["epochs"] + 1):
        tm = None
        if ep:
            for g in opt.param_groups:
                g["lr"] = learning_rate(cfg, ep)
            tm = train_epoch(net, opt, loader, cfg, forward, lambda _: None)
        report = {m: evaluate(net, ds, forward, 32) for m, ds in val.items()}
        for m in selectors:
            score = report[m]["room_macro"]["rmse"]
            if m not in best or score < best[m]["score"]:
                save_best(a.output / ("best_" + m + ".safetensors"), net)
                best[m] = dict(epoch=ep, score=score)
        with (a.output / "history.jsonl").open("a") as f:
            print(
                json.dumps(dict(epoch=ep, training=tm, val=report, best=best), allow_nan=False),
                file=f,
            )
        print(ep, best, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["evaluate", "baseline", "adapt", "continue"])
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", choices=["echonet", "batnet", "ahmf"], required=True)
    p.add_argument("--signal", choices=SIGNALS, default="lfm")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--target", choices=TARGETS)
    p.add_argument("--materials", choices=MATERIALS, nargs="+", default=MATERIALS)
    p.add_argument("--room")
    p.add_argument("--pose")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    adapt = a.mode in ("adapt", "continue")
    if adapt and a.signal != "lfm":
        p.error("Use LFM for adaptation")
    if (a.mode == "adapt") != bool(a.target):
        p.error("Only adapt takes a required --target")
    if (a.mode != "baseline") != bool(a.checkpoint):
        p.error("Provide --checkpoint for evaluation and adaptation only")
    if a.mode != "evaluate" and (a.room or a.pose):
        p.error("Subsets apply to evaluation only")
    if a.pose and not a.room:
        p.error("Select a room with --pose")
    cfg = config(a.model + ("_adapt" if adapt else ""))
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    net = build_model(a.model)
    if a.checkpoint:
        net.load_state_dict(load_file(a.checkpoint), strict=True)
    net.to(a.device)
    forward = partial(forward_meters, name=a.model)
    a.output.mkdir(parents=True, exist_ok=False)
    info = dict(
        model=a.model,
        mode=a.mode,
        signal=a.signal,
        target=a.target,
        config=cfg,
        device=a.device,
        torch=torch.__version__,
        room=a.room,
        pose=a.pose,
        checkpoint_sha256=digest(a.checkpoint) if a.checkpoint else None,
    )
    (a.output / "run.json").write_text(json.dumps(info, indent=2))
    if a.mode == "evaluate":
        report = {}
        for m in a.materials:
            ds = Observations(a.data, "test", a.signal, m, a.room, a.pose)
            report[m] = evaluate(net, ds, forward, 1, a.output / (m + ".csv"))
            print(m, len(ds), report[m]["room_macro"], flush=True)
        (a.output / "metrics.json").write_text(json.dumps(report, indent=2))
    else:
        train(a, cfg, net, forward)


if __name__ == "__main__":
    main()
