"""Check exact processed waveforms and optionally regenerate the speech excerpt."""
import argparse, hashlib, sys, json
from pathlib import Path
import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from frontend import make_source, FS, CHIRP_SAMPLES


def regenerate(speech):
    u, b, _ = make_source()
    yield "lfm", u
    t = np.arange(CHIRP_SAMPLES, dtype=np.float64) / FS
    window = signal.windows.tukey(len(t), 0.1, sym=True)
    length = 0.1 / np.log(4000 / 125)
    seq, _ = signal.max_len_seq(13, state=np.ones(13, dtype=int), taps=[12, 11, 8], length=8191)
    raw = {
        "ess": np.sin(2 * np.pi * 125 * length * np.expm1(t / length)),
        "mls_finite": 2 * seq[: len(t)].astype(float) - 1,
    }
    if speech:
        import soundfile as sf

        meta = json.loads((ROOT / "configs/speech_fixed.json").read_text())["parameters"]
        if hashlib.sha256(speech.read_bytes()).hexdigest() != meta["original_sha256"]:
            raise ValueError("Wrong LibriSpeech file")
        a, rate = sf.read(speech, dtype="float64")
        if rate != 22050 or a.ndim != 1:
            raise ValueError("Unexpected speech format")
        raw["speech_fixed"] = signal.resample_poly(a[6615:8820], 2, 1)
    for name, x in raw.items():
        probe = x * window
        if name != "ess":
            probe = signal.sosfilt(
                signal.butter(4, 125, btype="highpass", fs=FS, output="sos"), probe
            )
        full = signal.convolve(probe, b, mode="full", method="direct")
        yield name, full * np.sqrt(np.dot(u, u) / np.dot(full, full))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--speech", type=Path)
    a = p.parse_args()
    generated = dict(regenerate(a.speech))
    for name in ("lfm", "ess", "mls_finite", "speech_fixed"):
        path = a.data / (name + ".npy")
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != json.loads((ROOT / "configs" / (name + ".json")).read_text())["sha256"]
        ):
            raise ValueError(path)
        u = np.load(path, allow_pickle=False)
        err = float(abs(u - generated[name]).max()) if name in generated else None
        print(name, "energy", np.dot(u, u) / FS, "max abs error", err)
        if err is not None and err > 1e-12:
            raise ValueError(name)
