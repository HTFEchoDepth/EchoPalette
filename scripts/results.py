"""Rebuild the numerical tables and figure coordinates from room means."""
import argparse, csv, json
from pathlib import Path
from itertools import combinations, product
from decimal import Decimal
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr, rankdata

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["echonet", "batnet", "ahmf"]
SIGNALS = ["lfm", "ess", "mls_finite", "speech_fixed"]
METRICS = "rmse mae abs_rel delta1 delta2 delta3".split()
REFERENCE = "gypsum"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(path, data):
    with open(path, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def macro(rows, keys, metrics, expected):
    groups = defaultdict(dict)
    for r in rows:
        key = tuple(r[c] for c in keys)
        k = r["room_id"]
        if k in groups[key] or int(r["poses"]) != 160:
            raise ValueError((k, key))
        groups[key][k] = [float(r[c]) for c in metrics]
    out = {}
    for key, v in groups.items():
        if set(v) != expected or not np.isfinite(list(v.values())).all():
            raise ValueError(key)
        out[key] = dict(zip(metrics, np.mean([v[k] for k in sorted(v)], axis=0)))
    return out


def scattering(rows, names):
    """Keep stored values and a separate shortest round-trip decimal interpretation."""
    data = {
        (r["material"], int(float(r["hz"]))): float(r["value"])
        for r in rows
        if r["parameter"] == "scattering"
    }
    raw = []
    nominal = []
    for m in names:
        ref = [data[REFERENCE, f] for f in (125, 250, 500, 1000, 2000, 4000)]
        x = [data[m, f] for f in (125, 250, 500, 1000, 2000, 4000)]
        if any(float(np.float32(v)) != v for v in x + ref):
            raise ValueError("Expected lossless representation of binary32 coefficients")
        dec = lambda v: Decimal(np.format_float_positional(np.float32(v), unique=True, trim="-"))
        raw.append(float(np.mean(np.abs(np.subtract(x, ref)))))
        nominal.append(float(sum(abs(dec(a) - dec(b)) for a, b in zip(x, ref)) / 6))
    return raw, nominal


def compute(src, output):
    test = set((ROOT / "splits/test.txt").read_text().splitlines())
    if len(test) != 11:
        raise ValueError("Test room count")
    scores = macro(read(src / "room_metrics.csv"), ["weight_id", "material"], METRICS, test)
    desc = macro(
        read(src / "acoustic_rooms.csv"), ["material"], ["mean_abs_delta_E", "Gamma"], test
    )
    selection = {
        (r["model"], r["target"], r["role"]): r["weight_id"] for r in read(src / "selection.csv")
    }
    coeff = read(src / "materials.csv")
    order = {r["material_id"]: r["material"] for r in coeff}
    names = [order["m" + str(j)] for j in range(2, 11)]
    if len(set(names)) != 9 or order["m1"] != REFERENCE:
        raise ValueError("Material order")
    results = []

    def add(group, key, v):
        v = float(v)
        if not np.isfinite(v):
            raise ValueError(key)
        results.append(
            dict(
                group=group,
                key="/".join(key),
                value=v,
                display=format(v, ".4f" if group == "T5" else ".3f"),
            )
        )

    delta = {}
    for n, s in product(MODELS, SIGNALS):
        weight = s + "_" + n
        ref = scores[weight, REFERENCE]
        for c in METRICS:
            add("T5", [n, s, c], ref[c])
        for m in names:
            for c in METRICS:
                delta[n, s, m, c] = scores[weight, m][c] - ref[c]
            add("F4", [m, s, n], delta[n, s, m, "rmse"])
    for n, m in product(MODELS, names[2:4]):
        b = "lfm_" + n
        a = selection[n, m, "adapted"]
        g = selection[n, m, "continued"]
        for label, key in [
            ("target_before", (b, m)),
            ("target_after", (a, m)),
            ("reference_before", (b, REFERENCE)),
            ("reference_after", (a, REFERENCE)),
            ("continued_target", (g, m)),
            ("continued_reference", (g, REFERENCE)),
        ]:
            add("T6", [n, m, label], scores[key]["rmse"])

    def vector(n, s):
        return [delta[n, s, m, "rmse"] for m in names]

    def rho(a, b):
        return float(spearmanr(a, b)[0])

    for s in SIGNALS:
        for a, b in combinations(MODELS, 2):
            add("F5a", [s, a, b], rho(vector(a, s), vector(b, s)))
    for n in MODELS:
        for a, b in combinations(SIGNALS, 2):
            add("F5b", [n, a, b], rho(vector(n, a), vector(n, b)))
    gammas = [
        desc[
            m,
        ]["Gamma"]
        for m in names
    ]
    energies = [
        desc[
            m,
        ]["mean_abs_delta_E"]
        for m in names
    ]
    wins = []
    for n, s in product(MODELS, SIGNALS):
        v = vector(n, s)
        a = rho(energies, v)
        b = rho(gammas, v)
        add("T7", [n, "mean_abs_delta_E", s], a)
        add("T7", [n, "Gamma", s], b)
        if b > a:
            wins.append(n + "/" + s)
    raw, dec = scattering(coeff, names)
    add("F8", ["decimal_average_ranks"], rho(dec, gammas))
    output.mkdir(parents=True, exist_ok=True)
    write(output / "values.csv", results)
    write(
        output / "scattering.csv",
        [
            dict(
                material=m,
                raw=raw[i],
                raw_rank=rankdata(raw)[i],
                decimal=dec[i],
                decimal_rank=rankdata(dec)[i],
                Gamma=gammas[i],
                mean_abs_delta_E=energies[i],
            )
            for i, m in enumerate(names)
        ],
    )
    counts = {
        c: sum(
            int(delta[n, s, m, c] * (1 if c in METRICS[:3] else -1) > 0)
            for n, s, m in product(MODELS, SIGNALS, names)
        )
        for c in METRICS
    }
    report = dict(
        conditions=len(MODELS) * len(SIGNALS) * (1 + len(names)),
        worse=counts,
        gamma_stronger=wins,
        raw_rho=rho(raw, gammas),
        decimal_rho=rho(dec, gammas),
        largest_tile=sum(
            int(max(names, key=lambda m: delta[n, s, m, "rmse"]) == "acoustic_tile")
            for n, s in product(MODELS, SIGNALS)
        ),
        mean_increase={
            m: float(np.mean([delta[n, s, m, "rmse"] for n, s in product(MODELS, SIGNALS)]))
            for m in names
        },
    )
    with (output / "checks.json").open("x") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--source", type=Path, default=ROOT / "results")
    a = p.parse_args()
    print(json.dumps(compute(a.source, a.output), indent=2))
