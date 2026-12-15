# Experiments

[← EchoPalette](../README.md) · [Dataset](data.md)

<details>
<summary>Environment setup</summary>

<a name="getting-started"></a>
<a name="set-up-echopalette"></a>

Run these commands from the repository root in Bash. Replace `../data_stage` with your [download folder](data.md#download).

<a name="echo-inputs-and-room-splits"></a>

If you already set up the environment to [read a sample](data.md#read-a-sample), start at `export`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export ECHOPALETTE_DATA=../data_stage
mkdir -p out
```

Use a fresh output directory for each run. For CPU runs, replace `--device cuda` with `--device cpu`.

Our original experiments used cached inputs. The [runner](../scripts/run.py) now builds inputs on the fly. We have not tested a full training and evaluation cycle with this version.

</details>

<a name="training-and-evaluation"></a>

## Robustness to changes in wall material

We compare depth predictions at the same test poses, changing only the wall material.

<details>
<summary>Train on Gypsum Board and test on all ten materials</summary>

<a name="depth-accuracy-on-unfamiliar-wall-materials"></a>
<a name="train-on-gypsum-board"></a>
<a name="train-the-baseline-models"></a>

Use the [60 training](../splits/train.txt), [11 validation](../splits/val.txt) and [11 test](../splits/test.txt) rooms and all four waveforms. For a single run, keep only `echonet` and `lfm` in both loops.

**Train the 12 models**

```bash
for model in echonet batnet ahmf; do
  for signal in lfm ess mls_finite speech_fixed; do
    python scripts/run.py baseline "$ECHOPALETTE_DATA" "out/base/${signal}_${model}" \
      --model "$model" --signal "$signal" --device cuda
  done
done
```

<a name="test-across-wall-materials"></a>

**Evaluate each model with fixed weights**

```bash
for model in echonet batnet ahmf; do
  for signal in lfm ess mls_finite speech_fixed; do
    run="${signal}_${model}"
    python scripts/run.py evaluate "$ECHOPALETTE_DATA" "out/test/$run" \
      --model "$model" --signal "$signal" --device cuda \
      --checkpoint "out/base/$run/best_gypsum.safetensors"
  done
done
```

Each run saves `best_gypsum.safetensors` under `out/base`. Test results in `out/test` include one CSV per material and `metrics.json`.

[EchoNet](../configs/echonet.json) · [BatNet](../configs/batnet.json) · [AHMF-Net](../configs/ahmf.json) · [Networks](../src/networks.py) · [Training](../src/learning.py) · [Metrics](../src/metrics.py)

</details>

<details>
<summary>Compare fine-tuning on a new material with continued training on Gypsum Board</summary>

<a name="fine-tuning"></a>
<a name="dependence-on-the-training-material"></a>

Start with the three [baseline checkpoints](#depth-accuracy-on-unfamiliar-wall-materials) trained with the linear frequency sweep (`lfm.npy`).

**Fine-tune on Acoustic Tile or Concrete Block and run the Gypsum Board control**

```bash
for model in echonet batnet ahmf; do
  start="out/base/lfm_${model}/best_gypsum.safetensors"
  for target in acoustic_tile concrete_block; do
    python scripts/run.py adapt "$ECHOPALETTE_DATA" "out/adapt/${model}_${target}" \
      --model "$model" --signal lfm --target "$target" \
      --checkpoint "$start" --device cuda
  done
  python scripts/run.py continue "$ECHOPALETTE_DATA" "out/continued/$model" \
    --model "$model" --signal lfm --checkpoint "$start" --device cuda
done
```

**Test on the new material and Gypsum Board**

```bash
for model in echonet batnet ahmf; do
  for target in acoustic_tile concrete_block; do
    pair="${model}_${target}"
    python scripts/run.py evaluate "$ECHOPALETTE_DATA" "out/test-adapted/$pair" \
      --model "$model" --signal lfm --materials "$target" gypsum --device cuda \
      --checkpoint "out/adapt/$pair/best_${target}.safetensors"
    python scripts/run.py evaluate "$ECHOPALETTE_DATA" "out/test-control/$pair" \
      --model "$model" --signal lfm --materials "$target" gypsum --device cuda \
      --checkpoint "out/continued/$model/best_${target}.safetensors"
  done
done
```

Results go to `out/test-adapted` and `out/test-control`.

[EchoNet](../configs/echonet_adapt.json) · [BatNet](../configs/batnet_adapt.json) · [AHMF-Net](../configs/ahmf_adapt.json) · [Selected epochs](../results/selection.csv)

</details>

<a name="acoustic-analysis"></a>

## Acoustic changes associated with depth errors

We pair the depth errors with room impulse responses (RIRs) from the same test poses.

<details>
<summary>Analyse RIR energy, time–frequency coherence and wall scattering</summary>

Use the 11 test rooms, `poses.csv` and our [saved depth errors](../results/room_metrics.csv). These commands run on a CPU without model weights.

```bash
python scripts/acoustics.py "$ECHOPALETTE_DATA" out/acoustic.csv
python scripts/assemble.py "$ECHOPALETTE_DATA" out/rooms --acoustic out/acoustic.csv
python scripts/results.py out/analysis --source out/rooms
```

The correlations are in `out/analysis/values.csv` and `out/analysis/checks.json`.

[RIR measurements](../scripts/acoustics.py) · [Coherence](../src/coherence.py) · [Room averages](../scripts/assemble.py) · [Correlations](../scripts/results.py) · [Settings](../configs/analysis.json) · [Material coefficients](../results/materials.csv)

</details>
