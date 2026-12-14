# Experiments

[← EchoPalette](../README.md) · [Contents](../README.md#contents) · [Data format](data.md) · [Figure and table notes](reproduction.md)

| Experiment | Paper Reference | Source |
|---|---|---|
| [Echo inputs and room splits](#echo-inputs-and-room-splits) | Tables 1–4, Fig. 3 | [Code](../src/reader.py) |
| [Baseline training and evaluation](#baseline-training-and-evaluation) | Table 5 | [Code](../scripts/run.py) |
| [Cross-material evaluation](#cross-material-evaluation) | Figs. 4–6 | [Code](../scripts/run.py#L213-L220) |
| [Fine-tuning and continued training](#fine-tuning-and-continued-training) | Table 6 | [Code](../scripts/run.py#L122-L161) |
| [RIR changes and depth errors](#rir-changes-and-depth-errors) | Fig. 7, Table 7 | [Code](../scripts/acoustics.py) |
| [Scattering and RIR structure](#scattering-and-rir-structure) | Fig. 8 | [Code](../scripts/results.py#L45-L62) |

[Check the reported results](#check-the-reported-results) from saved room averages, or [set up EchoPalette](#set-up-echopalette) to work with room files and train your own models.

## Check the reported results

Start here to check the numbers in the manuscript using the [room-level depth metrics](../results/room_metrics.csv) and [acoustic descriptors](../results/acoustic_rooms.csv) included in this repository. A CPU is enough. You can run these commands without downloading room files or model weights. Run all examples in Bash from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 scipy==1.15.3 matplotlib==3.10.9
python scripts/results.py build
python scripts/plots.py build
```

Use a fresh output directory for each run. The [statistics script](../scripts/results.py) writes `build/values.csv`. Find each table or figure in the `group` column. Use `value` for calculations and `display` for comparison with the manuscript.

For a quick check, look up `T5` and `echonet/lfm/rmse` in `build/values.csv`. The displayed value should be **0.4106 m**, the first RMSE in [Table 5](../README.md#gypsum-board-baselines).

| Paper | Group | Expected entries |
|---|---|---:|
| Table 5 | T5 | 72 |
| Figure 4 | F4 | 108 |
| Figure 5 | F5a, F5b | 12 + 18 |
| Table 6 | T6 | 36 |
| Table 7 | T7 | 24 |
| Figure 8 | F8 | 1 |

The [plotting script](../scripts/plots.py) writes `F4.png`, `F5.png` and `F8.png` to `build/plots/`. These plots show the computed values and may differ in appearance from the manuscript. See the [Figure 8 precision note](#scattering-and-rir-structure) before interpreting the final correlation.

[↑ All experiments](#experiments)

## Set up EchoPalette

The following experiments require EchoPalette room files, which are pending release. See [which files each experiment needs](data.md#choosing-the-files-you-need). The reader starts from simulated room impulse responses (RIRs). This repository does not include the Blender projects or the RIR simulation pipeline.

In the Python 3.10 environment above, install the remaining dependencies. Set `ECHOPALETTE_DATA` to the folder containing the room files and waveforms. Replace the example path below with yours.

```bash
python -m pip install -r requirements.txt
export ECHOPALETTE_DATA=../data_stage
mkdir -p out
```

You can train from scratch and use your own checkpoints throughout. The examples use CUDA for training. To run on a CPU, set `--device cpu`. Choose a new output directory for each run. The runner computes inputs on demand and cannot resume optimizer state. The original experiments used cached inputs. Full retraining and full test-set inference with this runner remain unverified.

[↑ All experiments](#experiments)

<a name="dataset"></a>

## EchoPalette Dataset

[← Contents](../README.md#contents) · [All experiments](#experiments) · [Setup](#set-up-echopalette) · [Data format](data.md)

### Echo inputs and room splits

**Section 3 · Tables 1–4 and Figure 3.** Figures 1 and 2 illustrate the experimental design. The code below reconstructs inputs from existing room files. Use the [material identifiers](../results/materials.csv) and the recorded [training](../splits/train.txt), [validation](../splits/val.txt) and [test](../splits/test.txt) splits. The three splits contain 60, 11 and 11 rooms.

**Inputs.** Use `test_ROOM_P2V1_03.h5` and the four waveforms `lfm.npy`, `ess.npy`, `mls_finite.npy` and `speech_fixed.npy`. Complete the [setup](#set-up-echopalette) first.

```bash
python scripts/signals.py "$ECHOPALETTE_DATA"
python src/reader.py "$ECHOPALETTE_DATA/test_ROOM_P2V1_03.h5" \
  ROOM_P2V1_03__Q1_03__YAW45
python -m unittest discover -s tests -v
```

The [signal check](../scripts/signals.py) verifies all four files and regenerates the three synthetic signals. To regenerate the speech excerpt too, add `--speech PATH` with the path to the [original recording](https://librosa.org/data/audio/5703-47212-0000.ogg). See the [source and processing notes](provenance.md). All seven tests should pass. If `test_matched` is skipped, check that you exported `ECHOPALETTE_DATA` in the current shell.

**Check.** The [reader](../src/reader.py) compares Gypsum Board and Acoustic Tile. For each excitation the [input code](../src/frontend.py) produces 8,378 samples per ear, a 2 × 180 × 66 magnitude array and a 2 × 256 × 256 model input.

For Figure 3, use `lfm.npy`, `figure3_rgb.npy` and the four room files listed for Figure 3 in [figure_samples.csv](../results/figure_samples.csv).

```bash
python scripts/examples.py 3 "$ECHOPALETTE_DATA" out/fig3
```

The display RGB images are separate Blender renders. Each export also contains the original Habitat RGB, depth, RIR prefix, echo and spectrum.

[↑ All experiments](#experiments)

<a name="models"></a>

## Model Training & Evaluation

[← Contents](../README.md#contents) · [All experiments](#experiments) · [Setup](#set-up-echopalette)

### Baseline training and evaluation

**Sections 4.1–4.2 · Table 5.** After [setup](#set-up-echopalette), use the 60 training rooms, 11 validation rooms and the four waveforms. Each of the three [networks](../src/networks.py) trains separately for each signal using the same 9,600 Gypsum Board poses. See the [training loop](../src/learning.py) and [EchoNet audio branch](../src/simple_audio.py).

```bash
for model in echonet batnet ahmf; do
  for signal in lfm ess mls_finite speech_fixed; do
    python scripts/run.py baseline "$ECHOPALETTE_DATA" "out/base/${signal}_${model}" \
      --model "$model" --signal "$signal" --device cuda
  done
done
```

The [runner](../scripts/run.py) saves `history.jsonl` and `best_gypsum.safetensors` in each run folder. Selection uses the lowest validation RMSE averaged equally over rooms. See [EchoNet](../configs/echonet.json), [BatNet](../configs/batnet.json) and [AHMF-Net](../configs/ahmf.json) settings.

To evaluate your EchoNet LFM baseline, use the 11 test rooms and `lfm.npy`. The following example uses the checkpoint selected during the run above.

```bash
python scripts/run.py evaluate "$ECHOPALETTE_DATA" out/t5 \
  --model echonet --signal lfm \
  --checkpoint out/base/lfm_echonet/best_gypsum.safetensors --materials gypsum
```

**Check.** Compare `gypsum.room_macro` in `out/t5/metrics.json` with the EchoNet LFM row of Table 5. The archived RMSE is 0.4106 m. Use [per-image metrics](../src/metrics.py) averaged within rooms and then equally across rooms. Hardware and fresh training can affect the values. The [cross-material loop](#cross-material-evaluation) below includes all 12 Gypsum Board evaluations. For a shorter check, see the [single-pose example](reproduction.md#check-a-single-pose).

[↑ All experiments](#experiments)

### Cross-material evaluation

**Section 4.3 · Figures 4–6.** Use the 11 test rooms, the four waveforms and the [12 trained baselines](#baseline-training-and-evaluation). For each network and signal, keep its selected checkpoint fixed across all ten wall materials. Omitting `--materials` runs all ten.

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

**Check.** Each `out/test/RUN/metrics.json` contains one result per material. Subtract the Gypsum Board `room_macro.rmse` from each of the nine other values in the same run. Figure 4 has 108 differences. Figure 5 compares the rank order of the nine unrounded differences across networks and signals.

**Figure 6.** The [example exporter](../scripts/examples.py) expects a file named `lfm_echonet.safetensors`. Give a copy of your own LFM EchoNet checkpoint this name. Use `lfm.npy` and the four Figure 6 test rooms listed in [figure_samples.csv](../results/figure_samples.csv).

```bash
mkdir out/fig6-model && \
  cp out/base/lfm_echonet/best_gypsum.safetensors out/fig6-model/lfm_echonet.safetensors
python scripts/examples.py 6 "$ECHOPALETTE_DATA" out/fig6 --weights out/fig6-model
```

Compare ground truth and predictions for Gypsum Board, Acoustic Tile and Brick at each pose. The exporter writes arrays for inspection.

[↑ All experiments](#experiments)

### Fine-tuning and continued training

**Section 4.4 · Table 6.** Start both target experiments and the Gypsum Board control from the same [LFM baseline](#baseline-training-and-evaluation) for each network. Use the training and validation rooms and `lfm.npy`.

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

**Selection.** Each of the six fine-tuning runs and three continued-training runs lasts 30 epochs. See the settings for [EchoNet](../configs/echonet_adapt.json), [BatNet](../configs/batnet_adapt.json) and [AHMF-Net](../configs/ahmf_adapt.json). The [selector](../scripts/run.py#L122-L161) compares validation RMSE on each target starting at epoch zero. Each Gypsum Board continuation yields two selections, which can coincide. The [original selections](../results/selection.csv) include two BatNet controls that both selected epoch zero.

**Test both selections.** For each network and target, evaluate both checkpoints on the target and on Gypsum Board. Use the same 11 test rooms as in the [baseline evaluation](#cross-material-evaluation).

```bash
for model in echonet batnet ahmf; do
  for target in acoustic_tile concrete_block; do
    pair="${model}_${target}"
    python scripts/run.py evaluate "$ECHOPALETTE_DATA" "out/t6/adapt/$pair" \
      --model "$model" --signal lfm --materials "$target" gypsum --device cuda \
      --checkpoint "out/adapt/$pair/best_${target}.safetensors"
    python scripts/run.py evaluate "$ECHOPALETTE_DATA" "out/t6/continued/$pair" \
      --model "$model" --signal lfm --materials "$target" gypsum --device cuda \
      --checkpoint "out/continued/$model/best_${target}.safetensors"
  done
done
```

**Check.** Read `room_macro.rmse` for each material from the baseline, fine-tuned and continued runs in their respective `metrics.json` files. Each Table 6 row has three pairs of values. Compare the target before and after fine-tuning, then Gypsum Board before and after fine-tuning. The last pair gives the target and Gypsum Board scores for the selected control. Fresh runs can select different epochs. Keep their histories and metrics separate from the [archived selections](reproduction.md#optional-archived-checkpoints).

[↑ All experiments](#experiments)

<a name="acoustics"></a>

## Acoustic Analysis

[← Contents](../README.md#contents) · [All experiments](#experiments) · [Setup](#set-up-echopalette)

### RIR changes and depth errors

**Section 5.1 · Figure 7 and Table 7.** After [setup](#set-up-echopalette), use the 11 test HDF5 files and `poses.csv`. No trained model is needed to compute the RIR descriptors. See the [analysis settings](../configs/analysis.json), [coherence estimator](../src/coherence.py) and [descriptor calculation](../scripts/acoustics.py).

```bash
python scripts/acoustics.py "$ECHOPALETTE_DATA" out/acoustic.csv
python scripts/assemble.py "$ECHOPALETTE_DATA" out/acoustic-rooms --acoustic out/acoustic.csv
python scripts/results.py out/acoustic-results --source out/acoustic-rooms
python scripts/examples.py 7 "$ECHOPALETTE_DATA" out/fig7
```

**Check.** Expect 15,840 paired comparisons, one per test pose and replacement material. The analysis uses the first 70 ms of each RIR. Compute the absolute energy change in dB per pose before averaging. Figure 7 exports the ear-specific coherence arrays for the pose inferred from the manuscript. Table 7 reports 24 correlations across nine materials.

The `--acoustic` command above combines newly computed RIR descriptors with the saved depth errors. To compare them with new depth errors, use the nine differences per run from [testing across wall materials](#cross-material-evaluation) and the same material ordering as the [statistics script](../scripts/results.py).

[↑ All experiments](#experiments)

### Scattering and RIR structure

**Section 5.2 · Figure 8.** The [material coefficients](../results/materials.csv) and [room means](../results/acoustic_rooms.csv) are included. Use the [saved-results commands](#check-the-reported-results) to generate `build/scattering.csv`, `build/checks.json` and `build/plots/F8.png`. To use [new acoustic descriptors](#rir-changes-and-depth-errors), run the following after the acoustic calculation.

```bash
python scripts/plots.py out/acoustic-results
```

**Precision check.** Compare `raw_rho` and `decimal_rho` in `checks.json`. Direct arithmetic on the stored coefficients gives approximately 0.812. Reconstructing decimal ties and averaging tied ranks gives 0.760, the value in Figure 8. The original plotting script was unavailable, so the tie treatment is a reconstruction. Both calculations remain visible in the [analysis code](../scripts/results.py#L45-L62) and [precision notes](reproduction.md#statistical-details).

[↑ All experiments](#experiments) · [← EchoPalette](../README.md)
