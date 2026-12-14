# Reproduction map

Start with the [experiment index](experiments.md). You can [check the reported values](experiments.md#check-the-reported-results) using only this repository. To run the examples below, follow [setup](experiments.md#set-up-echopalette) and run commands from the repository root.

| Paper | Inputs and entry point | Verification |
|---|---|---|
| pp. 2, 4 · Figures 1–2 | [Study design](figures/figure-1.png) and [input generation](figures/figure-2.png). See the [reader example](experiments.md#echo-inputs-and-room-splits) | Cropped from the manuscript. Original design files unavailable here |
| pp. 5–7 · Tables 1–4, Eq. 1 | Room and pose lists, materials, surfaces, excitation configs, [scripts/signals.py](../scripts/signals.py) and [src/reader.py](../src/reader.py) | All room arrays checked against sources. Four processed waveforms verified |
| p. 6 · Figure 3 | [scripts/examples.py](../scripts/examples.py) 3, figure3_rgb.npy, LFM and the four rooms in [results/figure_samples.csv](../results/figure_samples.csv) | Matched the four display renders, depth arrays and RIR prefixes |
| p. 8 · Table 5 | [scripts/results.py](../scripts/results.py), [results/room_metrics.csv](../results/room_metrics.csv) | Six metrics for each selected Gypsum Board baseline. Round once to four decimals |
| p. 9 · Figures 4–5 | [scripts/results.py](../scripts/results.py) and [scripts/plots.py](../scripts/plots.py) | Subtract the Gypsum Board RMSE for the same network and signal, then rank the nine unrounded differences. Compare networks within a signal and signals within a network |
| p. 10 · Table 6 | [results/selection.csv](../results/selection.csv) and [results/room_metrics.csv](../results/room_metrics.csv) | Target before/after, Gypsum before/after, then target/Gypsum under continued reference training |
| p. 10 · Figure 6 | [scripts/examples.py](../scripts/examples.py) 6, LFM EchoNet weights and four test rooms | Pose keys inferred jointly from ground truth and three archived predictions. New CPU predictions may differ slightly |
| pp. 11–12 · Eqs. 2–9, Figure 7 and Table 7 | [scripts/acoustics.py](../scripts/acoustics.py), [scripts/examples.py](../scripts/examples.py) 7, [scripts/results.py](../scripts/results.py) | All nine replacement materials × 1,760 RIR pairs recomputed. Figure pose inferred from the coherence panels |
| p. 13 · Figure 8 | [results/materials.csv](../results/materials.csv), [results/acoustic_rooms.csv](../results/acoustic_rooms.csv), [scripts/results.py](../scripts/results.py) | Both numeric interpretations retained. See below |

The examples for [Figure 3](experiments.md#echo-inputs-and-room-splits), [Figure 6](experiments.md#cross-material-evaluation) and [Figure 7](experiments.md#rir-changes-and-depth-errors) export arrays for the [listed poses](../results/figure_samples.csv). The original figure layouts and authoring files are outside this distribution.

## Check a single pose

Use your [trained LFM EchoNet](experiments.md#baseline-training-and-evaluation), `lfm.npy` and `test_ROOM_P2V1_03.h5` to compare two materials on a CPU.

```bash
python scripts/run.py evaluate "$ECHOPALETTE_DATA" out/one \
  --model echonet --signal lfm --checkpoint out/base/lfm_echonet/best_gypsum.safetensors \
  --room ROOM_P2V1_03 --pose ROOM_P2V1_03__Q1_03__YAW45 \
  --materials gypsum acoustic_tile
```

Check that the two CSVs contain the same sample ID. Omit `--pose` for the full room, or both filters for all 11 test rooms. The runner writes each pose's scores to a CSV per material and the aggregate metrics to `metrics.json`.

## Optional archived checkpoints

The [training workflow](experiments.md#models) uses checkpoints you generate yourself. Only use the batch commands here if you already have the original `weights.csv` manifest and its 21 unique tensor files. This archive is separate from the repository. The [batch evaluator](../scripts/evaluate_set.py) checks filenames and SHA-256 hashes. The first command after setting the path lists jobs without running inference.

```bash
export WEIGHTS=../weights_stage
python scripts/evaluate_set.py "$ECHOPALETTE_DATA" "$WEIGHTS" out/evaluations --check-only
```

For a full run, supply all 11 test rooms, the four waveforms and `poses.csv`. The commands below use the saved RIR descriptors. To combine both kinds of new measurements, [compute the descriptors](experiments.md#rir-changes-and-depth-errors) first and add `--acoustic out/acoustic.csv` to the assembly command.

```bash
python scripts/evaluate_set.py "$ECHOPALETTE_DATA" "$WEIGHTS" out/evaluations --device cuda
python scripts/assemble.py "$ECHOPALETTE_DATA" out/rooms --evaluations out/evaluations
python scripts/results.py out/recalculated --source out/rooms
```

The [assembly script](../scripts/assemble.py) uses the original weight identifiers and selection records. It does not automatically import a new training run. For new runs, compare the [baseline and target evaluations](experiments.md#fine-tuning-and-continued-training) using their own `history.jsonl`, `run.json` and `metrics.json`. Preserve the model, signal, target and selected epoch for each comparison.

## Statistical details

Each image contributes one RMSE after the square root. Metrics use equal pose weights within rooms and equal room weights across rooms. Threshold accuracies use strict ratios below 1.25 raised to powers 1, 2 and 3. Clamp predictions only for ratios and log10 as in the historical implementation. The primary RMSE, MAE and AbsRel use unmodified predictions. Keep signed and absolute energy changes separate. Spearman correlations have nine observations each. They describe material-level association and do not isolate the causal contribution of scattering.

The original scattering values are binary32 numbers serialized as decimals. Direct subtraction and averaging of the stored values gives about 0.812 for the scattering–Γ correlation. To reconstruct the displayed 0.760, convert each coefficient to the shortest decimal that round-trips to its exact binary32 value and compute the six absolute differences with decimal arithmetic. Average the ranks of tied material deviations (m2/m6, m3/m4, m7/m10). Both results are in `checks.json`. The historical final plotting script was unavailable. This reconstruction is an explicit interpretation of the configured precision.

Only the 9,600 reference-material poses enter each baseline epoch. One Gypsum continuation trajectory per network supports two selectors. Each adaptation and continuation trajectory ran 30 epochs. The corresponding target-validation comparison includes epoch zero. The two BatNet continuation selectors both returned the initial network. EchoNet returned the same epoch for both targets. AHMF-Net returned distinct epochs. All weights are selected without using test performance. The two target materials were chosen after reviewing the baseline material effects. The common-target RIR mapping discussed in the conclusion is future work.
