# Reproduction notes

[← EchoPalette](../README.md) · [Dataset](data.md) · [Experiments](experiments.md)

Start with [one room](data.md#read-a-sample) to see how we build the echo inputs. For the full experiments, see [robustness to changes in wall material](experiments.md#robustness-to-changes-in-wall-material), [the effect of the training material](experiments.md#dependence-on-the-training-material) and [the acoustic analysis](experiments.md#acoustic-changes-associated-with-depth-errors).

## Check a single pose

After [setting up the environment](experiments.md#getting-started), use your [trained LFM EchoNet](experiments.md#depth-accuracy-on-unfamiliar-wall-materials), `lfm.npy` and `test_ROOM_P2V1_03.h5` to compare two materials on a CPU.

```bash
python scripts/run.py evaluate "$ECHOPALETTE_DATA" out/one \
  --model echonet --signal lfm --checkpoint out/base/lfm_echonet/best_gypsum.safetensors \
  --room ROOM_P2V1_03 --pose ROOM_P2V1_03__Q1_03__YAW45 \
  --materials gypsum acoustic_tile
```

The two CSVs use the same sample ID. Omit `--pose` for the full room, or both filters for all 11 test rooms. The runner writes each pose's scores to a CSV per material and the aggregate metrics to `metrics.json`.

## Optional archived checkpoints

The [training workflow](experiments.md#depth-accuracy-on-unfamiliar-wall-materials) uses checkpoints you generate yourself. Only use the batch commands here if you already have the original `weights.csv` manifest and its 21 unique tensor files. This archive is separate from the repository. The [batch evaluator](../scripts/evaluate_set.py) checks filenames and SHA-256 hashes. The first command after setting the path lists jobs without running inference.

```bash
export WEIGHTS=../weights_stage
python scripts/evaluate_set.py "$ECHOPALETTE_DATA" "$WEIGHTS" out/evaluations --check-only
```

For a full run, supply all 11 test rooms, the four waveforms and `poses.csv`. The commands below use the saved RIR descriptors. Use a fresh output folder for each step. To combine both kinds of new measurements, [compute the descriptors](experiments.md#acoustic-changes-associated-with-depth-errors) first and add `--acoustic out/acoustic.csv` to the assembly command.

```bash
python scripts/evaluate_set.py "$ECHOPALETTE_DATA" "$WEIGHTS" out/evaluations --device cuda
python scripts/assemble.py "$ECHOPALETTE_DATA" out/rooms --evaluations out/evaluations
python scripts/results.py out/recalculated --source out/rooms
```

The [assembly script](../scripts/assemble.py) uses the original weight identifiers and selection records. It does not automatically import a new training run. For new runs, compare the [baseline and target evaluations](experiments.md#dependence-on-the-training-material) using their own `history.jsonl`, `run.json` and `metrics.json`. Preserve the model, signal, target and selected epoch for each comparison.

## Statistical details

Each image contributes one RMSE after the square root. Metrics use equal pose weights within rooms and equal room weights across rooms. Threshold accuracies use strict ratios below 1.25 raised to powers 1, 2 and 3. Clamp predictions only for ratios and log10 as in the historical implementation. The primary RMSE, MAE and AbsRel use unmodified predictions. We take the absolute energy change at each pose before averaging it. Spearman correlations have nine observations each. They describe material-level association and do not isolate the causal contribution of scattering.

The original scattering values are binary32 numbers serialized as decimals. Direct subtraction and averaging of the stored values gives about 0.812 for the scattering–Γ correlation. To obtain 0.760, convert each coefficient to the shortest decimal that round-trips to its exact binary32 value and compute the six absolute differences with decimal arithmetic. Average the ranks of tied material deviations (m2/m6, m3/m4, m7/m10). Both results are in `checks.json`. We could not recover the original plotting script, so the decimal treatment of ties remains a reconstruction.

Only the 9,600 reference-material poses enter each baseline epoch. One Gypsum continuation trajectory per network supports two selectors. Each adaptation and continuation trajectory ran 30 epochs. The corresponding target-validation comparison includes epoch zero. The two BatNet continuation selectors both returned the initial network. EchoNet returned the same epoch for both targets. AHMF-Net returned distinct epochs. All weights are selected without using test performance. The two target materials were chosen after reviewing the baseline material effects.
