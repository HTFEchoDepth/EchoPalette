# EchoPalette

EchoPalette tests how changing wall material affects echo-based depth estimates at fixed geometry and pose. Each of 13,120 poses has a shared RGB image and depth map, plus ten binaural RIR prefixes. The models use sound alone. The material comparison has 12 trained baselines and 120 test conditions.

**Local release candidate, 2026-12-13.** Code, data and weights have separate manifests. Public download links, license decisions and a DOI are pending. Commands below assume access to the staged files. Use a fresh output directory for each run.

## Start with the small result tables

Use Python 3.10. The examples assume the current directory is the repository root. The numerical route requires NumPy and SciPy. Plots also use Matplotlib. For waveform and model checks, install the remaining packages in a dedicated environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/results.py build
python scripts/plots.py build
```

`build/values.csv` gives keyed, full-precision and display values for Tables 5–7 and Figures 4, 5 and 8. `build/checks.json` reports the direction of each metric change and both ways of ranking scattering deviations. The plots visualize the computed coordinates. The manuscript artwork is separate. This route starts from saved room means. It requires no model or audio files.

## Load one test room

For the minimal example, place `test_ROOM_P2V1_03.h5` and the four excitation files `lfm.npy`, `ess.npy`, `mls_finite.npy` and `speech_fixed.npy` in a single folder. Define the data and model paths as appropriate. The default example matches the sibling staging directories.

```bash
export ECHOPALETTE_DATA=../data_stage
export WEIGHTS=../weights_stage
python src/reader.py "$ECHOPALETTE_DATA/test_ROOM_P2V1_03.h5" ROOM_P2V1_03__Q1_03__YAW45
python -m unittest discover -s tests -v
python scripts/signals.py "$ECHOPALETTE_DATA"
```

The reader reconstructs both ears for Gypsum Board and Acoustic Tile under all four excitations. It returns an echo with 8,378 samples per ear, magnitude spectra with 180 bins and 66 frames, and a float32 network input with shape [2,256,256]. To regenerate speech as well, pass `--speech PATH_TO_5703-47212-0000.ogg` to the signals script. The original recording is available through [librosa](https://librosa.org/data/audio/5703-47212-0000.ogg).

## Evaluate selected weights

Obtain `lfm_echonet.safetensors` for this example. Verify the file against the supplied checksum list. Only model tensors and buffers are loaded.

```bash
python scripts/run.py evaluate "$ECHOPALETTE_DATA" out/one --model echonet --checkpoint "$WEIGHTS/lfm_echonet.safetensors" --room ROOM_P2V1_03 --pose ROOM_P2V1_03__Q1_03__YAW45 --materials gypsum acoustic_tile
```

Omit `--pose` for a full room. Omit both filters and provide the 11 test files to evaluate the full test set. The default is CPU. A CUDA-enabled environment can use `--device cuda`. The full evaluation below runs one image at a time for the 21 unique selected weight files. Set `--signal` to match the baseline. All adapted and continued models use LFM.

```bash
python scripts/evaluate_set.py "$ECHOPALETTE_DATA" "$WEIGHTS" out/evaluations --device cuda
python scripts/acoustics.py "$ECHOPALETTE_DATA" out/acoustic.csv
python scripts/assemble.py "$ECHOPALETTE_DATA" out/rooms --evaluations out/evaluations --acoustic out/acoustic.csv
python scripts/results.py out/recalculated --source out/rooms
```

The assembly step needs `poses.csv`. To recompute only the acoustic descriptors, run the second command and omit `--evaluations out/evaluations` in the third. The complementary input then comes from the supplied room tables. Keep each run's provenance. See [the reproduction map](docs/reproduction.md) for the exact inputs, coverage and limits.

## Train and adapt

These commands are for full training runs. They require the train and validation rooms. Each signal uses only 9,600 Gypsum Board training observations per epoch. The default material for continued training is also Gypsum Board. Always initialize adaptation from the selected LFM baseline for the same network.

```bash
for model in echonet batnet ahmf
do
  for signal in lfm ess mls_finite speech_fixed
  do
    python scripts/run.py baseline "$ECHOPALETTE_DATA" "out/base/${signal}_${model}" --model "$model" --signal "$signal" --device cuda
  done
  for target in acoustic_tile concrete_block
  do
    python scripts/run.py adapt "$ECHOPALETTE_DATA" "out/adapt/${model}_${target}" --model "$model" --target "$target" --checkpoint "$WEIGHTS/lfm_${model}.safetensors" --device cuda
  done
  python scripts/run.py continue "$ECHOPALETTE_DATA" "out/continued/$model" --model "$model" --checkpoint "$WEIGHTS/lfm_${model}.safetensors" --device cuda
done
```

For a fully retrained comparison, replace the LFM start path with the corresponding `out/base/lfm_MODEL/best_gypsum.safetensors`. Training writes validation history and the best model for each selector. The portable loader computes inputs on demand. The archived runs used cached inputs. This can make fresh runs slower. The portable runner does not implement optimizer-state resume.

## Verification and provenance

The local checks covered all room files, all selected tensor sets, one matched pose under two materials for each selected model, all test RIR pairs used in Section 5, and an independent reconstruction from archived per-image metrics. The full evaluation loop and fresh training have not been rerun. CUDA and CPU predictions can differ. See [data and protocol](docs/data.md), [provenance](docs/provenance.md) and [paper mapping](docs/reproduction.md).
