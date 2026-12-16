# Dataset

[← EchoPalette](../README.md) · [Experiments](experiments.md)

EchoPalette contains **131,200 binaural room impulse responses (RIRs)** for ten wall materials at 13,120 poses in 82 simulated rooms. At each pose, the ten material-specific RIRs share the same RGB image and ground-truth depth map.

<a name="download"></a>

**[Download EchoPalette on Zenodo (3.19&nbsp;GB)](https://zenodo.org/records/25196113)**

<details>
<summary>Try one room (38.4&nbsp;MB)</summary>

<a name="read-a-sample"></a>

Download these five files into the same folder.

| File | Contents |
|---|---|
| `test_ROOM_P2V1_03.h5` | One room with 160 poses and ten wall materials |
| `lfm.npy` | Linear frequency sweep (LFM) |
| `ess.npy` | Exponential sine sweep (ESS) |
| `mls_finite.npy` | Signal derived from a maximum-length sequence (MLS) |
| `speech_fixed.npy` | Fixed speech excerpt |

The [reader](../src/reader.py) reconstructs the echoes for Gypsum Board and Acoustic Tile at the first pose in our [depth comparison](../README.md#depth-predictions-across-wall-materials). It runs on a CPU without model weights.

Run these commands from the repository root. Replace `../data_stage` with your download folder. If your [environment](experiments.md#getting-started) is already active, start at `export`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export ECHOPALETTE_DATA=../data_stage
python src/reader.py "$ECHOPALETTE_DATA/test_ROOM_P2V1_03.h5" \
  ROOM_P2V1_03__Q1_03__YAW45
```

</details>

[![Four rooms with different layouts. Each row shows the listener’s position and heading, a view from that pose, the depth map, binaural RIRs and echo spectrograms.](figures/observations.png)](figures/observations.png)

All four examples use Gypsum Board walls and a linear frequency sweep. We rendered the views in Blender.

<a name="data-format"></a>

## Dataset overview

| Property | Specification |
|---|---|
| Simulated rooms | 82 across 11 geometry families |
| Observation poses | 13,120 (160 per room) |
| Wall materials | 10 |
| Binaural RIRs | 131,200 |
| RGB–depth pairs | 13,120 |
| RGB and depth resolution | 128 × 128 |
| Sampling rate | 44.1 kHz |
| RIR duration | 70 ms |
| Excitation signals | LFM, ESS, MLS, and speech |
| Room split (train / validation / test) | 60 / 11 / 11 |
| Storage format | HDF5 (lossless gzip compression) |

Each HDF5 file contains the original Habitat-Sim RGB images, depth maps and RIRs for one room. See `DATA.md` in the download for an overview of the main fields.

[Sources and permissions](provenance.md)
