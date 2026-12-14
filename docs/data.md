# Data and protocol

[← EchoPalette](../README.md) · [Experiments](experiments.md) · [Sources and permissions](provenance.md)

The EchoPalette room files and excitation waveforms are pending release. You can already [check Tables 5–7 and the values behind Figures 4, 5 and 8](experiments.md#check-the-reported-results) using the room-level measurements in this repository.

## Choosing the files you need

- **[Inspect one test pose](experiments.md#echo-inputs-and-room-splits)** with `test_ROOM_P2V1_03.h5` and the four waveforms `lfm.npy`, `ess.npy`, `mls_finite.npy` and `speech_fixed.npy` (97.6 MB in total). This example requires no model weights.
- **[Train the baselines](experiments.md#baseline-training-and-evaluation)** with 60 training rooms, 11 validation rooms and the waveform for each training run. For [fine-tuning and continued training](experiments.md#fine-tuning-and-continued-training), use the same rooms and the selected LFM baseline for each network.
- **[Evaluate across materials](experiments.md#cross-material-evaluation)** with the 11 test rooms, the matching waveforms and your own selected checkpoints.
- **[Compute acoustic descriptors](experiments.md#rir-changes-and-depth-errors)** with the 11 test rooms and `poses.csv`.

## Room file format

The flat data folder contains one uncompressed HDF5 file per room. A file is named `SPLIT_ROOM_ID.h5`. The experiment uses 60 train, 11 validation and 11 test rooms, with 20 positions and eight headings per room. A test condition has 1,760 images. The split files define room membership. The two pose lists retain the pre-shuffle order used in training and validation.

| Field | Shape and meaning |
|---|---|
| pose_id, position_id | 160 ASCII identifiers. Read with h5py's asstr() |
| xyz_m, yaw_deg, quaternion_wxyz | [160,3], [160], [160,4]. Executed Habitat world coordinates in metres, Y up, horizontal yaw in degrees, scalar-first rotation |
| material_id, material_slug | Ten labels in Table 1 order. m1 is Gypsum Board. Thin Wood is wood_thin. Wood Floor is excluded |
| rgb | [160,128,128,3] uint8 Habitat RGB, one image shared across materials |
| depth_m | [160,128,128] float32 axial pinhole depth in metres, 90° horizontal FOV |
| rir70 | [160,10,2,3087] float64, pose × material × ear × sample, left then right, 44,100 Hz, native time zero |

`poses.csv` and `rir_index.csv` use zero-based HDF5 indices. Source hashes identify original NPY files including their headers. Verify distributed files with `SHA256SUMS.txt`. The source fields distinguish nominal Gypsum in train and validation, explicit paired wall recordings for all test materials, and re-rendered replacement RIR prefixes for training and validation. Some stored source files end at sample 3,087. Long responses exist for the reference train and validation poses and all paired test poses. The distributed data consistently contain samples [0,3087). There is no peak alignment, padding or renormalization. Historical test captures from an earlier nominal Gypsum run differ within this prefix at 318 poses. Use the explicit paired test reference throughout.

`surfaces.csv` records each object's actual target flag. Wall replacement acts on 706 objects with names beginning `Wall_`. The 26 partition or lintel objects and 9 obstacles retain their original assignment, even when their base class is WALL_LIKE. Floors and ceilings remain fixed. P9 uses floor-relative heights. The executed positions Q4_02 and Q4_03 in ROOM_P11V1_07 include a clearance adjustment. Use the recorded poses without resampling. Preserve the 21 partially valid depth images. The mask accepts finite values from 0.05 through 30 m inclusive.

`materials.csv` records absorption, scattering and transmission at six configured frequencies. Rows record the simulator coefficients at stored precision. The values describe presets. No measured specimen, installation or uncertainty is inferred. The four transmitted signals are float64 [5292]. Convolve each ear's prefix with a signal using one receive gain of 0.1. The 2,048-sample periodic Hann STFT uses hop 128, centered zero padding and the 125–4,000 Hz bins. Resize float32 linear magnitudes by CPU bilinear interpolation with antialiasing and align_corners disabled. Display decibels have no role in model input.

The Section 5 estimator operates directly on RIRs. It uses a periodic 1,024-point Hann window, hop 128, full frames without padding, a five-frame average of complex products and powers, and the half-open [125,4000) Hz band. Each local power must exceed 1e−8 times its own maximum within the retained grid. Geometric-mean power weights combine the coherence losses within an ear. Average the ear results, then the poses in each room, then the 11 rooms. Compute energy deviation from the ratio of binaural energy sums, taking the absolute dB change at each pose before aggregation.

`figure3_rgb.npy` contains the four separate illustrative Blender renders in figure order. Their visual colors encode the material and are unsuitable as a material-blind predictor. The paired scientific RGB arrays retain their original Habitat observations.
