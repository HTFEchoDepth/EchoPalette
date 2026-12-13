# Reproduction map

Run commands from the repository root. Use the environment variables in the README. Results from saved measurements and predictions from a new execution should be kept separate.

| Paper | Inputs and entry point | Verification |
|---|---|---|
| pp. 2, 4 · Figures 1–2 | Conceptual diagrams of matched poses, signal reuse and input generation. See the reader example | Final design files unavailable here |
| pp. 5–7 · Tables 1–4, Eq. 1 | Room and pose lists, materials, surfaces, excitation configs, scripts/signals.py and src/reader.py | All room arrays checked against sources. Four processed waveforms verified |
| p. 6 · Figure 3 | scripts/examples.py 3, figure3_rgb.npy, LFM and the four rooms in results/figure_samples.csv | Matched the four display renders, depth arrays and RIR prefixes |
| p. 8 · Table 5 | scripts/results.py, results/room_metrics.csv | Six metrics for each selected Gypsum baseline. Round once to four decimals |
| p. 9 · Figures 4–5 | scripts/results.py and scripts/plots.py | Subtract the same-run m1 room macro mean, then rank the nine unrounded differences. Compare networks within a signal and signals within a network |
| p. 10 · Table 6 | results/selection.csv and results/room_metrics.csv | Target before/after, Gypsum before/after, then target/Gypsum under continued reference training |
| p. 10 · Figure 6 | scripts/examples.py 6, LFM EchoNet weights and four test rooms | Pose keys inferred jointly from GT and three archived predictions. New CPU predictions may differ slightly |
| pp. 11–12 · Eqs. 2–9, Figure 7 and Table 7 | scripts/acoustics.py, scripts/examples.py 7, scripts/results.py | All nine replacement materials × 1,760 RIR pairs recomputed. Figure pose inferred from the coherence panels |
| p. 13 · Figure 8 | results/materials.csv, results/acoustic_rooms.csv, scripts/results.py | Both numeric interpretations retained. See below |

```bash
python scripts/examples.py 3 "$ECHOPALETTE_DATA" out/fig3
python scripts/examples.py 6 "$ECHOPALETTE_DATA" out/fig6 --weights "$WEIGHTS"
python scripts/examples.py 7 "$ECHOPALETTE_DATA" out/fig7
```

The examples export arrays for inspecting the figures. Original page layouts and final authoring files are outside this distribution.

## Statistical details

Each image contributes one RMSE after the square root. Metrics use equal pose weights within rooms and equal room weights across rooms. Threshold accuracies use strict ratios below 1.25 raised to powers 1, 2 and 3. Clamp predictions only for ratios and log10 as in the historical implementation. The primary RMSE, MAE and AbsRel use unmodified predictions. Keep signed and absolute energy changes separate. Spearman correlations have nine observations each. They describe material-level association and do not isolate the causal contribution of scattering.

The original scattering values are binary32 numbers serialized as decimals. Direct subtraction and averaging of the stored values gives about 0.812 for the scattering–Γ correlation. To reconstruct the displayed 0.760, convert each coefficient to the shortest decimal that round-trips to its exact binary32 value and compute the six absolute differences with decimal arithmetic. Average the ranks of tied material deviations (m2/m6, m3/m4, m7/m10). Both results are in checks.json. The historical final plotting script was unavailable. This reconstruction is an explicit interpretation of the configured precision.

Only the 9,600 reference-material poses enter each baseline epoch. One Gypsum continuation trajectory per network supports two selectors. Each adaptation and continuation trajectory ran 30 epochs. The corresponding target-validation comparison includes epoch zero. The two BatNet continuation selectors both returned the initial network. EchoNet returned the same epoch for both targets. AHMF-Net returned distinct epochs. All weights are selected without using test performance. The two target materials were chosen after reviewing the baseline material effects. The common-target RIR mapping discussed in the conclusion is future work.
