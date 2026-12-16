<h1 align="center">EchoPalette</h1>

<h3 align="center">Same Layout, Different&nbsp;Predictions?<br>A Material Perspective on Echo&#8209;Based Depth Estimation</h3>

<p align="center">
  <a href="docs/data.md">Dataset</a> · <a href="https://zenodo.org/records/25196113">Zenodo</a> · <a href="docs/experiments.md">Experiments</a><br>
  <em>The paper will be shared upon acceptance.</em>
</p>

<table>
<tr>
<td width="32%" align="center" valign="middle"><img src="docs/figures/figure-1.png" width="235" alt="The reference wall material (Gypsum Board) and its replacement (Acoustic Tile) at the same pose. The two predicted depth maps flank the shared ground truth."></td>
<td valign="middle">
<h2>What happens to the predicted depth if we change only the wall material?</h2>
<p>When an echo-based depth estimator loses accuracy in an unfamiliar room, it can be difficult to separate the effects of room geometry from those of surface acoustics.</p>
<p>We built EchoPalette to isolate the effect of wall material. At the <strong>same pose in the same room</strong>, we varied only the wall material and obtained different echoes for a single ground-truth depth map.</p>
<p>We use the left and right echo spectrograms as the sole input to each depth estimation network.</p>
</td>
</tr>
</table>

**Figure 1.** We replaced our reference wall material (Gypsum Board) with Acoustic Tile at the same&nbsp;pose.

## How we built EchoPalette

We modelled **82 rooms** in [Blender](https://github.com/blender/blender) and sampled **13,120 observation poses** across 11 layout families.

At each pose, we used [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) to render a depth map and [SoundSpaces 2.0](https://github.com/facebookresearch/sound-spaces) to simulate a binaural room impulse response (RIR) for each of ten wall materials.

<p align="center"><img src="docs/figures/figure-2.png" width="624" alt="Eleven room layout families, pose sampling and echo synthesis. Ten wall materials and four excitation signals yield 40 inputs per pose, all with the same depth map."></p>

**Figure 2.** Ten wall materials and four excitation signals give us 40 different echo inputs for the same depth map.

## Training and testing

For our baseline, we used the same wall material for training and testing. We chose **Gypsum Board** and trained EchoNet, BatNet and AHMF-Net once for each of the four excitation signals. We tested all 12 models at 1,760 poses in 11 held-out rooms.

<details>
<summary>Baseline test results for all 12 models on Gypsum Board</summary>

<table>
<thead>
<tr><th scope="col" align="left">Network</th><th scope="col" align="left">Signal</th><th scope="col" align="right">RMSE (m) ↓</th><th scope="col" align="right">MAE (m) ↓</th><th scope="col" align="right">AbsRel ↓</th><th scope="col" align="right">δ₁ ↑</th><th scope="col" align="right">δ₂ ↑</th><th scope="col" align="right">δ₃ ↑</th></tr></thead>
<tbody>
<tr><th scope="rowgroup" align="left" rowspan="4"><a href="configs/echonet.json">EchoNet</a></th><th scope="row" align="left">LFM</th><td align="right">0.4106</td><td align="right">0.3121</td><td align="right">0.2364</td><td align="right">0.7349</td><td align="right">0.8668</td><td align="right">0.9236</td></tr>
<tr><th scope="row" align="left">ESS</th><td align="right">0.4035</td><td align="right">0.3049</td><td align="right">0.2347</td><td align="right">0.7443</td><td align="right">0.8678</td><td align="right">0.9258</td></tr>
<tr><th scope="row" align="left">MLS</th><td align="right">0.4253</td><td align="right">0.3237</td><td align="right">0.2497</td><td align="right">0.7177</td><td align="right">0.8502</td><td align="right">0.9198</td></tr>
<tr><th scope="row" align="left">Speech</th><td align="right">0.4543</td><td align="right">0.3497</td><td align="right">0.2672</td><td align="right">0.6933</td><td align="right">0.8402</td><td align="right">0.9075</td></tr>
<tr><th scope="rowgroup" align="left" rowspan="4"><a href="configs/batnet.json">BatNet</a></th><th scope="row" align="left">LFM</th><td align="right">0.3986</td><td align="right">0.3134</td><td align="right">0.2389</td><td align="right">0.7348</td><td align="right">0.8822</td><td align="right">0.9354</td></tr>
<tr><th scope="row" align="left">ESS</th><td align="right">0.3914</td><td align="right">0.3038</td><td align="right">0.2218</td><td align="right">0.7369</td><td align="right">0.8799</td><td align="right">0.9354</td></tr>
<tr><th scope="row" align="left">MLS</th><td align="right">0.4345</td><td align="right">0.3448</td><td align="right">0.2421</td><td align="right">0.7000</td><td align="right">0.8567</td><td align="right">0.9208</td></tr>
<tr><th scope="row" align="left">Speech</th><td align="right">0.4741</td><td align="right">0.3745</td><td align="right">0.2773</td><td align="right">0.6622</td><td align="right">0.8293</td><td align="right">0.9054</td></tr>
<tr><th scope="rowgroup" align="left" rowspan="4"><a href="configs/ahmf.json">AHMF-Net</a></th><th scope="row" align="left">LFM</th><td align="right">0.3635</td><td align="right">0.2643</td><td align="right">0.1904</td><td align="right">0.7847</td><td align="right">0.8987</td><td align="right">0.9451</td></tr>
<tr><th scope="row" align="left">ESS</th><td align="right">0.3648</td><td align="right">0.2733</td><td align="right">0.1960</td><td align="right">0.7794</td><td align="right">0.8986</td><td align="right">0.9456</td></tr>
<tr><th scope="row" align="left">MLS</th><td align="right">0.4275</td><td align="right">0.3221</td><td align="right">0.2388</td><td align="right">0.7302</td><td align="right">0.8635</td><td align="right">0.9226</td></tr>
<tr><th scope="row" align="left">Speech</th><td align="right">0.4590</td><td align="right">0.3566</td><td align="right">0.2746</td><td align="right">0.7044</td><td align="right">0.8461</td><td align="right">0.9077</td></tr>
</tbody>
</table>

</details>

## Depth predictions across wall materials

We then replaced Gypsum Board with each of the other nine materials and tested the models again at the same poses, keeping their weights fixed.

<p align="center"><img src="docs/figures/figure-3.png" width="848" alt="Three test poses, one per row. The room view and true depth are followed by EchoNet predictions for Gypsum Board, Acoustic Tile and Brick. In the last row, the far wall visible in the ground truth appears much closer in both replacement conditions. All depth maps share a 0 to 6 metre scale."></p>

**Figure 3.** Depth predictions from EchoNet at three test poses using a linear frequency sweep. RGB views are shown for reference only.

Across the full test set, **Acoustic Tile** produced the largest increase in root mean square error (RMSE) for every model. The increase averaged **0.335&nbsp;m** across the 12 models relative to Gypsum Board.

In all six runs, [fine-tuning on Acoustic Tile or Concrete Block](docs/experiments.md#dependence-on-the-training-material) made the networks more accurate on the new material than on Gypsum Board.

In our [acoustic analysis](docs/experiments.md#acoustic-changes-associated-with-depth-errors), larger changes in the local time–frequency structure of room responses tended to coincide with larger increases in depth error.

## Acknowledgments

We thank the developers of [Blender](https://github.com/blender/blender), [Habitat-Sim](https://aihabitat.org/docs/habitat-sim/), [SoundSpaces 2.0](https://soundspaces.org/) and [RLR Audio Propagation](https://github.com/facebookresearch/rlr-audio-propagation), and the authors of the three baseline methods for sharing their work.

- **EchoNet** uses the SimpleAudioDepthNet audio branch from [Beyond Image to Depth](https://github.com/krantiparida/beyond-image-to-depth) by Parida et al.
- **BatNet** follows the audio U-Net from [BatVision](https://github.com/amandinebtto/Batvision-Dataset) by Brunetto et al.
- **AHMF-Net** follows the architecture of Zhang et al. and draws on their [public test code](https://github.com/wjzhang-ai/AHMF-Net).

<details>
<summary>Room layout references and speech sample</summary>

We drew on [ZInD](https://github.com/zillow/zind), [LayoutNet](https://arxiv.org/abs/1803.08999) and [Structured3D](https://structured3d-dataset.org/) when designing the room layouts.

For the speech signal, we used a short [LibriSpeech](https://www.openslr.org/12/) excerpt narrated by Garth Comira and distributed through [librosa](https://github.com/librosa/librosa). The [processing notes](docs/provenance.md) describe how we prepared the waveform.

</details>

## License

We have not assigned a project-wide license. We are reviewing permissions for the code, data and model weights separately. See [sources and permissions](docs/provenance.md) for third-party notices.
