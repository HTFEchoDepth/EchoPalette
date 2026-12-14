# EchoPalette

**Same Layout, Different Predictions? A Material Perspective on Echo-Based Depth Estimation**

Paper link pending · [Data&nbsp;format](docs/data.md) · **[Experiments&nbsp;→](docs/experiments.md)**

You can [check the reported results](docs/experiments.md#check-the-reported-results) on a CPU using the included room-level measurements. The room files and waveforms needed for training and evaluation are pending release.

<table>
<tr>
<td width="32%" align="center" valign="middle"><img src="docs/figures/figure-1.png" width="235" alt="Gypsum Board and Acoustic Tile at the same pose. The two predicted depth maps flank the shared ground truth."></td>
<td valign="middle">
<h2>What happens to the predicted depth if we change only the wall material?</h2>
<p>Both the distance to a wall and the way its surface reflects sound affect an echo. How can we separate these effects?</p>
<p>EchoPalette lets us compare wall materials at the <strong>same pose in the same room</strong>. The depth map stays the same, so we can measure how the prediction changes when we change the wall material.</p>
<p>Each network estimates depth from the left and right echo spectrograms alone. We compare its prediction with the ground-truth depth map for that pose.</p>
</td>
</tr>
</table>

**Figure 1. Depth predictions for two wall materials.** The room geometry, listener pose, excitation signal and network weights are identical in both tests. The bottom row shows the Gypsum Board prediction on the left, the shared ground truth in the centre and the Acoustic Tile prediction on the right. [View Figure 1 at full size](docs/figures/figure-1.png)

> For all three networks, depth RMSE rose when we replaced the Gypsum Board used in training.

## How we built EchoPalette

We built **82 rooms** in Blender. In each room we sampled 20 locations and used eight headings at each location, giving **13,120 observation poses**.

At each pose, we rendered one depth map with Habitat-Sim and simulated a binaural room impulse response (RIR) for each of ten wall materials with SoundSpaces 2.0. This gave us 131,200 binaural RIRs.

<p align="center"><img src="docs/figures/figure-2.png" width="624" alt="Eleven room layout families, pose sampling and echo synthesis. Ten wall materials and four excitation signals yield 40 inputs per pose, all with the same depth map."></p>

**Figure 2. From one pose to 40 echo inputs.** P1–P11 denote the room layout families. The grid shows ten wall materials in rows and four excitation signals in columns. The highlighted cell pairs Acoustic Tile (m<sub>4</sub>) with a linearly frequency-modulated (LFM) sweep. All 40 inputs at pose <em>q</em> share the same depth map <em>D</em><sub>q</sub>. [View Figure 2 at full size](docs/figures/figure-2.png)

We convolve the sweep with the first 70 ms of each ear’s RIR. We then convert both echoes to magnitude spectrograms and resize them to form a 2 × 256 × 256 input.

## How we trained and tested the models

We used 60 rooms for training, 11 for validation and 11 for testing. For each of the four signals, we trained three networks on the same 9,600 poses with Gypsum Board walls.

For each of the 12 models, we selected the checkpoint with the lowest room-averaged validation RMSE on Gypsum Board. We then froze the weights and evaluated all ten wall materials at the same 1,760 test poses.

## Gypsum Board baselines

**Table 5. Test results for all 12 baselines.** Model names link to training settings.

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

We compute each metric per depth map, average over the 160 poses in each room and then give all 11 test rooms equal weight. RMSE and MAE are in metres. AbsRel and δ₁–δ₃ are unitless. Arrows indicate whether lower (↓) or higher (↑) values are better.

## Contents

- **[EchoPalette Dataset](docs/experiments.md#dataset)** · Data format, room splits and echo inputs
- **[Model Training & Evaluation](docs/experiments.md#models)** · Baselines, cross-material tests and fine-tuning
- **[Acoustic Analysis](docs/experiments.md#acoustics)** · RIR changes, depth errors and scattering

## Acknowledgments

We thank the developers of [Blender](https://github.com/blender/blender) and [Habitat-Sim](https://aihabitat.org/docs/habitat-sim/) for the tools we used to build rooms and render RGB-D views. The [SoundSpaces 2.0](https://soundspaces.org/) and [RLR Audio Propagation](https://github.com/facebookresearch/rlr-audio-propagation) teams made our binaural acoustic simulations possible.

We also thank the researchers who shared the methods and code behind our three baselines.

- **EchoNet** uses the SimpleAudioDepthNet audio branch from [Beyond Image to Depth](https://github.com/krantiparida/beyond-image-to-depth) by Parida et al.
- **BatNet** follows the audio U-Net from the [BatVision](https://github.com/amandinebtto/Batvision-Dataset) project by Brunetto et al.
- **AHMF-Net** follows the architecture of Zhang et al. and draws on their [public test code](https://github.com/wjzhang-ai/AHMF-Net).

<details>
<summary>Room layout references and speech sample</summary>

The layouts and methods described in [ZInD](https://github.com/zillow/zind), [LayoutNet](https://arxiv.org/abs/1803.08999) and [Structured3D](https://structured3d-dataset.org/) informed our room designs.

For the speech signal, we used a short [LibriSpeech](https://www.openslr.org/12/) excerpt available through [librosa](https://github.com/librosa/librosa). See the [source and processing notes](docs/provenance.md) for the recording credit and processing steps.

</details>
