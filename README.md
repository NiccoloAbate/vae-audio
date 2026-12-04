# Latent Drum Machine

A drum instrument built on a RAVE-style waveform VAE-GAN trained on drum one-shots at 44.1 kHz.
Each pad of the plugin holds a hit encoded into the model's latent space, which can be
interpolated with another hit, moved along learned controls (Tone, Noise), stretched in time
(Decay), varied, and widened to stereo.

Niccolo Abate, CS230 (Deep Learning), Stanford University, 2026.
Report: *A Latent Drum Machine: Controllable One-Shot Drum Synthesis with a Waveform VAE-GAN*.

![The Latent Drum Machine plugin](docs/plugin.png)

## Demos

The videos, with sound, are on the [project page](https://ccrma.stanford.edu/~nlabate/neural-drums/).

| Velocity reshapes the hit | Morphing between kicks | Generative stereo width |
|---|---|---|
| [![Velocity demo](docs/velocity.jpg)](https://ccrma.stanford.edu/~nlabate/neural-drums/) | [![Kick morphing demo](docs/kick-morph.jpg)](https://ccrma.stanford.edu/~nlabate/neural-drums/) | [![Stereo width demo](docs/stereo-width.jpg)](https://ccrma.stanford.edu/~nlabate/neural-drums/) |
| Velocity moves a hit along a latent direction, not only its gain. | Latent interpolation between two kicks, against a crossfade. | Decoding with different sampling seeds gives a decorrelated stereo image. |

## Results

On 885 held-out test hits, the final model's reconstructions reach FAD 0.035 (0.072 for our
earlier 22 kHz prototype), and its generated hits 0.099 against 0.295 for Stable Audio 3. A
complex-STFT discriminator added to the waveform discriminator gives the largest gains, on
cymbals and hats. The decoder runs at 0.03x real time on a laptop CPU.

## What is here

| Path | |
|---|---|
| `model/` | `RawAudioVAE` (convolutional encoder and decoder with an amplitude-envelope output), discriminators (multi-scale waveform, complex STFT, hybrid), losses |
| `train.py`, `configs/` | Training. The final model is `configs/config_raw_drums_v3_stftd_B1.json`, fine-tuned from `configs/config_raw_drums_v3_B1.json` before its adversarial stage. |
| `eval_pipeline.py`, `generate_set.py` | Evaluation (FAD on CLAP embeddings, multi-resolution STFT, attack accuracy) and generated sets |
| `control_sweeps.py` | Fitting and testing latent control directions |
| `drum_engine.py`, `app_drums.py` | Latent operations (interpolation, controls, decay, variation) and a Gradio prototype |
| `build_latent_bank.py`, `export_kit.py` | Building a bank of encoded hits and exporting a kit for the plugin |
| `drum_plugin/` | The JUCE plugin (VST3 / AU / standalone); see [its README](drum_plugin/README.md) |

## Quick start

```bash
pip install -r requirements.txt
python train.py -c configs/config_raw_drums_v3_B1.json        # set data_loader.args.data_dir first
python build_latent_bank.py -h                          # then a bank and a kit for the plugin
python export_kit.py -r <checkpoint.pth> -b bank/<bank>.pt --directions sweeps/<run>/directions.pt -o kits/<name>
```

The plugin build is described in [drum_plugin/README.md](drum_plugin/README.md).

## Data and models

The models were trained on licensed commercial sample packs and libraries that cannot be
redistributed, so neither the data nor the trained models and kits are included. The
train / validation / test split is a hash of each file's path (`make_splits.py`), so it does
not change when packs are added.

## History

This repository started as a fork of [yjlolo/vae-audio](https://github.com/yjlolo/vae-audio)
(a spectrogram VAE) and was first used for an earlier audio-VAE project. Configs and scripts
for other datasets (Medley-Solos-DB, ESC-50, cello) remain from that work.
