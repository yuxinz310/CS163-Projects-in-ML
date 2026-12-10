# CS 163 — Exoplanet Imaging

A CS 163 group project focused on exoplanet imaging.

## Group Members

- Yuxin
- Zhengfei
- Fangyue
- Vivian

## Reproduce the MIRI experiments

The F1140C/F1550C implementation, setup instructions, and data are in
[`MIRI-local/`](MIRI-local/). Start with the [installation and run guide](MIRI-local/README.md).

The [training tutorial notebook](MIRI-local/tutorials/MIRI_injection_tutorial.ipynb)
launches a fresh experiment on an allocated GPU and displays its residual images,
real/injected SNR curves, loss, recovery, and video. It includes optional planet
injection and a matching no-injection command. See the notebook for dependencies
and runtime expectations. Generated calibration caches and training outputs are
kept outside version control.

Presentation materials are in [`slides/`](slides/).

### Exposure-Matched Background Preprocessing

Fangyue's optional background-selection workflow for MIRI F1140C and
F1550C is available in the
[background preprocessing guide](https://github.com/yuxinz310/CS163-Projects-in-ML/tree/Fangyue-background-preprocessing/MIRI-local/background_preprocessing),
including installation instructions, background selections, and usage notes.
