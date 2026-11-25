# MIRI pyflip demo

Adaptation of [pyflip](https://github.com/rferrerc/pyflip/tree/submission) for
HIP 65426 observations in **F1140C** and **F1550C**. The model fits the reference
star first, then the target star. Artificial-planet injection is optional and
disabled by default.

## Install

Requires Linux, Python 3.11, and an NVIDIA GPU compatible with the pinned CUDA
11.8 PyTorch build. Internet access is needed for installation and initial setup.

```bash
git clone --branch yuxin https://github.com/yuxinz310/CS163-Projects-in-ML.git
cd CS163-Projects-in-ML/MIRI-local
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Original observations are included. Calibration downloads and optical-input
preparation run automatically on first use; matching inputs are reused later.

## Run

Example—change the filter, wavelength count, sampling, iterations, and learning
rate as needed:

```bash
python run_miri.py --filter F1140C --wavelengths 5 --oversample 2 --iterations 15000 --lr 4e-9
```

| Option | Purpose |
| --- | --- |
| `--filter F1140C` or `F1550C` | Select the observation filter. |
| `--wavelengths N` | Number of wavelength samples; required. |
| `--oversample N` | Set both FFT and detector sampling; default 4. |
| `--iterations N` | Final iteration label; default 15000. |
| `--lr VALUE` | Base learning rate; default `4e-9`. |
| `--save-every N`, `--snr-every N` | Snapshot and SNR intervals; default 100. |
| `--output-dir PATH` | Use a new results folder; otherwise one is timestamped automatically. |
| `--print-config` | Preview settings without downloading or running. |
| `--prepare-only` | Prepare inputs without fitting. |

For shorter runs, add `--schedule proportional` to scale the fitting stages.
Separate sampling controls are `--fft-oversample` and `--detector-oversample`.
Use `python run_miri.py --help` for all options, including `--resume CHECKPOINT`.
Resuming requires the same inputs, code, and fitting settings.

## Optional injected planet

To add one artificial planet and track its recovery, enable tracking and choose
a positive brightness multiplier. For example:

```bash
python run_miri.py --filter F1140C --wavelengths 5 --oversample 2 \
    --iterations 15000 --lr 4e-11 \
    --track_injected_planet --inject_how_many_sigma_flux 30 \
    --inj_xpos 17 --inj_ypos 5
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--track_injected_planet` | Enable injection when the brightness multiplier is positive. | Off |
| `--inject_how_many_sigma_flux N` | Multiply the noise-derived base amplitude by `N`. | `0` |
| `--inj_xpos X`, `--inj_ypos Y` | Detector-pixel offsets from the registered coronagraph center. | `(17, 5)` |
| `--injection-seed N` | Seed for reproducible noise-based amplitude estimation. | `0` |

**Omitting the tracking flag or setting the multiplier to zero preserves the
existing no-injection behavior.** A positive multiplier alone does not enable
injection. The hyphenated aliases `--track-injected-planet`,
`--inject-how-many-sigma-flux`, `--inj-xpos`, and `--inj-ypos` also work.
Both `run_miri.py` and `run_miri_demo.py` accept these options; equivalent
underscore keys can be set in the fit JSON.

The MIRI optical and detector model renders the artificial planet once before
fitting and adds it only to the target observation. Its amplitude is defined by
the peak after Gaussian smoothing with sigma 1 pixel, scaled relative to a
noise-map-derived detection limit divided by five. This is an **observed peak
brightness**, not intrinsic planet/star contrast or a guaranteed recovered SNR
of `N`. The NIRCam coronagraph transmission correction is not used for MIRI.
The input noise map and fitting mask are retained.

The default position `(17, 5)` is about 1.95 arcseconds from the coronagraph
center at the configured 0.1102 arcsec/pixel scale. It is an offset, not an
absolute image coordinate. Injection centers on masked pixels and positions
whose SNR fitting boxes extend outside the crop are rejected. Select positions
with the MIRI quadrant boundaries and other sources in mind.

Injected SNR is recorded before target fitting, at `--snr-every` intervals,
and at the final target snapshot. Recovery compares the residual's Gaussian
fitted peak with the injected template's fitted peak. It is not integrated-flux
throughput and can be affected by residual background or overlapping sources.
A centroid check requires the fitted peak to be within 1 detector pixel of the
expected position, with positive signal and fitted width. Reports retain raw
SNR, the check result, and a checked SNR (`null` when the check fails). The fit
coordinates are used internally but are not saved or marked with an orange
arrow. The green injection arrow remains at the known injected position.
This feature provides diagnostics; it does **not** stop optimization early.

Resuming an injected run requires the same injection settings, code, and inputs.
The fixed seed reconstructs the same injection, and the injected SNR history
continues from the checkpoint.

## Code flow

`run_miri.py` coordinates the full run; you do not need to run each preparation
script manually.

```text
Settings + original observations
    → download calibration and prepare optical inputs
    → load images, noise maps, masks, and optical inputs
    → build model → optionally inject a planet into the target observation
    → fit reference star → fit target star
    → save residuals, SNR, plots, and video
```

| Group | Files and responsibilities |
| --- | --- |
| Configuration | `miri_settings.json`: optics and spectrum; `miri_fit_settings.json`: fitting defaults; `miri_paths.py`: filter settings and input paths. |
| Input preparation: calibration and observations | `setup_miri_calibration.py` downloads files listed in `calibration_sources.json`; `prepare_observation_metadata.py` records the selected observations. |
| Input preparation: optical components | `miri_instrument.py` configures STPSF and exports telescope OPDs; `miri_spectrum.py` supplies the stellar spectrum; `prepare_miri_wavelengths.py`, `prepare_miri_instrument_opds.py`, `prepare_miri_pupils.py`, and `prepare_miri_focal_mask.py` generate wavelength weights and optical maps. |
| Input loading | `miri_model_inputs.py` loads prepared optical arrays; `miri_observations.py` loads and crops the observed images, noise maps, and pixel masks. |
| Model construction | `miri_wavefront.py` creates the complex light field; `miri_propagation.py` propagates it through the optics; `miri_detector.py` applies Gaussian blur and pixel binning; `miri_model.py` combines these with wavelength weights and fitted parameters. |
| Optional injection | `miri_injection.py` renders and scales the artificial planet and measures its recovery; `miri_model.py` exposes the instrument rotation for converting the requested detector position. |
| Optimization | `run_miri_demo.py` runs the reference/target fitting stages and saves checkpoints, snapshots, loss, and SNR history. |
| Analysis | `miri_results.py` measures SNR and creates plots; `miri_video.py` makes the residual video. SNR measurements are also called during fitting. |

## Results

Each run saves to `outputs/optimization/<run-directory>/`:

- `manifest.json`, `summary.json`: settings and completion status.
- `history.jsonl`, `snr_history.jsonl`: loss and SNR histories.
- `reference_*.npz`, `target_*.npz`: observed images, predictions, and residuals.
- `latest.pt`, `checkpoint_*.pt`: resumable checkpoints, including 11000 and 15000 with the defaults.
- `analysis/`: residual plots, loss/SNR plots, SNR report, and an MP4 video.

Enabled injection runs also save:

- `injection.json`, `injected_planet.npy`: injection settings and the exact added image.
- `injected_snr_history.jsonl`: injected SNR, centroid checks, and fitted-peak recovery.
- `target_*_injected_snr.json`: injected measurements for individual snapshots.
- `analysis/injected_snr_report.json`: measurements recomputed from saved snapshots.
- `analysis/injected_diagnostics.png`: injected SNR and recovery versus iteration.
- `analysis/injected_summary.png`: the added planet and residual images with and without its added light.

The manifest and summary also record injection information. Target snapshots
keep `observed` and `residual` for the actual fitting input, and add
`original_observed`, `original_residual`, and `injected_planet` when injection
is enabled. Real-target SNR uses `original_residual`: the original observation minus the
model fitted with injection. This is **not** a separate fit without injection.
For enabled runs, the main images and video display the residual **including
injection**, with a green arrow labeled "Injected planet" at its known position.
The expected real planet is marked in cyan. The video labels its real-target
SNR separately, since that statistic removes the added signal. The injection
comparison image also shows the original-observation residual; its green arrow
is labeled "Injection location" because the added light is absent there.
Runs without injection retain their existing display and arrow.

The normal analysis step produces these additional plots automatically.
`--skip-analysis` skips post-fit plots and video, but live SNR histories are
still saved. To regenerate reports from a saved run:

```bash
python miri_results.py outputs/optimization/YOUR_RUN --skip-video
```

The default schedule fits the reference at iterations 0–5499 and the target at
5500–15000; labels are inclusive (15001 total updates). Five-wavelength, 2× runs
took about **23 minutes per filter on an H200**, excluding preparation and plots.

## Notes

- Each run uses the first target exposure and first reference exposure, averaged into one image each.
- All detector images, including injected-planet comparison panels and video frames, retain detector orientation and use `inferno`, fixed at **−1 to 2 MJy/sr**. Values outside this range saturate visually; saved data and SNR calculations are unchanged. Loss, RMS, SNR, and recovery history charts keep their own axis ranges.
- SNR is a fitted peak divided by annular pixel scatter, using the original pyflip estimator. It is not a calibrated detection significance; the final iteration may not give the best planet recovery.
- Keep the original `data/` folder. Downloads, generated inputs, environments, and outputs are ignored by Git.
