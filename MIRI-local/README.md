# MIRI pyflip demo

Adaptation of [pyflip](https://github.com/rferrerc/pyflip/tree/submission) for
HIP 65426 observations in **F1140C** and **F1550C**. The model fits the reference
star first, then the target star. Artificial-planet injection is optional and
disabled by default.

## Training tutorial notebook

Open [the training tutorial](tutorials/MIRI_injection_tutorial.ipynb) to run a
fresh F1140C experiment at learning rate `1e-9`, injection multiplier `20`, and
position offset `(17, 5)` pixels. **Run All launches training on an allocated
GPU**, then displays the new run's residual images, both SNR histories, loss,
fitted-peak recovery, and embedded video. It does not load an archived experiment.

Install the main requirements below, then install the notebook tools in the
same environment:

```bash
python -m pip install jupyterlab ipykernel
python -m jupyterlab tutorials/MIRI_injection_tutorial.ipynb
```

Select the fitting environment as the notebook kernel and click **Run All**.
The kernel must run on an allocated GPU. Each run uses a new output folder;
allow about 25–30 minutes on one H200 plus first-time input preparation.
The notebook includes a command for an optional no-injection control.
No separate execution helper or tutorial requirements file is needed.

The optional `MIRI_TUTORIAL_PROJECT` environment variable selects another local
source checkout; by default the notebook uses this `MIRI-local` directory.
Prepared calibration and optical inputs may be reused, but optimization starts
from a fresh model.

## Install

Requires Linux, Python 3.11, and an NVIDIA GPU compatible with the pinned CUDA
11.8 PyTorch build. Internet access is needed for installation and initial setup.

```bash
git clone --branch main https://github.com/yuxinz310/CS163-Projects-in-ML.git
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

## Sensitivity of the fitted OPD to initialization

To see how the initial post-mask OPD affects the final fitted map, we compare five F1140C runs using the same observation and Stage 1 calibration. One run uses the calibrated OPD without added noise. The other four add noise to the initial OPD at either 5 or 20 nm RMS, using seeds 11 and 22 at each level.

Follow the [F1140C OPD noise experiment guide](https://github.com/yuxinz310/CS163-Projects-in-ML/blob/zhengfei/f1140c_opd_noise/README.md) to run the comparison in Colab and plot the pixel-wise differences before and after fitting.

## Notes

- Each run uses the first target exposure and first reference exposure, averaged into one image each.
- All detector images, including injected-planet comparison panels and video frames, retain detector orientation and use `inferno`, fixed at **−1 to 2 MJy/sr**. Values outside this range saturate visually; saved data and SNR calculations are unchanged. Loss, RMS, SNR, and recovery history charts keep their own axis ranges.
- SNR is a fitted peak divided by annular pixel scatter, using the original pyflip estimator. It is not a calibrated detection significance; the final iteration may not give the best planet recovery.
- Keep the original `data/` folder. Downloads, generated inputs, environments, and outputs are ignored by Git.
