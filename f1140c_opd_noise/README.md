# F1140C post-mask OPD noise experiment

## Run the five fits in Colab

1. Copy this folder to `My Drive/CS163/f1140c_opd_noise`. Copy the [miri_inputs folder](https://drive.google.com/drive/folders/1hS8V1MzFAOk5265hFXVdYiECDMppTRrh) into it so that `miri_inputs/` and `train_flip_miri.py` are in the same directory.
2. Open [flip_miri_opd_noise_experiment.ipynb](./flip_miri_opd_noise_experiment.ipynb) in Colab and select a GPU runtime. If you used a different Drive folder, update `project_dir` in the first code cell.
3. Run the cells from top to bottom. The notebook mounts Drive, installs the dependencies, and fits the no-noise baseline. It then reuses the saved Stage 1 calibration for four Stage 2 fits, using seeds 11 and 22 at both 5 and 20 nm RMS. For each noisy fit, the code adds noise to the post-mask OPD after position and flux alignment, just before the first OPD update.
4. Find the five runs and their plots in `My Drive/FLIP_MIRI_F1140C_runs/opd_init_<timestamp>/`. Each new baseline run creates a new folder.

## Redraw figures from a saved run

1. In the first code cell, set `experiment_dir` to the saved experiment folder containing all five runs. Run that cell to mount Drive.
2. Skip the dependency setup and both training cells. Run the plotting cell under **Visualize the No-Noise Baseline**.
3. Run the five-run comparison cell immediately below the noise-training loop. Then run the cell that defines `plot_opd_pair` and the comparison cells that follow it. These cells read the saved `science_fit.npz` files and draw the before-and-after maps and pixel-wise differences.
