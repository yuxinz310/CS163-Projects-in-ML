# Exposure-Matched Background Preprocessing

This branch contains Fangyue's background-selection experiments for the
HIP 65426 MIRI observations.

## Motivation

The original science associations included background exposures with
different exposure settings. We investigated whether selecting backgrounds
with matching exposure settings could reduce structured residuals.

The original pipeline combines the listed backgrounds and subtracts the
combined estimate once. This is not two sequential background subtractions.

## Selected backgrounds

| Filter | Target exposure | Background observation | NGROUPS | EFFINTTM |
|---|---|---|---:|---:|
| F1140C | Science: Obs. 004 | Obs. 028 | 101 | 24.442 s |
| F1140C | Reference: Obs. 006 | Obs. 029 | 52 | 12.679 s |
| F1550C | Science: Obs. 009 | Obs. 030 | 250 | 60.156 s |
| F1550C | Reference: Obs. 007 | Obs. 031 | 100 | 24.195 s |

These selections were based on the official FITS exposure metadata.
They represent our experimental background selection, rather than a
requirement specified by the archive associations.

Each background observation contains two exposures, which are combined
before subtraction.

## Processing procedure

1. Start from rateints products that have not undergone background subtraction.
2. Check the filter, subarray, readout pattern, NGROUPS, and EFFINTTM.
3. Combine the selected background exposures and subtract the estimate once.
4. Complete Stage 2 calibration using JWST pipeline 3.0.0 and CRDS context
   jwst_1584.pmap.
5. Save the calibrated products and processing records in separate directories.
6. Explicitly select the new products when preparing optimization inputs.

Do not subtract an additional background from an already
background-subtracted calints product or from the supplied COADDALL images.

For the F1140C experiment, both the selected science and reference exposures
were reprocessed. For the F1550C experiment, science observation 009 was
reprocessed using observation 030, while the existing processed reference
observation 007 was retained.

## Evaluation

We evaluated residual structure and planet-signal diagnostics after
optimization. Cleaner residuals alone do not establish improved planet-flux
recovery. Comparisons must also account for the SNR estimator, optimization
settings, masks, and image-combination procedure.
