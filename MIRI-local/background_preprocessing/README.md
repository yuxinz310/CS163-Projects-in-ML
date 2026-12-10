# Exposure-Matched Background Preprocessing

Fangyue's optional preprocessing experiments for HIP65426 MIRI. This tool
selects blank-sky backgrounds with exposure settings matching each source.
It does not change the default training loader or overwrite supplied data.

## Background selection

|Filter|Source (first exposure)|Selected background|NGROUPS|EFFINTTM|
|---|---|---|---:|---:|
|F1140C|Science004|028 (two exposures)|101|24.442s|
|F1140C|Reference006|029 (two exposures)|52|12.679s|
|F1550C|Science009|030 (two exposures)|250|60.156s|
|F1550C|Reference007|031 (two exposures)|100|24.195s|

These are experimental selections based on official FITS metadata, not an
official requirement. The original science associations included both background
groups. Combining several backgrounds and subtracting their average once is not
repeated subtraction. Our original F1550C comparison retained the existing
processed reference007; this tool also offers fresh reprocessing of reference007.

## Installation

From MIRI-local/background_preprocessing, use Python3.11 or3.12 and a separate
CPU environment to avoid changing your training dependencies:

```bash
python -m venv .venv-background
source .venv-background/bin/activate
python -m pip install -r requirements.txt
```

No GPU is required. Network access to MAST and CRDS is required for initial
retrieval. Calibration downloads can take time and need disk space.

## Check and prepare

```bash
python prepare_matched_background.py --filter F1140C --audit-only
python prepare_matched_background.py --filter F1140C --prepare
python prepare_matched_background.py --filter F1550C --audit-only
python prepare_matched_background.py --filter F1550C --prepare
```

Use `--output-root /path/to/new/output` to choose another destination. The default
is `processed_outputs/FILTER/`. The script fetches official rateints, checks
filter, readout, subarray, NGROUPS, effective integration time, and calibration
version. Already background-subtracted, flat-fielded, or photometrically calibrated
inputs are rejected. Selected backgrounds are combined and subtracted ONCE by
Image2Pipeline, followed by calibration with JWST3.0.0 and jwst_1584.pmap.
If the archive versions differ, processing stops for review rather than silently
mixing versions. This is Stage2 reprocessing, not a new Stage1 ramp fit.

## Outputs and training integration

Each filter directory contains:

- `audit/matching_audit.json`: checked exposure headers and selected members.
- `stage2_matched/ROLE/association.json`: exact processing association.
- `matched_calints/`: calibrated, background-subtracted source cubes in MJy/sr.
- `matched_inputs/target.npz` and `reference.npz`: full-subarray coadds.
- `matched_inputs/preparation_manifest.json`: versions, source hashes, selection
  records, and artifact hashes.

Re-running prepare with an intact manifest verifies outputs without another
subtraction. Source integration1 is excluded after calibration. Coadds use the
arithmetic mean of finite pixels with positive ERR, excluding DO_NOT_USE and
SATURATED DQ flags. No interpolation, stripe subtraction, or lowpass is applied.
ERR is propagated assuming independent integrations; it does not include all
correlated background uncertainty.

Read a coadd in Python:

```python
from pathlib import Path
import numpy as np
path = Path('processed_outputs/F1550C/matched_inputs/target.npz')
with np.load(path, allow_pickle=False) as z:
    image = z['image'].copy()
    noise = z['noise'].copy()
    valid = z['valid_mask'].copy()
# Both supplied HIP65426 configs use this80x80 crop:
image, noise, valid = [a[72:152,80:160] for a in (image,noise,valid)]
```

The repository's default training loader reads supplied COADDALL arrays. Running
this script does NOT automatically replace those inputs. To train on these
outputs, adapt the loader explicitly to read the NPZ image/noise/valid_mask,
intersect valid_mask with the existing crop mask, and use the matching calints
SCI header for geometry. Keep original inputs and results separate. Never subtract
these backgrounds again from the NPZ or matched calints.

Different bad-pixel/coaddition procedures can also affect comparisons. Cleaner
backgrounds alone do not establish better planet-flux recovery; use consistent
SNR definitions, position checks, and injection/recovery tests.

## Validation status

The underlying F1140C preparation was run on official inputs with JWST3.0.0;
this generalized wrapper was checked for syntax, selection mappings, header
mismatch rejection, and coaddition against the prepared F1140C output. The
F1550C generalized branch has not been run end-to-end as part of this release.
