"""Fit the MIRI FLIP optical model to the processed HIP 65426 observations."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import miri_forward
from miri_forward import Configuration, build_flip_model, prepare_configuration
from propagation_classes import rotate_complex_pupil


HERE = Path(miri_forward.__file__).resolve().parent
INPUTS = HERE / 'miri_inputs'
DEFAULT_DATA = INPUTS / 'F1140C'
DEFAULT_WSS_OPD = INPUTS / 'opd' / 'R2022071702-NRCA3_FP1-1.fits'
SPECTRAL_INPUTS = INPUTS / 'f1140c_wavelengths.json'


def load_observations(data_dir, science_obs, reference_dither):
    config = json.loads((data_dir / 'config.json').read_text())
    if (config['instrument'], config['filter']) != ('MIRI', 'F1140C'):
        raise ValueError('This training script uses the F1140C processed observations.')
    size = config['num_det_px']
    cx, cy = config['crop_center_xy_0based']
    left, bottom = cx - size // 2, cy - size // 2
    crop = np.s_[bottom:bottom + size, left:left + size]
    mask = np.load(data_dir / config['pixel_mask']) > 0
    expected_mask = np.load(data_dir / 'pixel_masks_full.npy')[crop] > 0
    if mask.shape != (size, size) or not np.array_equal(mask, expected_mask):
        raise ValueError('The supplied pixel mask does not match the observation crop.')
    reference_path = (data_dir / 'demo_data/HIP-68245/full_im'
                      / f'reference_006_{reference_dither:05d}COADDALL.npy')
    science_path = (data_dir / 'demo_data/HIP-65426/full_im'
                    / f'target_{science_obs:03d}_00001COADDALL.npy')
    images = {}
    for stage, path in [('reference', reference_path), ('science', science_path)]:
        frame = np.load(path)[0][crop].astype(np.float64)
        valid = mask & np.isfinite(frame)
        if frame.shape != mask.shape or not valid.any():
            raise ValueError(f'Invalid cropped observation: {path}')
        images[stage] = (frame, valid)
    # The geometric center of an even-sized array lies between two pixel centers.
    coron_x, coron_y = config['coron_center_xy_0based']
    offset_xy = (coron_x - (left + (size - 1) / 2),
                 coron_y - (bottom + (size - 1) / 2))
    return config, images, offset_xy, {'reference': str(reference_path), 'science': str(science_path)}


def prepare_training_optics(config, monochromatic, nlambda=3, oversample=4, wss_opd=None):
    spectral = json.loads(SPECTRAL_INPUTS.read_text())
    wavelengths = np.asarray(spectral['wavelengths_m'])
    weights = np.asarray(spectral['weights'])
    center_wavelength = wavelengths[len(wavelengths) // 2]
    # Build the instrument without downloading a spectrum for a cached quadrature.
    setup = prepare_configuration(Configuration(
        monochromatic_m=center_wavelength, oversample=oversample,
    ))
    instrument = setup['instrument']
    if not monochromatic:
        if nlambda != len(wavelengths):
            from stsynphot import grid_to_spec

            source = grid_to_spec('phoenix', 9000, 0, 4)
            wavelengths, weights = instrument._get_weights(source=source, nlambda=nlambda)
        setup['wavelengths'] = wavelengths
        setup['weights'] = weights / weights.sum()
    if wss_opd is not None:
        instrument.load_wss_opd(str(wss_opd.resolve()), backout_si_wfe=True, verbose=False)
    instrument.pixelscale = config['pixel_scale_arcsec']
    setup['system'] = instrument.get_optical_system(
        fft_oversample=setup['config'].oversample, fov_pixels=config['num_det_px'],
    )
    return setup


class BroadbandFit(nn.Module):
    """Share the fitted parameters across all FLIP wavelength evaluations."""

    def __init__(self, setup, offset_xy, device):
        super().__init__()
        self.models = nn.ModuleList()
        self.wavefronts = nn.ModuleList()
        self.inputs = []
        self.spectral_weights = setup['weights']
        for wavelength in setup['wavelengths']:
            model, wave, opd, weights, wlens, optics = build_flip_model(setup, wavelength)
            # Change the detector sampling origin without shifting the incident star.
            coordinate = (torch.arange(optics['npix'], dtype=torch.float64)
                          - (optics['npix'] - 1) / 2) / optics['npix']
            pixel_rad = optics['pixel_scale_arcsec'] * np.pi / (180 * 3600)
            for offset, matrix in zip(offset_xy, (model.x_mat, model.y_mat)):
                phase = -2 * np.pi * coordinate * offset * pixel_rad * optics['diameter_m'] / wavelength
                with torch.no_grad():
                    matrix.mul_(torch.exp(1j * phase)[:, None])
            model.requires_grad_(False)
            wave.requires_grad_(False)
            model.to(device)
            wave.to(device)
            for name in ('aperture', 'lyot', 'fpm', 'nircam_opd'):
                setattr(model, name, getattr(model, name).to(device))
            wave.wavenumbers = wave.wavenumbers.to(device)
            if self.models:
                first = self.models[0]
                for name in ('wfe_offsets', 'nircam_offsets', 'angle_offsets',
                             'flux_correction', 'detector_flat_field'):
                    setattr(model, name, getattr(first, name))
            self.models.append(model)
            self.wavefronts.append(wave)
            self.inputs.append((opd.to(device), weights.to(device), wlens.to(device)))
        print(f'Prepared {len(self.models)} wavelength(s) on {device}', flush=True)

    def forward(self):
        prediction = None
        for model, wave, inputs, weight in zip(self.models, self.wavefronts, self.inputs, self.spectral_weights):
            if len(self.models) > 1 and torch.is_grad_enabled():
                image = checkpoint(model, wave, *inputs, use_reentrant=False)
            else:
                image = model(wave, *inputs)
            model.last_oversampled = None
            term = float(weight) * image.squeeze()
            prediction = term if prediction is None else prediction + term
        return prediction


def stage_optimizer(fit, phase, learning_rate, fit_pixels):
    fit.requires_grad_(False)
    model = fit.models[0]
    if phase == 'position':
        groups = [(model.angle_offsets, 10 * learning_rate)]
    elif phase == 'reference_opd':
        groups = [(model.wfe_offsets, learning_rate), (model.nircam_offsets, learning_rate)]
    else:
        groups = [(model.nircam_offsets, learning_rate)]
    if fit_pixels:
        groups.append((model.detector_flat_field, 1000 * learning_rate))
    for module, _ in groups:
        module.requires_grad_(True)
    return torch.optim.AdamW(
        [{'params': module.parameters(), 'lr': lr} for module, lr in groups], weight_decay=0,
    )


@torch.no_grad()
def initialize_science_post_opd(fit, rms_nm, seed):
    grid = fit.models[0].nircam_offsets.grid[0]
    pupil = torch.zeros_like(grid, dtype=torch.bool)
    for model in fit.models:
        angle = float(model.instrument_settings.get('rotation_deg', 0.0))
        stop = rotate_complex_pupil(model.lyot.to(torch.complex128), angle).abs()
        amplitude = (stop * model.internal_amplitude.abs()).reshape_as(grid)
        # Exclude zero transmission and negligible interpolation at the edge.
        pupil |= amplitude > 1e-3 * amplitude.max()
    count = int(pupil.sum())
    if count < 2:
        raise RuntimeError('The post-mask pupil is empty or too small.')
    if rms_nm > 0:
        generator = torch.Generator(device='cpu').manual_seed(seed)
        noise = torch.randn(count, generator=generator, dtype=torch.float64)
        noise -= noise.mean()
        noise *= (rms_nm * 1e-9) / noise.square().mean().sqrt()
        grid[pupil] += noise.to(grid)
    return grid.detach().clone(), pupil


@torch.no_grad()
def load_reference_calibration(fit, path):
    model = fit.models[0]
    with np.load(path) as reference:
        for key, grid in (
            ('pre_opd_delta_m', model.wfe_offsets.grid),
            ('post_opd_delta_m', model.nircam_offsets.grid),
            ('flat_field', model.detector_flat_field.grid),
        ):
            saved = reference[key]
            if saved.shape != tuple(grid.shape) or not np.isfinite(saved).all():
                raise ValueError(f'Invalid {key} in reference calibration {path}.')
            grid.copy_(torch.as_tensor(saved, dtype=grid.dtype, device=grid.device))


def fit_observation(fit, stage, data, valid, steps, warmup, flat_start, lr, science_opd_lr_factor,
                    output_dir, log, device, *, science_loss='l1', smooth_l1_beta=0.02,
                    post_opd_noise_nm=0.0, post_opd_seed=0):
    data = torch.as_tensor(data, device=device)
    valid = torch.as_tensor(valid, device=device)
    # One fixed intensity scale per exposure keeps the loss units comparable within a stage.
    scale = torch.quantile(data[valid].abs(), 0.95).clamp_min(1e-12)
    model = fit.models[0]
    with torch.no_grad():
        model.angle_offsets.data.zero_()
        model.flux_correction.data.fill_(1)
    mid = data.shape[-1] // 2
    window = (slice(mid - 15, mid + 15),) * 2
    core_valid = valid[window]
    target_flux = data[window][core_valid].sum()
    if not torch.isfinite(target_flux) or target_flux <= 0:
        raise ValueError(f'{stage} observation has nonpositive central flux.')
    previous_phase = None
    for iteration in range(steps):
        phase = 'position' if iteration < warmup else f'{stage}_opd'
        if stage == 'science' and iteration == warmup:
            post_opd_start, post_opd_pupil = initialize_science_post_opd(
                fit, post_opd_noise_nm, post_opd_seed,
            )
            if post_opd_noise_nm > 0:
                print(f'Science OPD initialization at step {iteration + 1}: '
                      f'{post_opd_noise_nm:g} nm RMS, seed {post_opd_seed}', flush=True)
        fit_pixels = stage == 'reference' and phase != 'position' and iteration >= flat_start
        if (phase, fit_pixels) != previous_phase:
            phase_lr = lr * science_opd_lr_factor if phase == 'science_opd' else lr
            optimizer = stage_optimizer(fit, phase, phase_lr, fit_pixels)
            previous_phase = (phase, fit_pixels)
        optimizer.zero_grad(set_to_none=True)
        pred = fit()
        if phase == 'position':
            with torch.no_grad():
                predicted_flux = pred[window][core_valid].sum()
                if not torch.isfinite(predicted_flux) or predicted_flux <= 0:
                    raise RuntimeError(f'{stage} prediction has nonpositive central flux.')
                ratio = target_flux / predicted_flux
            # Apply the same scalar to this prediction and the next forward pass.
            pred = pred * ratio
        residual = (pred[valid] - data[valid]) / scale
        if stage == 'reference':
            loss = F.smooth_l1_loss(residual, torch.zeros_like(residual))
        elif phase == 'science_opd' and science_loss == 'smooth-l1':
            loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=smooth_l1_beta)
        else:
            loss = residual.abs().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f'{stage} step {iteration + 1} produced a nonfinite loss.')
        loss.backward()
        optimizer.step()
        if phase == 'position':
            with torch.no_grad():
                model.flux_correction.data.mul_(ratio)
        row = (stage, iteration + 1, phase, fit_pixels, loss.item())
        log.writerow(row)
        if iteration == 0 or iteration + 1 == steps or iteration % 100 == 99:
            print(f'{stage} {iteration + 1}/{steps} {phase}: loss={loss.item():.6g}', flush=True)
    with torch.no_grad():
        pred = fit()
        residual = data - pred
        if not torch.isfinite(pred).all():
            raise RuntimeError(f'{stage} final prediction has nonfinite pixels.')
    arrays = {'observation': data, 'prediction': pred, 'residual': residual, 'valid_mask': valid,
              'pre_opd_delta_m': model.wfe_offsets.grid, 'post_opd_delta_m': model.nircam_offsets.grid,
              'angle_offset_rad': model.angle_offsets.data, 'flux_scale': model.flux_correction.data,
              'flat_field': model.detector_flat_field.grid}
    if stage == 'science':
        arrays['post_opd_start_delta_m'] = post_opd_start
        arrays['post_opd_pupil_mask'] = post_opd_pupil
    np.savez_compressed(output_dir / f'{stage}_fit.npz', **{
        name: array.detach().cpu().numpy() for name, array in arrays.items()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--science-obs', type=int, choices=[4, 5], default=4)
    parser.add_argument('--reference-dither', type=int, choices=range(1, 10), default=1)
    parser.add_argument('--reference-iters', type=int, default=5500)
    parser.add_argument('--science-iters', type=int, default=5500)
    parser.add_argument('--position-iters', type=int, default=600)
    parser.add_argument('--flat-field-start', type=int, default=3500)
    parser.add_argument('--learning-rate', type=float, default=4e-9)
    parser.add_argument('--science-opd-lr-factor', type=float, default=0.005)
    parser.add_argument('--science-loss', choices=['l1', 'smooth-l1'], default='l1',
                        help='Loss used for science OPD fine-tuning after position and flux alignment.')
    parser.add_argument('--smooth-l1-beta', type=float, default=0.02,
                        help='Smooth L1 transition threshold in normalized residual units.')
    parser.add_argument('--monochromatic', action='store_true', help='Use the middle wavelength for a quick check.')
    parser.add_argument('--nlambda', type=int, default=3, help='Number of spectral bins used in the fit.')
    parser.add_argument('--oversample', type=int, default=4, help='FFT and detector oversampling factor.')
    parser.add_argument('--wss-opd', type=Path, default=DEFAULT_WSS_OPD, help='Local measured JWST WSS FITS file for the initial OTE OPD.')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--reference-fit', type=Path,
                        help='Reuse reference_fit.npz from a run with the same optical and data settings.')
    parser.add_argument('--post-opd-noise-nm', type=float, default=0.0,
                        help='RMS of a one-time perturbation at the first science OPD step.')
    parser.add_argument('--post-opd-seed', type=int, default=0)
    args = parser.parse_args()
    if args.reference_fit is not None and not args.reference_fit.is_file():
        parser.error('--reference-fit must point to a saved reference_fit.npz.')
    if not np.isfinite(args.post_opd_noise_nm) or args.post_opd_noise_nm < 0:
        parser.error('--post-opd-noise-nm must be finite and nonnegative.')
    if not 0 <= args.post_opd_seed < 2**64:
        parser.error('--post-opd-seed must be in [0, 2**64).')
    if not 0 < args.position_iters < min(args.reference_iters, args.science_iters):
        parser.error('position-iters must be positive and smaller than both stage lengths.')
    if args.nlambda < 1 or args.oversample < 2:
        parser.error('nlambda must be positive and oversample must be at least 2.')
    if args.wss_opd is not None and not args.wss_opd.is_file():
        parser.error('wss-opd must be a local measured WSS FITS file.')
    if args.learning_rate <= 0 or args.science_opd_lr_factor <= 0:
        parser.error('Learning rates must be positive.')
    if not np.isfinite(args.smooth_l1_beta) or args.smooth_l1_beta <= 0:
        parser.error('smooth-l1-beta must be finite and positive.')
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'auto':
        device = 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this Python environment.')
    torch.set_num_threads(4)
    config, images, offset, paths = load_observations(args.data_dir, args.science_obs, args.reference_dither)
    setup = prepare_training_optics(config, args.monochromatic, args.nlambda,
                                    args.oversample, args.wss_opd)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = dict(observations=paths, arguments=vars(args), wavelengths_m=setup['wavelengths'].tolist(),
                    weights=setup['weights'].tolist(), detector_center_offset_xy=offset,
                    telescope_opd=str(args.wss_opd.resolve() if args.wss_opd else setup['instrument'].pupilopd),
                    device=device,
                    pixel_scale_arcsec=config['pixel_scale_arcsec'],
                    detector_model='Optical propagation and pixel integration with fitted flat field',
                    spectral_input=('Middle wavelength, unit weight' if args.monochromatic else
                                    'PHOENIX 9000 K, solar metallicity, log g=4; F1140C throughput'),
                    oversample=args.oversample, geometric_distortion=False, detector_scattering=False)
    (args.output_dir / 'run_config.json').write_text(json.dumps(metadata, indent=2, default=str) + '\n')
    import poppy
    with patch.object(poppy.OpticalSystem, 'calc_psf', side_effect=RuntimeError('Expected FLIP propagation')):
        fit = BroadbandFit(setup, offset, device)
        with (args.output_dir / 'loss.csv').open('w', newline='', buffering=1) as handle:
            log = csv.writer(handle)
            log.writerow(['stage', 'iteration', 'phase', 'fit_flat_field', 'normalized_loss'])
            if args.reference_fit is None:
                fit_observation(fit, 'reference', *images['reference'], args.reference_iters,
                                args.position_iters, args.flat_field_start, args.learning_rate,
                                args.science_opd_lr_factor, args.output_dir, log, device)
            else:
                load_reference_calibration(fit, args.reference_fit)
                print(f'Reusing Stage 1 calibration from {args.reference_fit}', flush=True)
            fit_observation(fit, 'science', *images['science'], args.science_iters, args.position_iters,
                            args.flat_field_start, args.learning_rate, args.science_opd_lr_factor,
                            args.output_dir, log, device, science_loss=args.science_loss,
                            smooth_l1_beta=args.smooth_l1_beta, post_opd_noise_nm=args.post_opd_noise_nm,
                            post_opd_seed=args.post_opd_seed)
    print(f'Wrote training results to {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
