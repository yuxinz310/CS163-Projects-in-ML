"""MIRI optical inputs and execution of the locally adapted original FLIP model."""
from dataclasses import dataclass, asdict
from pathlib import Path
import gc
import hashlib
import inspect
import json
import os

import numpy as np
import torch
from propagation_classes import BroadbandWavefront, PointPropagate
from dl_utils import arcsec2rad


@dataclass(frozen=True)
class Configuration:
    filter: str = 'F1140C'
    image_mask: str = 'FQPM1140'
    pupil_mask: str = 'MASKFQPM'
    nlambda: int = 21
    oversample: int = 2
    fov_arcsec: float = 12.0
    teff_k: float = 9000.0
    metallicity: float = 0.0
    log_g: float = 4.0
    pupil_npix: int | None = None
    monochromatic_m: float | None = None


def prepare_configuration(config):
    """Construct STPSF optics/spectral sampling; do not compute any PSF here."""
    reference_data = Path(__file__).resolve().parent / 'miri_inputs' / 'stpsf-data'
    os.environ.setdefault('STPSF_PATH', str(reference_data))
    os.environ.setdefault('PYSYN_CDBS', 'https://ssb.stsci.edu/trds')
    from astropy.config import get_config

    # Set the backend before POPPY imports its array helpers.
    get_config('poppy')['use_cupy'] = False
    import stpsf
    import poppy
    from stsynphot import grid_to_spec
    if (config.filter, config.image_mask, config.pupil_mask) != ('F1140C', 'FQPM1140', 'MASKFQPM'):
        raise ValueError('This workspace explicitly implements F1140C / FQPM1140 / MASKFQPM.')
    if config.oversample < 2:
        raise ValueError('Use oversample >= 2; the original FLIP oversample=1 branch needs separate auditing.')
    inst = stpsf.MIRI()
    inst.filter, inst.image_mask, inst.pupil_mask = config.filter, config.image_mask, config.pupil_mask
    # Controlled optical comparison: no jitter/IPC/distortion or empirical detector calibration.
    inst.options['jitter'] = None
    poppy.conf.use_multiprocessing = False
    source = None
    if config.monochromatic_m is not None:
        wavelengths, weights = np.array([config.monochromatic_m]), np.array([1.0])
    else:
        source = grid_to_spec('phoenix', config.teff_k, config.metallicity, config.log_g)
        wavelengths, weights = inst._get_weights(source=source, nlambda=config.nlambda)
    system = inst.get_optical_system(fft_oversample=config.oversample, fov_arcsec=config.fov_arcsec)
    if config.pupil_npix is not None:
        if config.pupil_npix < 16 or config.pupil_npix % 2:
            raise ValueError('pupil_npix must be even and >= 16.')
        system.npix = config.pupil_npix
    weights = np.asarray(weights, dtype=np.float64)
    return dict(config=config, instrument=inst, system=system, source=source,
                wavelengths=np.asarray(wavelengths, dtype=np.float64), weights=weights/weights.sum())


def optical_inputs(setup, wavelength):
    """Sample named MIRI elements, without propagating a reference wavefront.

    STPSF is used as an optical-design source only. Actual propagation is
    performed later by FLIP BroadbandWavefront/PointPropagate.
    """
    import astropy.units as u
    import poppy
    system, config = setup['system'], setup['config']
    planes = system.planes
    names = [p.planetype.name for p in planes]
    expected = ['pupil', 'inversion', 'pupil', 'image', 'pupil', 'pupil', 'rotation', 'pupil', 'detector']
    if names != expected:
        raise RuntimeError(f'MIRI plane order changed; inspect before running: {names}')
    if not isinstance(planes[2], poppy.FQPM_FFT_aligner) or not isinstance(planes[4], poppy.FQPM_FFT_aligner):
        raise RuntimeError('Expected forward/backward FQPM alignment elements.')
    native = system.input_wavefront(wavelength=wavelength)
    n, diameter = native.shape[0], native.diam.to_value(u.m)

    def array(value, shape):
        return np.broadcast_to(np.asarray(value), shape).copy()

    entrance = array(planes[0].get_phasor(native), (n, n))
    if np.max(np.abs(planes[0].get_opd(native))) >= wavelength/2:
        raise ValueError('Entrance OPD exceeds the unwrapped phase range; export the OPD explicitly.')
    aperture = np.abs(entrance)
    telescope_opd = np.angle(entrance)*wavelength/(2*np.pi)
    axes = {'x': (1,), 'y': (0,), 'both': (0, 1)}[planes[1].axis]
    aperture, telescope_opd = np.flip(aperture, axes).copy(), np.flip(telescope_opd, axes).copy()

    # POPPY's aligner mutates a uniform dummy field; extract only that phase screen.
    alignments = []
    for plane in (planes[2], planes[4]):
        dummy = system.input_wavefront(wavelength=wavelength)
        dummy.wavefront[:] = 1
        plane.get_opd(dummy)
        alignments.append(np.array(dummy.wavefront, dtype=np.complex128, copy=True))

    focal_wave = poppy.Wavefront(
        wavelength=wavelength, npix=n*config.oversample,
        pixelscale=(wavelength/diameter/config.oversample)*u.rad/u.pixel,
        oversample=config.oversample,
    )
    focal_wave._image_centered = 'corner'
    fpm = array(planes[3].get_phasor(focal_wave), focal_wave.shape).astype(np.complex128)
    lyot = np.abs(array(planes[5].get_phasor(native), (n, n)))
    internal = array(planes[7].get_phasor(native), (n, n))
    if np.max(np.abs(planes[7].get_opd(native))) >= wavelength/2:
        raise ValueError('Internal OPD exceeds the unwrapped phase range; export the OPD explicitly.')
    internal_opd = np.angle(internal)*wavelength/(2*np.pi)
    internal_amplitude = np.abs(internal)
    detector = planes[-1]
    return dict(aperture=aperture, telescope_opd=telescope_opd, fpm=fpm, lyot=lyot,
                internal_opd=internal_opd, internal_amplitude=internal_amplitude,
                pre_alignment=alignments[0], post_alignment=alignments[1],
                rotation_deg=float(planes[6].angle), npix=n, diameter_m=diameter,
                detector_npix=int(detector.fov_pixels.to_value(u.pixel)),
                pixel_scale_arcsec=float(detector.pixelscale.to_value(u.arcsec/u.pixel)))


def build_flip_model(setup, wavelength):
    """Instantiate the copied/adapted FLIP classes using MIRI optical arrays."""
    a = optical_inputs(setup, wavelength)
    tensor = lambda x, dtype=torch.float64: torch.tensor(x, dtype=dtype)
    wlens = tensor([wavelength])
    wave = BroadbandWavefront(a['npix'], a['diameter_m'], np.array([wavelength]),
                              tensor([1.0]), angles=tensor([0.0, 0.0]), DEVICE='cpu')
    args = (a['npix'], wlens, a['diameter_m']/a['npix'], a['detector_npix'],
            arcsec2rad(a['pixel_scale_arcsec']), None, [0.0, 0.0], True, False)
    settings = dict(instrument='MIRI', fixed_lyot=True, disable_nircam_shift=True,
                    pre_fpm_alignment=tensor(a['pre_alignment'],torch.complex128),
                    post_fpm_alignment=tensor(a['post_alignment'],torch.complex128),
                    internal_amplitude=tensor(a['internal_amplitude']), rotation_deg=a['rotation_deg'])
    model = PointPropagate(tensor(a['aperture'])[None], tensor(a['lyot'])[None],
                          tensor(a['fpm'],torch.complex128)[None,None], tensor(a['internal_opd'])[None,None],
                          args, oversample=setup['config'].oversample, num_det_px=a['detector_npix'],
                          instrument_settings=settings).double().eval()
    return model, wave, tensor(a['telescope_opd']), tensor([1.0]), wlens, a


def predict_flip(setup, record_wavelength_index=None):
    """Compute PSFs with FLIP only; this function never calls STPSF calc_psf."""
    oversampled = detector = None
    recorded = None
    oversample = setup['config'].oversample
    for i, (wavelength, weight) in enumerate(zip(setup['wavelengths'], setup['weights'])):
        print(f'FLIP {i+1}/{len(setup["weights"])}: {wavelength*1e6:.5f} um', flush=True)
        model, wave, opd, weights, wlens, a = build_flip_model(setup, wavelength)
        assert type(model) is PointPropagate
        assert model.forward.__func__ is PointPropagate.forward
        model.record_intermediates = i == record_wavelength_index
        with torch.no_grad():
            result = model(wave, opd, weights, wlens).squeeze().cpu().numpy()
            fine = model.last_oversampled.squeeze().cpu().numpy()
        if result.ndim != 2 or fine.shape != tuple(np.array(result.shape)*oversample):
            raise RuntimeError(f'Unexpected FLIP shapes: detector {result.shape}; fine {fine.shape}')
        detector = weight*result if detector is None else detector+weight*result
        oversampled = weight*fine if oversampled is None else oversampled+weight*fine
        if model.record_intermediates:
            recorded = dict(wavelength_m=float(wavelength), arrays=a,
                            fields={k:v.squeeze().detach().cpu().numpy().copy() for k,v in model.intermediates.items()})
        del model, wave, opd, weights, wlens
        gc.collect()
    if not np.all(np.isfinite(detector)) or np.any(detector < 0) or detector.sum() <= 0:
        raise RuntimeError('Nonfinite or nonphysical FLIP prediction.')
    model_path = Path(inspect.getfile(PointPropagate)).resolve()
    return dict(oversampled=oversampled, detector=detector, recorded=recorded,
                model_class=f'{PointPropagate.__module__}.{PointPropagate.__name__}',
                model_source=str(model_path), model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest())


def calculate_stpsf_reference(setup):
    """Separate STPSF/POPPY propagation using identical optical configuration."""
    from astropy.io import fits
    hdu = setup['system'].calc_psf(wavelength=setup['wavelengths'], weight=setup['weights'], normalize='first')[0]
    fine = np.array(hdu.data, copy=True)
    k = setup['config'].oversample
    n = fine.shape[0]//k
    native = fine.reshape(n,k,n,k).sum((1,3))
    primary = fits.PrimaryHDU(fine, header=hdu.header.copy())
    primary.header['EXTNAME']='OVERSAMP'
    primary.header['FILTER']=setup['config'].filter
    primary.header['CORONMSK']=setup['config'].image_mask
    primary.header['PUPIL']=setup['config'].pupil_mask
    primary.header['CMPMODE']=('OPTICAL','No jitter/IPC/geometric detector distortion')
    primary.header['PIXELSCL']=float(setup['instrument'].pixelscale)/k
    dhdu=fits.ImageHDU(native,name='DET_SAMP')
    dhdu.header['PIXELSCL']=float(setup['instrument'].pixelscale)
    return dict(oversampled=fine, detector=native, hdus=fits.HDUList([primary,dhdu]))


def compare_arrays(flip, reference):
    """Report shape and absolute-scale agreement without fitting/rescaling outputs."""
    flip, reference = np.asarray(flip), np.asarray(reference)
    if flip.shape != reference.shape:
        raise ValueError(f'Pixel grids differ: {flip.shape} vs {reference.shape}')
    if not np.all(np.isfinite(flip)) or not np.all(np.isfinite(reference)):
        raise ValueError('Comparison requires finite image values.')
    if flip.sum() <= 0 or reference.sum() <= 0:
        raise ValueError('Comparison requires positive total flux.')
    flip_unit, reference_unit = flip/flip.sum(), reference/reference.sum()
    x,y=flip.ravel()-flip.mean(), reference.ravel()-reference.mean()
    return dict(shape=list(flip.shape), pearson_r=float(np.dot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)),
                relative_l2=float(np.linalg.norm(flip-reference)/np.linalg.norm(reference)),
                unit_flux_relative_l2=float(np.linalg.norm(flip_unit-reference_unit)/np.linalg.norm(reference_unit)),
                max_absolute_difference=float(np.max(np.abs(flip-reference))),
                max_difference_over_stpsf_peak=float(np.max(np.abs(flip-reference))/reference.max()),
                flip_sum=float(flip.sum()), stpsf_sum=float(reference.sum()),
                relative_flux_error=float(abs(flip.sum()-reference.sum())/reference.sum()))


def plot_comparison(flip, reference, title, difference_limit=None, raw_difference=False,
                    normalize_total=False):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FuncFormatter
    flip, reference = np.asarray(flip), np.asarray(reference)
    compare_arrays(flip, reference)
    if normalize_total:
        if not raw_difference:
            raise ValueError('Use raw_difference=True for the difference of unit-total-flux PSFs.')
        flip, reference = flip/flip.sum(), reference/reference.sum()
    intensity_label = 'Intensity (unit total flux per PSF)' if normalize_total else 'Intensity (unit input flux)'
    fig, axes=plt.subplots(1,3,figsize=(16,4.7),constrained_layout=True)
    h,w=flip.shape
    norm=LogNorm(vmin=reference.max()*1e-6,vmax=max(reference.max(),flip.max()))
    for ax,array,label in zip(axes[:2],[reference,flip],['STPSF optical reference','FLIP MIRI forward']):
        im=ax.imshow(array,origin='lower',extent=[0,w,0,h],cmap='magma',norm=norm)
        ax.set(title=label,xlabel='x [pixel]',ylabel='y [pixel]')
        fig.colorbar(im,ax=ax,shrink=.85,label=intensity_label)
    delta=flip-reference
    if not raw_difference:
        delta=delta/reference.max()
    if difference_limit is None:
        maximum=float(np.abs(delta).max())
        difference_limit=maximum if maximum > 0 else np.finfo(float).eps
    im=axes[2].imshow(delta,origin='lower',extent=[0,w,0,h],cmap='RdBu_r',vmin=-difference_limit,vmax=difference_limit)
    residual_title = 'Unit-flux FLIP - unit-flux STPSF' if normalize_total else ('FLIP - STPSF' if raw_difference else '(FLIP - STPSF) / STPSF peak')
    axes[2].set(title=residual_title,xlabel='x [pixel]',ylabel='y [pixel]')
    def difference_tick(value, _):
        if value == 0:
            return '0'
        return f'{value:.2e}' if abs(value) < 1e-5 else f'{value:.6f}'.rstrip('0').rstrip('.')
    fig.colorbar(im,ax=axes[2],shrink=.85,extend='both' if np.any(np.abs(delta)>difference_limit) else 'neither',
                 ticks=np.linspace(-difference_limit,difference_limit,5),
                 format=FuncFormatter(difference_tick), label='Difference in displayed intensity units')
    fig.suptitle(title)
    return fig


def save_results(setup, prediction, reference, output_dir):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output_dir/'psfs.npz',flip_oversampled=prediction['oversampled'],flip_detector=prediction['detector'],
                        stpsf_oversampled=reference['oversampled'],stpsf_detector=reference['detector'])
    reference['hdus'].writeto(output_dir/'stpsf_optical_reference.fits',overwrite=True)
    metrics={name:compare_arrays(prediction[name],reference[name]) for name in ['oversampled','detector']}
    record=dict(configuration=asdict(setup['config']),wavelengths_m=setup['wavelengths'].tolist(),weights=setup['weights'].tolist(),
                telescope_opd=str(setup['instrument'].pupilopd),pixel_scale_arcsec=float(setup['instrument'].pixelscale),
                forward_class=prediction['model_class'],forward_source=prediction['model_source'],forward_sha256=prediction['model_sha256'],
                source_description=('Monochromatic on-axis point source; unit incident flux' if setup['config'].monochromatic_m is not None
                                    else 'PHOENIX approximation to HIP 65426 host star; on-axis point source; unit incident flux'),
                observation_matched=False,
                coordinate_inversion_axis=setup['system'].planes[1].axis,
                instrument_rotation_deg=float(setup['system'].planes[6].angle),
                rotation_interpolation='PyTorch bilinear; no fitting to the reference image',
                optical_inputs='STPSF named element transmissions/OPDs only',
                miri_adaptations=['complex FQPM','pre/post FFT alignment','instrument frame rotation using torch bilinear interpolation',
                                  'MIRI internal OPD and amplitude','MIRI wavelength/weight and pixel scale',
                                  'fixed Lyot stop without zero-shift resampling','no NIRCam empirical blur/shift'],
                detector_configuration='unit flat field and flux correction; no calibrated MIRI detector kernel',
                reference_effects='optical only; excludes jitter, IPC and geometric detector distortion',
                stpsf_options=dict(setup['instrument'].options),
                aperture_name=setup['instrument'].aperturename,
                include_instrument_wfe=bool(setup['instrument'].include_si_wfe),
                package_versions={name: __import__('importlib.metadata', fromlist=['version']).version(name)
                                  for name in ['stpsf','poppy','torch','numpy','astropy']},metrics=metrics)
    (output_dir/'configuration_and_metrics.json').write_text(json.dumps(record,indent=2))
    return metrics


def load_stpsf_reference(setup, path):
    """Load a numerical optical reference; reject mismatched sampling/effects."""
    from astropy.io import fits
    import warnings
    with fits.open(path) as hdus:
        fine_hdu=hdus['OVERSAMP']
        header=fine_hdu.header
        for key,expected in [('FILTER',setup['config'].filter),('CORONMSK',setup['config'].image_mask),
                             ('PUPIL',setup['config'].pupil_mask)]:
            if str(header.get(key,'')) != expected:
                raise ValueError(f'Reference {key}={header.get(key)!r}; expected {expected!r}.')
        n=len(setup['wavelengths'])
        if header.get('NWAVES') != n:
            raise ValueError('Reference wavelength count does not match FLIP.')
        wavelengths=np.array([header[f'WAVE{i}'] for i in range(n)])
        weights=np.array([header[f'WGHT{i}'] for i in range(n)])
        np.testing.assert_allclose(wavelengths,setup['wavelengths'],rtol=1e-10,atol=0)
        np.testing.assert_allclose(weights/weights.sum(),setup['weights'],rtol=1e-9,atol=1e-12)
        if str(header.get('JITRTYPE','none')).lower() not in ['none','']:
            raise ValueError('Reference includes jitter; this comparison uses optical-only FLIP. Export a matching optical reference.')
        fine=np.array(fine_hdu.data,copy=True)
        k=setup['config'].oversample
        np.testing.assert_allclose(header['PIXELSCL'],setup['instrument'].pixelscale/k,rtol=1e-10)
        ny,nx=fine.shape
        expected_n=int(setup['system'].planes[-1].fov_pixels.value)*k
        if (ny,nx) != (expected_n,expected_n):
            raise ValueError('Reference field or image dimensions differ from the requested FLIP grid.')
        if ny%k or nx%k:
            raise ValueError('Reference image is incompatible with the detector integration factor.')
        native=fine.reshape(ny//k,k,nx//k,k).sum((1,3))
        if 'DET_SAMP' in hdus:
            np.testing.assert_allclose(native,hdus['DET_SAMP'].data,rtol=1e-9,atol=1e-15)
        if 'CMPMODE' not in header:
            warnings.warn('Check the external reference OPD, pupil shifts, WFE and source offset: these are not fully encoded by filter names.')
        return dict(oversampled=fine,detector=native,hdus=fits.HDUList([h.copy() for h in hdus]))
