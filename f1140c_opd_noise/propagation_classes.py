import torch.nn as nn
import torch.nn.functional as F
import torch
import numpy as np 
import math 
from dl_utils import pixel_coords, crop_to, partial_MFT,shift_image_subpixel
from model_classes import ShiftModule, GridOffsetModule,FlatFieldingModule,PerMirrorZernikes, OPDOffsetModule, FluxOffsetModule,AngleOffsetModule,LinearInterpOPD,PTT_OPD,LearnableGaussianBlur



class Wavefront(nn.Module):
    def __init__(self, npixels: int, diameter: float, wavelength: float, peak_flux: float, angles = None):
        super().__init__()
        self.wavelength = nn.Parameter(wavelength, requires_grad=False)
        self.pixel_scale = nn.Parameter(torch.from_numpy(np.asarray(diameter / npixels, float)), requires_grad=False)
        self.wavenumber = 2 * np.pi / self.wavelength
        self.npixels = npixels
        self.diameter = diameter
        self.peak_flux = nn.Parameter(peak_flux, requires_grad=True)
        self.coordinates = nn.Parameter(pixel_coords(self.npixels, self.diameter), requires_grad=False)
        if angles is None:
            angles = torch.zeros(2)
        self.angles = nn.Parameter(angles)
        self.reset()

    def reset(self):
        if hasattr(self, 'amplitude'):
            self.amplitude.data = torch.ones_like(self.amplitude.data) / self.npixels**1
            self.phase.data = torch.zeros_like(self.phase.data)
        else:
            self.amplitude = nn.Parameter(torch.ones((1, self.npixels, self.npixels), dtype=torch.float64) / self.npixels**1)
            self.phase = nn.Parameter(torch.zeros((1, self.npixels, self.npixels), dtype=torch.float64))

    def get_phasor(self, angles_offset=None):
        opd = self.get_tilt_opd(angles_offset)
        return self.amplitude * torch.exp(1j * (self.phase + opd))

    def get_tilt_opd(self, angles_offset=None):
        if angles_offset is not None:
            opd = -((self.angles + angles_offset)[:, None, None] * self.coordinates).sum(0)
        else:
            opd = -(self.angles[:, None, None] * self.coordinates).sum(0)

        opd = opd[None] * self.wavenumber
        return opd

    def tilt(self, angles):
        """
        Tilts the wavefront by the (x, y) angles.

        Parameters
        ----------
        angles : Array, radians
            The (x, y) angles by which to tilt the wavefront.

        Returns
        -------
        wavefront : Wavefront
            The tilted wavefront.
        """
        coords = self.coordinates
        opd = -(angles[:, None, None] * coords).sum(0)
        opd = opd[None]
        return self.add_opd(opd)

    def add_opd(self, opd):
        self.phase.data = self.phase.data + self.wavenumber * opd

    def propagate(self, phasor = None, pad: int = 2):
        npixels = self.npixels

        if pad > 1:
            _npixels = (npixels * (pad - 1)) // 2
            phasor = torch.nn.functional.pad(phasor, (_npixels, ) * 4)

        phasor = torch.fft.fftshift(torch.fft.ifft2(phasor), dim=[-2, -1])

        return phasor

    def forward(self, phasor, layer, normalize=False):
        new_phasor = phasor * layer
        if normalize:
            denom = new_phasor.abs() ** 2
            denom = torch.sum(denom, dim=(1, 2), keepdim=True) ** 0.5
        else:
            denom = 1.
        return new_phasor / denom

    def forward_fpm(self, phasor, layer, oversample=1):
        npixels_in = self.npixels
        phasor = self.propagate(phasor, pad=oversample)
        new_phasor = phasor * layer
        new_phasor = torch.fft.fft2(torch.fft.fftshift(new_phasor, dim=[-2, -1]))
        new_phasor = crop_to(new_phasor, npixels_in)

        return new_phasor

    def forward_wfe(self, phasor, layer, wlen):
        wfe = torch.exp(1j * layer * 2 * np.pi / wlen)
        new_phasor = phasor * wfe
        return new_phasor


class BroadbandWavefront(nn.Module):
    def __init__(self, npixels: int, diameter: float, wavelength: list, peak_flux: float, angles = None, DEVICE='cuda'):
        super().__init__()
        self.wavelengths = nn.Parameter(torch.tensor(wavelength), requires_grad=False).to(DEVICE)
        self.pixel_scale = nn.Parameter(torch.from_numpy(np.asarray(diameter / npixels, float)), requires_grad=False)
        self.wavenumbers = 2 * np.pi / self.wavelengths
        self.npixels = npixels
        self.diameter = diameter
        self.peak_flux = nn.Parameter(peak_flux, requires_grad=True)
        self.coordinates = nn.Parameter(pixel_coords(self.npixels, self.diameter), requires_grad=False)
        if angles is None:
            angles = torch.zeros(2)
        self.angles = nn.Parameter(angles)
        self.reset()

    def reset(self):
        if hasattr(self, 'amplitude'):
            self.amplitude.data = torch.ones_like(self.amplitude.data) / self.npixels**1
            self.phase.data = torch.zeros_like(self.phase.data)
        else:
            self.amplitude = nn.Parameter(torch.ones((1, self.npixels, self.npixels), dtype=torch.float64) / self.npixels**1)
            self.phase = nn.Parameter(torch.zeros((1, self.npixels, self.npixels), dtype=torch.float64))

    def get_phasors(self, angles_offset=None):
        opd = self.get_tilts_opd(angles_offset)
        return self.amplitude * torch.exp(1j * (self.phase + opd))

    def get_tilts_opd(self, angles_offset=None):
        if angles_offset is not None:
            opd = -((self.angles + angles_offset)[:, None, None] * self.coordinates).sum(0)
        else:
            opd = -(self.angles[:, None, None] * self.coordinates).sum(0)
        opd = opd[None] * self.wavenumbers.unsqueeze(1).unsqueeze(2) 
        
        return opd

    def tilt(self, angles):
        """
        Tilts the wavefront by the (x, y) angles.

        Parameters
        ----------
        angles : Array, radians
            The (x, y) angles by which to tilt the wavefront.

        Returns
        -------
        wavefront : Wavefront
            The tilted wavefront.
        """
        coords = self.coordinates
        opd = -(angles[:, None, None] * coords).sum(0)
        opd = opd[None]
        return self.add_opd(opd)

    def add_opd(self, opd):
        self.phase.data = self.phase.data + self.wavenumbers * opd

    def propagate(self, phasor = None, pad: int = 2):
        npixels = self.npixels

        if pad > 1:
            _npixels = (npixels * (pad - 1)) // 2
            phasor = torch.nn.functional.pad(phasor, (_npixels, ) * 4)

        phasor = torch.fft.fftshift(torch.fft.ifft2(phasor), dim=[-2, -1])
        return phasor

    def forward(self, phasor, layer, normalize=False):
        new_phasor = phasor * layer
        if normalize:
            denom = new_phasor.abs() ** 2
            denom = torch.sum(denom, dim=(-2, -1), keepdim=True) ** 0.5

        else:
            denom = 1.
        return new_phasor / denom

    def forward_fpm(self, phasors, layer, oversample=1):
        npixels_in = self.npixels
        phasors = self.propagate(phasors, pad=oversample) # up to here it's fine!
        new_phasor = phasors * layer
        new_phasor = torch.fft.fft2(torch.fft.fftshift(new_phasor, dim=[-2, -1]))
        new_phasor = crop_to(new_phasor, npixels_in)

        return new_phasor

    def forward_wfes(self, phasors, layer, wlens):
        wfe = torch.exp(1j * layer.unsqueeze(0) * 2 * np.pi / wlens.unsqueeze(1).unsqueeze(2)) #OPD改变相位，改变相位会影响后续干涉，从而改变最终PSF
        new_phasor = phasors * wfe
        return new_phasor


def rotate_complex_pupil(field, angle_deg):
    """Rotate a complex pupil with differentiable PyTorch bilinear sampling.

    Use POPPY's optical-coordinate convention: scipy.ndimage.rotate(-angle).
    Array rows and optical y coordinates have different signs. This is a frame
    operation; the interpolation differs from POPPY's cubic B-spline rotation.
    """
    if not angle_deg:
        return field
    h, w = field.shape[-2:]
    if h != w:
        raise ValueError('The MIRI pupil grid must be square.')
    theta = math.radians(-angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    affine = field.real.new_tensor([[c, -s, 0.0], [s, c, 0.0]])[None]
    batch = field.reshape(-1, h, w)
    channels = torch.stack([batch.real, batch.imag], dim=1)
    grid = F.affine_grid(affine.expand(channels.shape[0], -1, -1), channels.shape, align_corners=True)
    rotated = F.grid_sample(channels, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
    return torch.complex(rotated[:, 0], rotated[:, 1]).reshape(field.shape)

class PointPropagate(nn.Module):
    def __init__(self, aperture, lyot, fpm, nircam_opd, args,oversample=None, use_ptt = None,OTE_wfe_basis=None,second_delta_wfe=None, num_det_px = 80, instrument_settings=None):
        super().__init__()
        self.aperture = aperture
        self.lyot = lyot
        self.fpm = fpm
        self.nircam_opd = nircam_opd
        self.num_det_px = num_det_px
        # MIRI extension: optical inputs/settings only; no STPSF propagation call.
        self.instrument_settings = dict(instrument_settings or {})
        self.record_intermediates = False
        self.intermediates = {}
        self.last_oversampled = None
        self.register_buffer('pre_fpm_alignment', self.instrument_settings.get('pre_fpm_alignment'))
        self.register_buffer('post_fpm_alignment', self.instrument_settings.get('post_fpm_alignment'))
        self.register_buffer('internal_amplitude', self.instrument_settings.get('internal_amplitude'))
        if oversample is None:
            oversample = 1
        self.oversample = oversample

        self.lyot_shifts = ShiftModule(lyot.shape[-2], lyot.shape[-1])
        self.fpm_shifts = ShiftModule(fpm.shape[-2], fpm.shape[-1])
        
        self.nircam_offsets = GridOffsetModule(nircam_opd.shape[-2], nircam_opd.shape[-1])

        self.flux_correction = FluxOffsetModule()

        self.detector_flat_field = FlatFieldingModule(num_det_px,num_det_px)

        if self.oversample!=1:
            kernel_sigma = 0.28 * self.oversample
            kernel_size = round(4.0 * kernel_sigma)

            self.charge_diffusion = LearnableGaussianBlur(kernel_size=kernel_size, init_sigma=kernel_sigma)
        else:
            self.charge_diffusion = LearnableGaussianBlur()
        if OTE_wfe_basis is None:
            self.wfe_offsets = OPDOffsetModule(nircam_opd.shape[-2], nircam_opd.shape[-1])
        else:
            self.wfe_offsets = OTE_wfe_basis
        self.second_wfe_offsets = second_delta_wfe
        self.angle_offsets = AngleOffsetModule()
        if self.instrument_settings.get('instrument') == 'MIRI':
            # No NIRCam empirical blur kernel is assigned to the MIRI detector.
            self.charge_diffusion = nn.Identity()

        (npixels, wavelengths, true_pixel_scale, psf_npix, psf_pixel_scale, focal_length, shift, pixel, inverse) = args
        xmats, ymats, mults = [], [], []
        for i in range(len(wavelengths)):
            args = (npixels, wavelengths[i].item(), true_pixel_scale, psf_npix*self.oversample, psf_pixel_scale/self.oversample, focal_length, shift, pixel, inverse)
            x_mat, y_mat, mult = partial_MFT(*args)
            xmats.append(x_mat); ymats.append(y_mat); mults.append(torch.tensor(mult, dtype=torch.float64))
        self.x_mat = nn.Parameter(torch.stack(xmats), requires_grad=False)
        self.y_mat = nn.Parameter(torch.stack(ymats), requires_grad=False)
        self.mult = nn.Parameter(torch.stack(mults), requires_grad=False)

    # making changes here
    def forward(self, broadbandwavefront, wfe, wl_weights,wavelengths):
        output = None
        #1.调整入口opd，生成带位置偏移的入射光场
        wfe_ = self.wfe_offsets(wfe) #初始pre-mask OPD加上学到的修正
        if self.second_wfe_offsets is not None:
            wfe_ = self.second_wfe_offsets(wfe_)

        phasors = broadbandwavefront.get_phasors(self.angle_offsets()) #当前恒星位置修正
        phasors = broadbandwavefront.forward_wfes(phasors, wfe_, broadbandwavefront.wavelengths) #复数光场，包含振幅和相位

        #2.经过入口瞳、焦面掩膜与lyot stop
        phasors_ap = broadbandwavefront.forward(phasors, self.aperture, normalize=True)
        aligned = phasors_ap if self.pre_fpm_alignment is None else phasors_ap * self.pre_fpm_alignment
        # Original FLIP FFT -> focal mask -> inverse FFT -> native pupil crop.
        phasors_fpm = broadbandwavefront.forward_fpm(aligned, self.fpm,oversample=self.oversample)
        if self.post_fpm_alignment is not None:
            phasors_fpm = phasors_fpm * self.post_fpm_alignment

        # The optical MIRI test uses a fixed stop. Original ShiftModule is retained
        # for the original NIRCam default, not silently resampled at zero shift here.
        stop = self.lyot if self.instrument_settings.get('fixed_lyot', False) else self.lyot_shifts(self.lyot)
        phasors_lyot = broadbandwavefront.forward(phasors_fpm, stop)
        rotation_deg = float(self.instrument_settings.get('rotation_deg', 0.0))
        if rotation_deg:
            phasors_lyot = rotate_complex_pupil(phasors_lyot, rotation_deg)
        if self.internal_amplitude is not None:
            phasors_lyot = phasors_lyot * self.internal_amplitude
        #3.加入内部opd，再传播到探测器
        phasors_nircam_opd = broadbandwavefront.forward_wfes(phasors_lyot, self.nircam_offsets(self.nircam_opd), broadbandwavefront.wavelengths)
        if self.record_intermediates:
            self.intermediates = {
                'entrance_pupil': phasors_ap,
                'after_fqpm': phasors_fpm,
                'after_lyot_rotation': phasors_lyot,
                'after_internal_opd': phasors_nircam_opd,
            }
        phasor = (self.y_mat.transpose(-2, -1) @ phasors_nircam_opd) @ self.x_mat

        phasor *= self.mult.view(1, 1, -1, 1, 1)
        w = (broadbandwavefront.peak_flux) ** 0.5
        #4.光场转换为强度，再加入波长和探测器处理
        out = (torch.abs(phasor) * w) ** 2

        output = out * wl_weights.view(1, 1, -1, 1, 1)

        output = self.charge_diffusion(output)
        if self.instrument_settings.get('instrument') == 'MIRI' or self.record_intermediates:
            self.last_oversampled = output.sum(dim=2).squeeze(0).squeeze(0)

        if self.oversample != 1:
            output = torch.sum(torch.reshape(output, (1,len(wl_weights),self.num_det_px,self.oversample,self.num_det_px,self.oversample)), (1,3,5))



        output = self.flux_correction(output)
        if not self.instrument_settings.get('disable_nircam_shift', False):
            output = shift_image_subpixel(output)

        output = self.detector_flat_field(output)

        return output

    def forward_val(self, wavefront):
        phasor = wavefront.get_phasor()
        phasor = wavefront.forward(phasor, self.aperture)
        phasor = (self.y_mat.T @ phasor) @ self.x_mat
        phasor *= self.mult
        w = wavefront.peak_flux ** 0.5
        out = (torch.abs(phasor) * w) ** 2

        return out
