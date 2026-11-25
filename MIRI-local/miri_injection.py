"""Optional, reproducible artificial companion and its recovery diagnostics.

Positions are detector-pixel offsets from the registered coronagraph center.
Brightness is an observed smoothed peak, not intrinsic planet/star contrast.
"""
import json
import math

import numpy as np


def enabled(cfg):
    return bool(cfg.get("track_injected_planet", False) and cfg.get("inject_how_many_sigma_flux", 0) > 0)


def validate_injection(cfg):
    if type(cfg.get("track_injected_planet", False)) is not bool:
        raise ValueError("track_injected_planet must be a JSON boolean.")
    strength = cfg.get("inject_how_many_sigma_flux", 0)
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or strength < 0:
        raise ValueError("inject_how_many_sigma_flux must be finite and nonnegative.")
    if enabled(cfg):
        for name, default in (("inj_xpos", 17.), ("inj_ypos", 5.)):
            value = cfg.get(name, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        seed = cfg.get("injection_seed", 0)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("injection_seed must be an integer in [0, 2**32).")


def add_arguments(parser):
    parser.add_argument("--track-injected-planet", "--track_injected_planet", action="store_true", default=None,
                        help="Enable one artificial planet when its flux multiplier is positive.")
    parser.add_argument("--inject-how-many-sigma-flux", "--inject_how_many_sigma_flux", type=float,
                        help="Noise-derived observed peak multiplier; 0 disables injection (suggested: 30).")
    parser.add_argument("--inj-xpos", "--inj_xpos", type=float, help="Detector x offset from coronagraph center, pixels (default: 17).")
    parser.add_argument("--inj-ypos", "--inj_ypos", type=float, help="Detector y offset from coronagraph center, pixels (default: 5).")
    parser.add_argument("--injection-seed", type=int, help="Local injection noise seed (default: 0).")


def apply_arguments(cfg, args):
    for key in ("track_injected_planet", "inject_how_many_sigma_flux", "inj_xpos", "inj_ypos", "injection_seed"):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    validate_injection(cfg)
    return cfg


def detector_to_entrance(offset_pixels, pixel_scale, rotation_deg):
    """Undo the instrument rotation and telescope y inversion for source tilt."""
    x, y = np.asarray(offset_pixels, dtype=float) * pixel_scale
    angle = np.deg2rad(rotation_deg)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c*x + s*y, s*x - c*y])


def noise_peak(noise_map, valid, center, radius, multiplier, seed):
    from pyklip.klip import meas_contrast
    # A local generator leaves the fit's global random state unchanged.
    noise = np.random.RandomState(seed).normal(0, np.where(valid, noise_map, 0.))
    noise = np.where(valid, noise, np.nan)
    seps, limits = meas_contrast(noise, 0, noise.shape[0] // 2, 4., center=center, low_pass_filter=1)
    good = np.isfinite(limits) & (limits > 0)
    if not good.any() or not seps[good].min() <= radius <= seps[good].max():
        raise ValueError("Injection radius is outside the usable noise-limit curve.")
    base = float(np.interp(radius, seps[good], limits[good]) / 5.)
    return base * multiplier, base


def scale_template(template, desired_peak):
    from pyklip.klip import nan_gaussian_filter
    template = np.asarray(template, dtype=float)
    peak = float(np.nanmax(nan_gaussian_filter(template, 1)))
    if not np.isfinite(template).all() or not np.isfinite(peak) or peak <= 0 or not np.isfinite(desired_peak) or desired_peak <= 0:
        raise ValueError("Injection template and requested peak must be finite and positive.")
    return template * (desired_peak / peak)


def prepare_injection(model, observation, cfg):
    """Return an independent modified observation; disabled mode is a true no-op."""
    validate_injection(cfg)
    if not enabled(cfg):
        return observation, None
    import torch
    offset = np.array([cfg.get("inj_xpos", 17.), cfg.get("inj_ypos", 5.)], dtype=float)
    center = (model.settings["detector_pixels"] - 1) / 2 + model.registration_offset_xy_pixels.detach().cpu().numpy()
    position = center + offset
    valid = np.asarray(observation["valid_mask"], dtype=bool)
    rounded = np.rint(position).astype(int)
    if np.any(rounded - 5 < 0) or np.any(rounded + 5 >= np.array(valid.shape)[::-1]):
        raise ValueError("Injection and its SNR fitting box must lie inside the detector crop.")
    if not valid[rounded[1], rounded[0]]:
        raise ValueError("Injection center falls on a masked pixel.")
    seed = cfg.get("injection_seed", 0)
    amplitude, base = noise_peak(observation["noise"], valid, center, float(np.linalg.norm(offset)),
                                 cfg["inject_how_many_sigma_flux"], seed)
    entrance = detector_to_entrance(offset, model.settings["pixel_scale_arcsec"], model.poppy_rotation_deg)
    # Render using the initial physical model, restore pointing before any fit.
    with torch.no_grad():
        saved = model.source_offset_arcsec.detach().clone()
        try:
            model.source_offset_arcsec.copy_(torch.as_tensor(entrance, device=saved.device, dtype=saved.dtype))
            template = model().detach().cpu().numpy()
        finally:
            model.source_offset_arcsec.copy_(saved)
    injected = scale_template(template, amplitude)
    metadata = {"enabled": True, "offset_xy_pixels": offset.tolist(), "expected_xy": position.tolist(),
                "coronagraph_center_xy": center.tolist(), "entrance_offset_arcsec": entrance.tolist(),
                "separation_arcsec": float(np.linalg.norm(offset) * model.settings["pixel_scale_arcsec"]),
                "flux_multiplier": cfg["inject_how_many_sigma_flux"], "noise_base_peak": base,
                "input_smoothed_peak": amplitude, "seed": seed, "smoothing_sigma_pixels": 1.,
                "signal_radius_arcsec": .6, "annulus_half_width_arcsec": .5, "centroid_tolerance_pixels": 1.,
                "brightness_definition": "observed smoothed peak; no NIRCam transmission correction",
                "recovery_definition": "recovered/input Gaussian fitted peak; not integrated throughput",
                "renderer": "initial MIRI optical and detector model; one fixed template before fitting"}
    # Use the same fitted-peak estimator for numerator and denominator.
    from miri_results import measure_pyflip_snr
    try:
        result, _, _ = measure_pyflip_snr(injected, valid, position, center,
                                         model.settings["pixel_scale_arcsec"], signal_radius_arcsec=.6)
        metadata["input_fitted_peak"] = result["signal"] if result["signal"] > 0 else None
    except (ValueError, RuntimeError, FloatingPointError) as error:
        metadata["input_fitted_peak"] = None
        metadata["input_fit_error"] = str(error)
    updated = dict(observation)
    updated["original_image"] = observation["image"].copy()
    updated["injected_planet"] = injected
    updated["image"] = observation["image"] + injected
    return updated, metadata


def measure_injection(snapshot, metadata, pixel_scale):
    from miri_results import measure_pyflip_snr
    result, _, _ = measure_pyflip_snr(snapshot["residual"], snapshot["valid_mask"],
        metadata["expected_xy"], metadata["coronagraph_center_xy"], pixel_scale,
        signal_radius_arcsec=metadata["signal_radius_arcsec"],
        annulus_half_width_arcsec=metadata["annulus_half_width_arcsec"],
        smoothing_sigma_pixels=metadata["smoothing_sigma_pixels"],
        centroid_tolerance_pixels=metadata.get("centroid_tolerance_pixels", 1.))
    initial = metadata.get("input_fitted_peak")
    result["recovered_peak_fraction"] = result["signal"] / initial if initial else None
    return result


def write_analysis(run, manifest, paths, output):
    """Recompute injection reports from snapshots, including interrupted runs."""
    metadata = manifest.get("injection")
    if not metadata or not metadata.get("enabled"):
        return
    # Older manifests may predate the check; report the effective default.
    metadata = {"centroid_tolerance_pixels": 1., **metadata}
    from miri_results import DetectorDisplay, read_snapshot, add_injected_planet_arrow
    import matplotlib.pyplot as plt
    rows = []
    for path in paths:
        snapshot = read_snapshot(path)
        row = {"iteration": int(snapshot["iteration"]), "file": path.name,
               "before_target_fitting": path.stem == "target_initial"}
        try:
            row.update(measure_injection(snapshot, metadata, manifest["settings"]["pixel_scale_arcsec"]))
            json.dumps(row, allow_nan=False)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            row = {"iteration": int(snapshot["iteration"]), "file": path.name, "error": str(error),
                   "raw_pyflip_snr": None, "recovered_peak_fraction": None,
                   "centroid_consistent_snr": None, "centroid_consistent_with_prior": False}
        rows.append(row)
    report = {"injection": metadata, "measurements": rows, "last_saved_target": rows[-1] if rows else None,
              "caveat": "Recovery includes local residual background; this is not a paired independent-fit throughput measurement."}
    (output / "injected_snr_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, key, label in zip(axes, ("raw_pyflip_snr", "recovered_peak_fraction"),
                              ("Injected planet SNR", "Recovered / input fitted peak")):
        usable = [r for r in rows if r.get(key) is not None]
        ax.plot([r["iteration"] for r in usable], [r[key] for r in usable], ".-")
        ax.set(xlabel="Iteration", ylabel=label)
        ax.grid(alpha=.2)
    fig.savefig(output / "injected_diagnostics.png", dpi=180)
    plt.close(fig)
    if paths:
        snapshot = read_snapshot(paths[-1])
        display = DetectorDisplay(manifest)
        unit = manifest["observations"]["target"]["unit"]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
        for ax, key, title in zip(axes, ("injected_planet", "residual", "original_residual"),
                                 ("Added planet", "Residual with injection", "Original observation minus fitted model")):
            im = display.draw(ax, np.where(snapshot["valid_mask"], snapshot[key], np.nan),
                              **display.color_scale())
            add_injected_planet_arrow(ax, metadata["expected_xy"],
                                      label="Injection location" if key == "original_residual" else "Injected planet")
            ax.set(title=title, xlabel="Crop x pixel", ylabel="Crop y pixel")
            fig.colorbar(im, ax=ax, shrink=.7, label=unit)
        fig.savefig(output / "injected_summary.png", dpi=180)
        plt.close(fig)
