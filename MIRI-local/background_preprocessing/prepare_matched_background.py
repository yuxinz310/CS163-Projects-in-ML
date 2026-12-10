"""Fresh, single-pass Stage2 calibration with exposure-matched backgrounds.

No operation here subtracts from a calints or supplied COADDALL array.
Run with --audit-only on CPU, or --prepare on CPU before GPU fitting.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'processed_outputs/F1140C'
CACHE = DATA / 'mast_rateints'
DOWNLOAD = 'https://mast.stsci.edu/api/v0.1/Download/file'
FILTER = 'F1140C'
CONTEXT = 'jwst_1584.pmap'
TARGET = 'jw01386004001_04101_00001_mirimage_rateints.fits'
REFERENCE = 'jw01386006001_04101_00001_mirimage_rateints.fits'
BG028 = [f'jw01386028001_0{v}101_00001_mirimage_rateints.fits' for v in (2, 3)]
BG029 = [f'jw01386029001_0{v}101_00001_mirimage_rateints.fits' for v in (2, 3)]
ROLES = {'target': (TARGET, BG028), 'reference': (REFERENCE, BG029)}
ASN_NAMES = {'target': 'jw01386-c1016_20261023t161042_image2_00004_asn.json',
             'reference': 'jw01386-o006_20261023t161042_image2_00009_asn.json'}
MATCH_KEYS = ('INSTRUME', 'FILTER', 'SUBARRAY', 'READPATT', 'NGROUPS',
              'SUBSTRT1', 'SUBSTRT2', 'SUBSIZE1', 'SUBSIZE2')
HEADER_KEYS = MATCH_KEYS + ('EFFINTTM', 'NINTS', 'BKGDTARG', 'CAL_VER', 'CRDS_CTX',
                             'S_BKDSUB', 'S_FLAT', 'S_PHOTOM', 'DATE-OBS', 'TIME-OBS')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def mast_url(name):
    return DOWNLOAD + '?' + urlencode({'uri': 'mast:JWST/product/' + name})


def fetch(url, path):
    path = Path(path)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.part')
    print('Downloading:', path.name, flush=True)
    try:
        with urlopen(url, timeout=180) as response, temp.open('wb') as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def remote_header(name):
    """Read just the primary header; close the HTTP stream before image data."""
    with urlopen(mast_url(name), timeout=90) as response:
        blocks = []
        for _ in range(128):
            block = response.read(2880)
            if len(block) != 2880:
                raise ValueError('Incomplete FITS primary header: ' + name)
            blocks.append(block)
            if any(block[i:i+8] == b'END     ' for i in range(0, 2880, 80)):
                return fits.Header.fromstring(b''.join(blocks).decode('ascii'), sep='')
    raise ValueError('No FITS END card: ' + name)


def validate_rate_header(h, name, background):
    if not name.endswith('_rateints.fits'):
        raise ValueError('Only rateints are allowed as Stage2 input')
    if h.get('FILTER') != FILTER or bool(h.get('BKGDTARG', False)) != background:
        raise ValueError('Wrong filter/background role: ' + name)
    for key in ('S_BKDSUB', 'S_FLAT', 'S_PHOTOM'):
        if h.get(key) == 'COMPLETE':
            raise ValueError(f'{name}: {key} already COMPLETE; refusing repeated processing')
    if h.get('CAL_VER') != '3.0.0' or h.get('CRDS_CTX') != CONTEXT:
        raise ValueError('Archive calibration version changed; inspect before proceeding: ' + name)
    if (h.get('SUBSIZE2'), h.get('SUBSIZE1')) != (224, 288):
        raise ValueError('Unexpected subarray geometry: ' + name)


def validate_match(source, background):
    for key in MATCH_KEYS:
        if source.get(key) is None or source[key] != background.get(key):
            raise ValueError(f'Exposure mismatch {key}: {source.get(key)} / {background.get(key)}')
    if source.get('EFFINTTM') is None or not np.isclose(
            source['EFFINTTM'], background.get('EFFINTTM', -1), rtol=0, atol=1e-6):
        raise ValueError('Effective integration times differ')


def audit(local=False):
    from jwst.associations.asn_from_list import asn_from_list
    from jwst.associations.lib.rules_level2_base import DMSLevel2bBase
    headers = {}
    for name in (TARGET, REFERENCE, *BG028, *BG029):
        h = fits.getheader(CACHE / name) if local else remote_header(name)
        validate_rate_header(h, name, name not in (TARGET, REFERENCE))
        headers[name] = h
        print(name, 'NGROUPS=', h['NGROUPS'], 'EFFINTTM=', h['EFFINTTM'], flush=True)
    templates = {}
    for role, (source, backgrounds) in ROLES.items():
        for background in backgrounds:
            validate_match(headers[source], headers[background])
        templates[role] = json.loads(asn_from_list([source], rule=DMSLevel2bBase).dump()[1])
    record = {'filter': FILTER,
              'selected': {r: {'source': v[0], 'backgrounds': v[1]} for r,v in ROLES.items()},
              'headers': {n: {k: h.get(k) for k in HEADER_KEYS} for n,h in headers.items()},
              'interpretation': 'Experimental selection based on matching exposure metadata, not a claim that the official combined association was erroneous.'}
    write_json(DATA / 'audit/matching_audit.json', record)
    return templates, record



def coadd_calints(path, source):
    """Exclude source integration1; mean finite, usable pixels without interpolation."""
    with fits.open(path, memmap=False) as h:
        if h[0].header.get('S_BKDSUB') != 'COMPLETE':
            raise ValueError('Stage2 did not subtract the selected backgrounds')
        for step in ('S_FLAT', 'S_PHOTOM'):
            if h[0].header.get(step) != 'COMPLETE':
                raise ValueError('Incomplete calibration: ' + step)
        if str(h['SCI'].header.get('BUNIT', '')).lower().replace(' ', '') != 'mjy/sr':
            raise ValueError('Training input must be MJy/sr')
        cube = np.asarray(h['SCI'].data, dtype=np.float64)[1:]
        err = np.asarray(h['ERR'].data, dtype=np.float64)[1:]
        dq = np.asarray(h['DQ'].data, dtype=np.uint32)
        dq = dq[1:] if dq.ndim == 3 else dq
        good = np.isfinite(cube) & np.isfinite(err) & (err > 0) & ((dq & 3) == 0)
        if cube.ndim != 3 or cube.shape[0] < 2 or cube.shape[1:] != (224, 288):
            raise ValueError('Unexpected calibrated source shape')
        count = good.sum(axis=0)
        image = np.divide(np.where(good, cube, 0).sum(axis=0), count,
                          out=np.zeros(cube.shape[1:]), where=count > 0)
        # Propagate the ERR values delivered by Stage2, assuming independent integrations.
        # This is not a model for correlated background-subtraction uncertainty.
        noise = np.divide(np.sqrt(np.where(good, err**2, 0).sum(axis=0)), count,
                          out=np.ones(cube.shape[1:]), where=count > 0)
        valid = (count > 0) & (noise > 0) & np.isfinite(noise)
    return dict(image=image, noise=noise, valid_mask=valid, count=count,
                source_fits=np.array(source.replace('_rateints.fits', '_calints.fits')),
                unit=np.array('MJy/sr'))


def verify_prepared(data_dir=DATA):
    data_dir = Path(data_dir)
    p = data_dir / 'matched_inputs/preparation_manifest.json'
    if not p.is_file():
        raise FileNotFoundError('Run python matched_background.py --prepare before training')
    record = json.loads(p.read_text())
    if record['jwst_version'] != '3.0.0' or record['crds_context'] != CONTEXT:
        raise ValueError('Prepared calibration version differs')
    for role, (source, backgrounds) in ROLES.items():
        r = record['roles'][role]
        if r['source'] != source or r['backgrounds'] != backgrounds or r['subtraction_passes'] != 1:
            raise ValueError('Prepared background selection differs from this experiment')
    for name, digest in record['artifacts_sha256'].items():
        if sha(data_dir / name) != digest:
            raise ValueError('Prepared input changed: ' + name)
    return record


def prepare():
    if (DATA / 'matched_inputs/preparation_manifest.json').is_file():
        verify_prepared()
        print('Verified prepared inputs; no second subtraction performed.')
        return
    os.environ['CRDS_CONTEXT'] = CONTEXT
    os.environ.setdefault('CRDS_SERVER_URL', 'https://jwst-crds.stsci.edu')
    os.environ.setdefault('CRDS_PATH', str(ROOT / 'crds_cache'))
    import jwst
    if jwst.__version__ != '3.0.0':
        raise ValueError('Use preparation environment with jwst==3.0.0')
    from jwst.pipeline import Image2Pipeline
    for name in (TARGET, REFERENCE, *BG028, *BG029):
        p = fetch(mast_url(name), CACHE / name)
        with fits.open(p, memmap=False) as h:
            validate_rate_header(h[0].header, name, name not in (TARGET, REFERENCE))
            if str(h['SCI'].header.get('BUNIT', '')).lower().replace(' ', '') != 'dn/s':
                raise ValueError('Stage2 input must be DN/s: ' + name)
    templates, audit_record = audit(local=True)
    results = {}; artifacts = {}
    for role, (source, backgrounds) in ROLES.items():
        folder = DATA / 'stage2_matched' / role
        folder.mkdir(parents=True, exist_ok=True)
        asn = copy.deepcopy(templates[role])
        asn['products'] = [{'name': source.removesuffix('_rateints.fits'), 'members':
            [{'expname': str((CACHE / source).resolve()), 'exptype': 'science'}] +
            [{'expname': str((CACHE / b).resolve()), 'exptype': 'background'} for b in backgrounds]}]
        asn_path = folder / 'association.json'
        expected_asn = json.loads(asn_path.read_text()) if asn_path.exists() else None
        if expected_asn is not None and expected_asn != asn:
            raise ValueError('Existing Stage2 association changed; choose a fresh package folder')
        write_json(asn_path, asn)
        out = folder / source.replace('_rateints.fits', '_calints.fits')
        if not out.is_file():
            print('STAGE2:', role, 'ONE subtraction using', backgrounds, flush=True)
            models = Image2Pipeline.call(str(asn_path), output_dir=str(folder), save_results=True,
                steps={'bkg_subtract': {'skip': False, 'sigma': 3., 'maxiters': None,
                                       'save_combined_background': True},
                       'assign_wcs': {'skip': False}, 'flat_field': {'skip': False},
                       'photom': {'skip': False}, 'resample': {'skip': True}})
            for model in models:
                model.close()
        if not out.is_file():
            raise FileNotFoundError('Missing Stage2 output: ' + str(out))
        arrays = coadd_calints(out, source)
        inputs = DATA / 'matched_inputs';inputs.mkdir(exist_ok=True)
        npz = inputs / (role + '.npz')
        with npz.with_suffix('.part').open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        npz.with_suffix('.part').replace(npz)
        dest = DATA / 'matched_calints' / out.name
        dest.parent.mkdir(exist_ok=True)
        import shutil
        if dest.exists() and sha(dest) != sha(out):
            raise ValueError('Existing matched calints differ')
        if not dest.exists():
            shutil.copy2(out, dest)
        results[role] = {'source': source, 'backgrounds': backgrounds, 'subtraction_passes': 1,
                         'source_integrations_used': int(fits.getheader(out)['NINTS']) - 1,
                         'calints_sha256': sha(out),
                         'raw_input_sha256': {n: sha(CACHE / n) for n in [source, *backgrounds]}}
        for path in (npz, dest, asn_path):
            artifacts[str(path.relative_to(DATA))] = sha(path)
    write_json(DATA / 'matched_inputs/preparation_manifest.json', {
        'jwst_version': jwst.__version__, 'crds_context': CONTEXT, 'roles': results,
        'artifacts_sha256': artifacts, 'audit': audit_record,
        'coadd_method': 'Source integration1 excluded after Stage2; valid-pixel arithmetic mean; no filling',
        'noise_method': 'Stage2 ERR propagated as sqrt(sum ERR^2)/count; correlated uncertainty not included',
        'extra_preprocessing': 'none; no row/column/slanted correction or lowpass'})
    verify_prepared()
    print('PREPARATION PASSED:', FILTER, 'one subtraction per source; see preparation_manifest.json')


def configure(filter_name, output):
    global FILTER, DATA, CACHE, TARGET, REFERENCE, BG028, BG029, ROLES
    FILTER = filter_name
    DATA = Path(output).resolve() / filter_name
    CACHE = DATA / 'mast_rateints'
    ids = (4, 6, 28, 29) if FILTER == 'F1140C' else (9, 7, 30, 31)
    def source(obs):
        return f'jw01386{obs:03d}001_04101_00001_mirimage_rateints.fits'
    def backgrounds(obs):
        return [f'jw01386{obs:03d}001_0{v}101_00001_mirimage_rateints.fits' for v in (2,3)]
    TARGET, REFERENCE = source(ids[0]), source(ids[1])
    BG028, BG029 = backgrounds(ids[2]), backgrounds(ids[3])
    ROLES = {'target': (TARGET, BG028), 'reference': (REFERENCE, BG029)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--filter', required=True, choices=['F1140C','F1550C'])
    p.add_argument('--output-root', type=Path, default=ROOT/'processed_outputs')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--audit-only', action='store_true')
    group.add_argument('--prepare', action='store_true')
    args = p.parse_args()
    configure(args.filter,args.output_root)
    if args.audit_only:
        audit()
    else:
        prepare()


if __name__ == '__main__':
    main()
