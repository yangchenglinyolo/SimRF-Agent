"""Read the identified short_smooth A geometry release, independently of solver jobs."""
import hashlib
import json
import os
from pathlib import Path
import re

from . import builder


_RELEASE = 'short_smooth_20261115_v1'
_MANIFEST_SHA = 'feca5c46b4272a0f05b9ae53ed64d3cdb2c75e9b1e6e83a63deadc4039abc9f2'
_NAME = re.compile(r'(?<![a-z0-9])a[_ -]+short(?![a-z0-9])|(?:短版\s*A|A\s*短版)', re.I)


def matches(text):
    # The project is commonly referred to in Chinese as “这个short” or “short阵列”.
    alias = re.search(r'(?:这个|那个)\s*short(?![a-z0-9_]|\s+[-a-z])|(?<![a-z0-9_-])short\s*(?:阵列|天线)', text, re.I)
    return bool(_NAME.search(text) or alias)


def diagnose(allow_archive):
    result = {'project': 'A_short', 'release': _RELEASE, 'electrical_verdict': None}
    if not allow_archive:
        return {**result, 'status': 'ARCHIVE_RESTRICTED'}
    root = Path(os.environ.get('RF_ASHORT_ARCHIVE') or builder.ROOT.parent.parent / 'com' / 'srf' / _RELEASE)
    manifest = root / 'manifest.json'
    model = root / 'A' / 'A_short.aedt'
    try:
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != _MANIFEST_SHA:
            return {**result, 'status': 'ARCHIVE_MISMATCH'}
        metadata = json.loads(raw)
        geometry = metadata['models']['A']
        with model.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != geometry['sha256']:
            return {**result, 'status': 'ARCHIVE_MISMATCH'}
    except OSError:
        return {**result, 'status': 'ARCHIVE_UNAVAILABLE'}
    scan = root.parent / 'A_stub_scan_20261115' / 'A_stub_scan.aedt'
    if scan.is_file():
        try:
            with scan.open('rb') as stream:
                scan_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        except OSError:
            scan_sha = None
        if scan_sha == '51ef965e75b4f4a28bed4c37d0cfa0271b69580bbff97993e2eb7f858929b10e':
            result['matching_study'] = {
                'project': str(scan), 'sha256': scan_sha, 'parameter': 'P_STUB_L',
                'nominal_mm': 10, 'geometry_checked_mm': [8 + n * 0.5 for n in range(9)],
                'metric': 'max over the four diagonal S-parameters in dB at 3.4 GHz; minimize',
            }
    return {**result, 'status': 'GEOMETRY_ONLY', 'baseline_status': 'NO_SAME_RELEASE_BASELINE',
            'geometry': {'model': str(model), 'sha256': digest, 'native_parameters': metadata['native_parameters'],
                         'external_port_xy_mm': geometry['external_port_xy_mm']}, 'manifest': str(manifest),
            'touchstone': metadata['touchstone']}


def reply(report):
    if report['status'] == 'GEOMETRY_ONLY':
        return '已核对 A_short 同版阵列模型和归档几何。该版无已归档的同版 S4P 电性能基线；tree0 的五端口结果不能用于判定阵列性能。'
    return {'ARCHIVE_MISMATCH': 'A_short 归档指纹不匹配，无法确认当前几何或基线。',
            'ARCHIVE_UNAVAILABLE': 'A_short 指定归档不可读，当前几何或基线未核实。',
            'ARCHIVE_RESTRICTED': '当前读取范围不包含 A_short 项目归档。'}[report['status']]
