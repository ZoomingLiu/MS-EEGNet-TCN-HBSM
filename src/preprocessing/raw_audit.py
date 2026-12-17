"""Read-only CHB-MIT inventory and EDF structure/checksum audit.

This is an acquisition check, not an EEG quality or predictive-performance claim.
The SHA256 manifest is local: matching it does not independently authenticate it.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def edf_header(path):
    """Read fixed EDF fields without loading samples or patient identifiers."""
    path = Path(path)
    with path.open('rb') as handle:
        fixed = handle.read(256)
        if len(fixed) != 256 or fixed[:8].strip() != b'0':
            raise ValueError('Not a complete EDF fixed header')
        header_bytes = int(fixed[184:192])
        records = int(fixed[236:244])
        record_seconds = float(fixed[244:252])
        channels = int(fixed[252:256])
        if channels <= 0 or records <= 0 or record_seconds <= 0 or header_bytes != 256 * (channels + 1):
            raise ValueError('Unsupported/invalid EDF dimensions or unknown record count')
        fields = handle.read(header_bytes - 256)
        if len(fields) != header_bytes - 256:
            raise ValueError('Truncated EDF channel header')
    offset, values = 0, {}
    for name, width in [('labels', 16), ('transducer', 80), ('units', 8), ('physical_min', 8),
                        ('physical_max', 8), ('digital_min', 8), ('digital_max', 8),
                        ('prefilter', 80), ('samples_per_record', 8), ('reserved', 32)]:
        values[name] = [fields[offset + i * width:offset + (i + 1) * width].decode('latin1').strip()
                        for i in range(channels)]
        offset += channels * width
    samples = list(map(int, values['samples_per_record']))
    if min(samples) <= 0:
        raise ValueError('Nonpositive samples per data record')
    expected_bytes = header_bytes + records * sum(samples) * 2
    day, month, year = map(int, fixed[168:176].decode('ascii').split('.'))
    hour, minute, second = map(int, fixed[176:184].decode('ascii').split('.'))
    # EDF's 1985-2084 date convention; dates are deidentified, not real calendar dates.
    year += 1900 if year >= 85 else 2000
    start = datetime(year, month, day, hour, minute, second)
    return dict(header_bytes=header_bytes, data_records=records, duration_sec=records * record_seconds,
                labels=values['labels'], units=values['units'], sample_rates=[n / record_seconds for n in samples],
                samples_per_channel=[n * records for n in samples], start_iso=start.isoformat(),
                actual_bytes=path.stat().st_size, expected_bytes=expected_bytes,
                size_matches=path.stat().st_size == expected_bytes)


def parse_summary(path):
    """Strict per-record seizure/time parsing; never substitute missing labels with zero."""
    text = Path(path).read_text(encoding='utf-8-sig')
    records = {}
    for block in re.split(r'File Name:\s*', text)[1:]:
        name = block.splitlines()[0].strip()
        if name in records:
            raise ValueError(f'Duplicate summary record: {name}')
        count = re.search(r'Number of Seizures in File:\s*(\d+)', block)
        start = re.search(r'File Start Time:\s*(\d+:\d+:\d+)', block)
        end = re.search(r'File End Time:\s*(\d+:\d+:\d+)', block)
        onsets = re.findall(r'Seizure(?:\s+\d+)? Start Time:\s*([\d.]+)\s*seconds', block)
        offsets = re.findall(r'Seizure(?:\s+\d+)? End Time:\s*([\d.]+)\s*seconds', block)
        if not count or not start or not end or len(onsets) != int(count[1]) or len(offsets) != int(count[1]):
            raise ValueError(f'Incomplete summary annotation: {name}')
        events = [(float(a), float(b)) for a, b in zip(onsets, offsets)]
        if any(not 0 <= a < b for a, b in events):
            raise ValueError(f'Invalid seizure interval: {name}')
        records[name] = dict(start_clock=start[1], end_clock=end[1], events=events)
    if not records:
        raise ValueError('No annotated records in summary')
    return records


def audit(root, verify_hashes=True):
    root = Path(root).resolve()
    expected = {line.strip() for line in (root / 'RECORDS').read_text().splitlines() if line.strip()}
    hashes = {}
    for line in (root / 'SHA256SUMS.txt').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*').removeprefix('./')
        if not re.fullmatch(r'[0-9a-fA-F]{64}', digest) or (root / name).resolve().is_relative_to(root) is False:
            raise ValueError('Unsafe/invalid checksum manifest entry')
        hashes[name] = digest.lower()
    present = {p.relative_to(root).as_posix() for p in root.glob('chb*/*.edf')}
    headers, errors, mismatch, verified, unchecked, changed = {}, {}, [], [], [], []
    files = sorted(name for name in hashes if (root / name).is_file())
    for n, name in enumerate(files, 1):
        path = root / name
        before = path.stat()
        if name.endswith('.edf'):
            try:
                headers[name] = edf_header(path)
            except (ValueError, OSError, UnicodeError) as exc:
                errors[name] = str(exc)
        if verify_hashes:
            actual = sha256(path)
            (verified if actual == hashes[name] else mismatch).append(name)
        else:
            unchecked.append(name)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            changed.append(name)
        if n % 50 == 0:
            print(f'Audit: {n}/{len(files)} files checked', flush=True)
    seizure_records = {line.strip() for line in (root / 'RECORDS-WITH-SEIZURES').read_text().splitlines()
                       if line.strip()}
    expected_edf = {name for name in expected if name.endswith('.edf')}
    manifest_edf = {name for name in hashes if name.endswith('.edf')}
    result = dict(checked_at=datetime.now(timezone.utc).isoformat(), root=str(root),
                  expected_edf_count=len(expected_edf), manifest_edf_count=len(manifest_edf),
                  present_edf_count=len(present), present_edf_bytes=sum((root / n).stat().st_size for n in present),
                  missing_edf=sorted(expected_edf - present), unexpected_edf=sorted(present - expected_edf),
                  records_without_manifest_entry=sorted(expected_edf - manifest_edf),
                  missing_seizure_edf=sorted(seizure_records - present),
                  present_by_case=dict(sorted(Counter(n.split('/')[0] for n in present).items())),
                  missing_by_case=dict(sorted(Counter(n.split('/')[0] for n in expected_edf - present).items())),
                  missing_manifest_files=sorted(set(hashes) - {n for n in hashes if (root / n).is_file()}),
                  sha256_verified=verified, sha256_mismatch=mismatch, sha256_unchecked=unchecked,
                  changed_during_audit=changed, edf_header_errors=errors,
                  edf_size_mismatches=[n for n, h in headers.items() if not h['size_matches']], headers=headers,
                  manifest_sha256=sha256(root / 'SHA256SUMS.txt'))
    result['complete_against_local_manifests'] = not any(result[k] for k in (
        'missing_edf', 'unexpected_edf', 'missing_manifest_files', 'sha256_mismatch', 'sha256_unchecked',
        'changed_during_audit', 'edf_header_errors', 'edf_size_mismatches', 'records_without_manifest_entry'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--skip-hashes', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite: {output}')
    result = audit(args.root, not args.skip_hashes)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('expected_edf_count', 'manifest_edf_count', 'present_edf_count',
                     'complete_against_local_manifests', 'sha256_mismatch', 'edf_size_mismatches')}))
    print(f'Missing EDF: {len(result["missing_edf"])}; missing seizure EDF: {len(result["missing_seizure_edf"])}')


if __name__ == '__main__':
    main()
