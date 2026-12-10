"""Fetch the public CC0 Booth 0.0.4 source and verify every archived file.

This downloads code only (about 0.8 MB uncompressed), never participant data.
No downloaded code is executed. Existing different files are never replaced.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'a26b91d6a212a49d78affc2e58253924097d8768'
URL = f'https://codeload.github.com/LMBooth/Arithmetic_Workload_Estimation/zip/{COMMIT}'
REFERENCE = ROOT / 'reference_code/Arithmetic_Workload_Estimation-0.0.4/LMBooth-Arithmetic_Workload_Estimation-a26b91d'
VENDOR = ROOT / 'src/vendor/booth_004'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Verify existing local copies without network or writes')
    args = parser.parse_args()
    expected = json.loads((ROOT / 'provenance/booth_004_files.json').read_text())
    payload = {}
    if not args.check_only:
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        prefix = 'Arithmetic_Workload_Estimation-' + COMMIT + '/'
        for name, digest in expected.items():
            content = archive.read(prefix + name)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError('Upstream checksum mismatch: ' + name)
            payload[name] = content
    for directory in (REFERENCE, VENDOR):
        for name, digest in expected.items():
            destination = (directory / name).resolve()
            if not destination.is_relative_to(directory.resolve()):
                raise ValueError('Unsafe reference path')
            if destination.exists():
                if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                    raise ValueError('Existing source differs; no replacement: ' + name)
            elif args.check_only:
                raise FileNotFoundError(destination)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload[name])
    print(json.dumps({'status': 'PASS', 'upstream_commit': COMMIT,
                      'files_per_copy': len(expected), 'raw_data_downloaded': False}))

if __name__ == '__main__':
    main()
