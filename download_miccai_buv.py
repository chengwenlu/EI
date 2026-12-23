"""Fetch and verify the original MICCAI 2022 BUV archive on A6000-2."""

import argparse
from datetime import datetime, timezone
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zlib import crc32


ROOT = Path('/mnt/nas/yizheng/ljj/EI/dataset/MICCAI-BUV')
NAME = 'Miccai 2022 BUV Dataset.7z'
VIEW_URL = 'https://drive.google.com/file/d/1LVXK34OJhC2LkqqyMmVFnXsXQavvZdeF/view'
DOWNLOAD_URL = 'https://drive.usercontent.google.com/download?id=1LVXK34OJhC2LkqqyMmVFnXsXQavvZdeF&export=download&confirm=t'
SIZE = 4206824798
SIGNATURE = bytes.fromhex('377abcaf271c')
CHUNK_SIZE = 1024 * 1024


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def open_range(start, end=None):
    byte_range = f'bytes={start}-' if end is None else f'bytes={start}-{end}'
    request = Request(DOWNLOAD_URL, headers={'Range': byte_range, 'Accept-Encoding': 'identity'})
    response = urlopen(request, timeout=25)
    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
    if (response.status != 206 or match is None or int(match[1]) != start or int(match[3]) != SIZE
            or (end is not None and int(match[2]) != end)):
        response.close()
        raise RuntimeError('The public download endpoint did not return the expected archive byte range.')
    return response


def verify_archive_header(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f'Archive size does not match the official file ({SIZE} bytes).')
    with path.open('rb') as handle:
        header = handle.read(32)
        start_crc, next_offset, next_size, next_crc = struct.unpack('<IQQI', header[8:])
        if header[:6] != SIGNATURE or start_crc != crc32(header[12:]):
            raise ValueError('The archive signature or start header checksum is invalid.')
        if next_size == 0 or 32 + next_offset + next_size != SIZE:
            raise ValueError('The archive end header does not match the expected file size.')
        handle.seek(32 + next_offset)
        checksum = 0
        remaining = next_size
        while remaining:
            block = handle.read(min(CHUNK_SIZE, remaining))
            if not block:
                raise EOFError('The archive ended inside its end header.')
            checksum = crc32(block, checksum)
            remaining -= len(block)
        if checksum != next_crc:
            raise ValueError('The archive end header checksum is invalid.')


def wait_for_dependency(path, interval, report):
    """Wait for upstream verification before using the shared download connection."""
    while True:
        try:
            dependency = json.loads(path.read_text(encoding='utf-8'))
            status = dependency.get('status', 'unknown')
        except FileNotFoundError:
            status = 'missing'
        if status == 'completed':
            return
        report('blocked' if status == 'failed' else 'waiting_for_dependency', status)
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true', help='Check only the first 32 bytes of the official public download')
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--after-status', type=Path,
                        help='Wait until this upstream download status records completed')
    parser.add_argument('--wait-seconds', type=float, default=30,
                        help='Interval between upstream status checks (default: 30)')
    args = parser.parse_args()
    if args.wait_seconds <= 0:
        parser.error('--wait-seconds must be positive')
    if args.after_status and args.after_status.resolve() == (args.output / 'download_status.json').resolve():
        parser.error('A download cannot wait for its own status file')
    if args.probe:
        with open_range(0, 31) as response:
            if not response.read(32).startswith(SIGNATURE):
                raise RuntimeError('The public endpoint did not return a 7z archive.')
        print(f'Official 7z byte-range probe passed. Size: {SIZE} bytes.', flush=True)
        return

    import fcntl

    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / NAME
    partial = args.output / (NAME + '.part')
    status_path = args.output / 'download_status.json'
    with (args.output / '.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {'dataset': 'MICCAI-BUV', 'pid': os.getpid(), 'source': VIEW_URL, 'archive': str(archive),
                 'expected_bytes': SIZE, 'started_utc': timestamp()}
        if args.after_status:
            state['after_status'] = str(args.after_status.resolve())

        def report(status, count, **details):
            payload = dict(state, status=status, downloaded_bytes=count, updated_utc=timestamp(), **details)
            temporary = status_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
            temporary.replace(status_path)
            print(f"[{payload['updated_utc']}] {status} {count:,}/{SIZE:,} bytes ({count / SIZE:.1%})", flush=True)

        count = partial.stat().st_size if partial.exists() else 0
        try:
            if archive.exists():
                verify_archive_header(archive)
                report('completed', SIZE, verification='size_and_7z_headers', existing_archive=True)
                return
            if count:
                with partial.open('rb') as handle:
                    if count > SIZE or handle.read(6) != SIGNATURE:
                        raise ValueError(f'The partial file does not match the official archive: {partial}')
            if args.after_status:
                wait_for_dependency(
                    args.after_status, args.wait_seconds,
                    lambda status, upstream: report(status, count, dependency_status=upstream),
                )
            report('starting', count)
            for attempt in range(1, 6):
                if count == SIZE:
                    break
                try:
                    with open_range(count) as response, partial.open('ab') as handle:
                        if count == 0:
                            initial = response.read(32)
                            if len(initial) != 32 or not initial.startswith(SIGNATURE):
                                raise RuntimeError('Download response did not contain a 7z archive.')
                            handle.write(initial)
                            count = len(initial)
                        handle.flush()
                        report('downloading', count, attempt=attempt)
                        next_report = time.monotonic() + 10
                        while count < SIZE:
                            block = response.read(min(CHUNK_SIZE, SIZE - count))
                            if not block:
                                raise EOFError('Download response ended early.')
                            count += handle.write(block)
                            if time.monotonic() >= next_report:
                                handle.flush()
                                report('downloading', count, attempt=attempt)
                                next_report = time.monotonic() + 10
                except (URLError, OSError, EOFError, IncompleteRead) as exc:
                    count = partial.stat().st_size if partial.exists() else 0
                    if attempt == 5 or isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                        raise
                    report('retrying', count, attempt=attempt, detail=str(exc))
                    time.sleep(min(5 * attempt, 20))

            report('verifying', count)
            verify_archive_header(partial)
            verification = 'size_and_7z_headers'
            tester = next((path for path in (shutil.which(name) for name in ('7z', '7zz', '7za')) if path), None)
            if tester:
                subprocess.run([tester, 't', '-bd', str(partial)], check=True)
                verification = '7z_test'
            if archive.exists():
                raise FileExistsError(f'An archive appeared at the destination: {archive}')
            partial.rename(archive)
            report('completed', SIZE, verification=verification)
        except BaseException as exc:
            report('failed', count, detail=f'{type(exc).__name__}: {exc}')
            raise


if __name__ == '__main__':
    main()
