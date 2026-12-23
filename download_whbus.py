"""Download the three official WHBUS files, locally or directly into A6000-2 over SSH."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import IncompleteRead
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile


SOURCE = "https://github.com/imzhangyd/SAG-Net"
FOLDER = "https://drive.google.com/drive/folders/13oBWsRzKooeZBD6eRMHs6Mpf7ZeiPQHo"
DEFAULT_OUTPUT = "/mnt/nas/yizheng/ljj/EI/dataset/WHBUS"
REMOTE_PYTHON = "/mnt/nas/yizheng/ljj/env/mvi/bin/python"
# File IDs and byte sizes from the authors' public Drive folder, checked 2026-12-23.
FILES = (
    {"name": "tsm_train.txt", "id": "10mjtZLN3VRbydspg63FjIWfeNpBmrsQ8", "size": 10499},
    {"name": "tsm_val.txt", "id": "1l9pnWMwv3NDbcOlepIXRGp_Co8VVDbhu", "size": 2647},
    {"name": "buvimgs.zip", "id": "1mZT-m_e1z1w2J16pY8TXtTAPF2_6T6kg", "size": 2210177000},
)
CHUNK_SIZE = 1024 * 1024
ZIP_MAGIC = b"PK\x03\x04"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def open_range(spec, start, end=None):
    """Reject HTML/error pages and mismatched ranges before appending any bytes."""
    end = spec["size"] - 1 if end is None else end
    if not 0 <= start <= end < spec["size"]:
        raise ValueError("Invalid requested byte range")
    url = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t".format(spec["id"])
    request = Request(url, headers={"Range": "bytes={}-{}".format(start, end),
                                   "Accept-Encoding": "identity"})
    response = urlopen(request, timeout=30)
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
    valid = (response.status == 206 and match is not None
             and tuple(map(int, match.groups())) == (start, end, spec["size"]))
    if not valid or "text/html" in response.headers.get("Content-Type", "").lower():
        response.close()
        raise ValueError("The official endpoint returned an unexpected response for " + spec["name"])
    return response


def verify_saved(root):
    """Check exact sizes, official split syntax and the complete ZIP CRCs; do not extract."""
    root = Path(root)
    result = {}
    for spec in FILES:
        path = root / spec["name"]
        if path.stat().st_size != spec["size"]:
            raise ValueError("Unexpected file size: " + str(path))
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                bad = archive.testzip()
                if bad is not None:
                    raise ValueError("ZIP CRC check failed: " + bad)
                members = archive.infolist()
                images = [v for v in members if not v.is_dir() and v.filename.lower().endswith(".png")]
                if not images:
                    raise ValueError("WHBUS archive contains no PNG frames")
                result[spec["name"]] = {"verification": "size_and_zip_crc", "frames": len(images),
                                        "uncompressed_bytes": sum(v.file_size for v in members)}
        else:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            if not lines:
                raise ValueError("Empty split list: " + path.name)
            for line in lines:
                fields = line.rsplit(None, 2)
                if len(fields) != 3 or int(fields[1]) < 1 or int(fields[2]) not in (0, 1):
                    raise ValueError("Invalid split list row in " + path.name)
            result[spec["name"]] = {"verification": "size_and_split_syntax", "rows": len(lines)}
    return result


class Destination:
    """Use the same resumable transfer for local files and remote SFTP files."""

    def __init__(self, root, client=None, remote_python=REMOTE_PYTHON):
        self.client = client
        self.remote_python = remote_python
        self.sftp = client.open_sftp() if client else None
        # Pipelined writes must not share a channel with progress requests: those
        # requests can consume pending write acknowledgements and stall the writer.
        self.status_sftp = client.open_sftp() if client else None
        if client:
            self.sftp.get_channel().settimeout(60)
            self.status_sftp.get_channel().settimeout(60)
        self.root = PurePosixPath(root) if client else Path(root)
        if client:
            if not self.root.is_absolute() or ".." in self.root.parts:
                raise ValueError("SSH output must be an absolute server directory")
            code = "from pathlib import Path; Path({!r}).mkdir(parents=True, exist_ok=True)".format(str(self.root))
            self.remote(code)
        else:
            self.root.mkdir(parents=True, exist_ok=True)

    def remote(self, code, timeout=600):
        command = shlex.quote(self.remote_python) + " -u -c " + shlex.quote(code)
        _, stdout, stderr = self.client.exec_command(command, timeout=timeout)
        text = stdout.read().decode("utf-8", "replace")
        error = stderr.read().decode("utf-8", "replace")
        if stdout.channel.recv_exit_status() != 0:
            raise RuntimeError("Server verification failed: " + error[-3000:])
        return text

    def size(self, name):
        try:
            p = self.root / name
            return self.sftp.stat(str(p)).st_size if self.sftp else p.stat().st_size
        except OSError as exc:
            if exc.errno == 2:
                return None
            raise

    def open(self, name, mode):
        if not self.sftp:
            return (self.root / name).open(mode)
        channel = self.status_sftp if name.startswith("download_status.json") else self.sftp
        handle = channel.open(str(self.root / name), mode, bufsize=CHUNK_SIZE)
        if "w" in mode or "a" in mode:
            handle.set_pipelined(True)
        return handle

    def rename(self, source, target, replace=False):
        if self.sftp:
            channel = self.status_sftp if source.startswith("download_status.json") else self.sftp
            method = channel.posix_rename if replace else channel.rename
            method(str(self.root / source), str(self.root / target))
        else:
            if not replace and self.size(target) is not None:
                raise FileExistsError(str(self.root / target))
            (self.root / source).replace(self.root / target)

    def report(self, state):
        payload = dict(state, updated_utc=timestamp())
        with self.open("download_status.json.tmp", "wb") as handle:
            handle.write((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
        self.rename("download_status.json.tmp", "download_status.json", replace=True)
        print(json.dumps(payload, ensure_ascii=True), flush=True)

    @contextmanager
    def lock(self):
        if self.client:
            # The remote lock survives while this SSH channel is open and covers direct downloads too.
            code = ("import fcntl,sys; "
                    "lock=open({!r},'a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); "
                    "print('LOCKED',flush=True); sys.stdin.read()").format(str(self.root / ".download.lock"))
            command = shlex.quote(self.remote_python) + " -u -c " + shlex.quote(code)
            stdin, stdout, stderr = self.client.exec_command(command, timeout=30)
            if stdout.readline().strip() != "LOCKED":
                raise RuntimeError("Another WHBUS download may be running: " + stderr.read().decode("utf-8", "replace"))
            try:
                yield
            finally:
                stdin.channel.shutdown_write()
                stdout.channel.close()
        else:
            with (self.root / ".download.lock").open("a+b") as handle:
                if os.name == "nt":
                    import msvcrt
                    if handle.tell() == 0:
                        handle.write(b"\0")
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                yield

    def verify(self):
        if not self.client:
            return verify_saved(self.root)
        # Verification runs on the server, avoiding another full archive transfer through SSH.
        import inspect
        code = ("import json,zipfile\nfrom pathlib import Path\nFILES=" + repr(FILES) + "\n"
                + inspect.getsource(verify_saved) + "\nprint(json.dumps(verify_saved(" + repr(str(self.root)) + ")))\n")
        return json.loads(self.remote(code, timeout=1800))

    def close(self):
        if self.sftp:
            self.sftp.close()
        if self.status_sftp:
            self.status_sftp.close()


def transfer_file(destination, spec, state, retries=5):
    name = spec["name"]
    size = spec["size"]
    existing = destination.size(name)
    if existing is not None:
        if existing != size:
            raise ValueError("Existing file has an unexpected size: " + name)
        return
    part = name + ".part"
    count = destination.size(part) or 0
    if count > size:
        raise ValueError("Partial file is larger than the official file: " + part)
    if count and name.endswith(".zip"):
        with destination.open(part, "rb") as handle:
            if handle.read(min(4, count)) != ZIP_MAGIC[:min(4, count)]:
                raise ValueError("Partial file is not the official ZIP archive: " + part)
    for attempt in range(1, retries + 1):
        if count == size:
            break
        try:
            with open_range(spec, count) as response, destination.open(part, "ab") as handle:
                if count == 0:
                    initial = response.read(min(32, size))
                    if len(initial) != min(32, size) or (name.endswith(".zip") and not initial.startswith(ZIP_MAGIC)):
                        raise ValueError("The response is not the official WHBUS file: " + name)
                    handle.write(initial)
                    count += len(initial)
                handle.flush()
                destination.report(dict(state, status="downloading", file=name, downloaded_bytes=count,
                                        expected_bytes=size, attempt=attempt))
                next_report = time.monotonic() + 10
                while count < size:
                    block = response.read(min(CHUNK_SIZE, size - count))
                    if not block:
                        raise EOFError("Download response ended before the expected file size")
                    handle.write(block)
                    count += len(block)
                    if time.monotonic() >= next_report:
                        handle.flush()
                        destination.report(dict(state, status="downloading", file=name, downloaded_bytes=count,
                                                expected_bytes=size, attempt=attempt))
                        next_report = time.monotonic() + 10
        except (URLError, OSError, EOFError, IncompleteRead) as exc:
            count = destination.size(part) or 0
            if attempt == retries or isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                raise
            destination.report(dict(state, status="retrying", file=name, downloaded_bytes=count,
                                    expected_bytes=size, attempt=attempt, detail=str(exc)))
            time.sleep(min(5 * attempt, 20))
    if destination.size(part) != size:
        raise ValueError("Transfer did not finish: " + name)
    destination.rename(part, name)
    destination.report(dict(state, status="file_saved", file=name, downloaded_bytes=size, expected_bytes=size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--probe", action="store_true", help="Only check 32-byte official download responses on this computer")
    parser.add_argument("--verify-only", action="store_true", help="Verify previously downloaded files without transferring data")
    parser.add_argument("--via-ssh", action="store_true", help="Stream from this computer into the server using artifacts/ahu_remote.py")
    parser.add_argument("--remote-python", default=REMOTE_PYTHON)
    args = parser.parse_args()
    if args.probe:
        for spec in FILES:
            with open_range(spec, 0, min(31, spec["size"] - 1)) as response:
                data = response.read(32)
                if len(data) != 32 or spec["name"].endswith(".zip") and not data.startswith(ZIP_MAGIC):
                    raise ValueError("Official download probe failed: " + spec["name"])
            print("[OK] {}: {} bytes, range probe passed".format(spec["name"], spec["size"]), flush=True)
        return
    client = None
    destination = None
    try:
        if args.via_ssh:
            from artifacts.ahu_remote import connection
            client = connection()
        destination = Destination(args.output, client, args.remote_python)
        with destination.lock():
            state = {"dataset": "WHBUS", "source": SOURCE, "folder": FOLDER,
                     "output": str(destination.root), "started_utc": timestamp(),
                     "controller_pid": os.getpid(), "transport": "ssh_relay" if client else "direct"}
            try:
                destination.report(dict(state, status="starting"))
                if not args.verify_only:
                    for spec in FILES:
                        transfer_file(destination, spec, state)
                destination.report(dict(state, status="verifying"))
                verified = destination.verify()
                destination.report(dict(state, status="completed", files=verified, extracted=False))
            except BaseException as exc:
                destination.report(dict(state, status="failed", detail=type(exc).__name__ + ": " + str(exc)))
                raise
    finally:
        if destination:
            destination.close()
        if client:
            client.close()


if __name__ == "__main__":
    main()
