"""Resume the two published archives, verify/extract them, then train ready datasets."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import IncompleteRead
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))

import download_miccai_buv as buv
import download_whbus as whbus
from dataset import DATASET_FOLDERS, frame_path, load_datasets
from train import output_lock, write_json
from training_config import default_output, training_defaults
from PIL import Image


RUNTIME = HERE / "artifacts" / "prepare_and_train"
SEVENZIP_URL = "https://github.com/ip7z/7zip/releases/download/26.06/7z2606-linux-x64.tar.xz"
NETWORK_ERRORS = (URLError, OSError, EOFError, IncompleteRead)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def range_bytes(spec, start, end):
    request = Request(spec["url"], headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=25) as response:
        expected = f"bytes {start}-{end}/{spec['size']}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError(f"Unexpected byte range for {spec['name']}: {response.headers.get('Content-Range')}")
        if "text/html" in response.headers.get("Content-Type", "").lower():
            raise ValueError(f"The archive endpoint returned HTML for {spec['name']}")
        content = response.read(end - start + 1)
    if len(content) != end - start + 1:
        raise EOFError(f"Short range response for {spec['name']} at {start}")
    return content


def fetch_range(spec, start, end):
    for attempt in range(3):
        try:
            return range_bytes(spec, start, end)
        except HTTPError as exc:
            if exc.code in (401, 403, 404):
                raise
            if attempt == 2:
                raise
        except NETWORK_ERRORS:
            if attempt == 2:
                raise
        time.sleep(2 * (attempt + 1))


def report_download(root, name, status, **fields):
    value = {"dataset": name, "status": status, "controller_pid": os.getpid(), "pid_scope": "server",
             "transport": "server_proxy_ranges", "updated_utc": timestamp(), **fields}
    write_json(root / "download_status.json", value)
    print(json.dumps(value), flush=True)


def download_file(root, name, spec, workers=2, chunk_size=256 * 1024):
    final = root / spec["name"]
    if final.is_file():
        if final.stat().st_size != spec["size"]:
            raise ValueError(f"Existing file has an unexpected size: {final}")
        return
    partial = root / (spec["name"] + ".part")
    count = partial.stat().st_size if partial.is_file() else 0
    if count > spec["size"]:
        raise ValueError(f"Partial file is larger than its published size: {partial}")
    magic = spec.get("magic")
    if count and magic:
        with partial.open("rb") as handle:
            if handle.read(min(count, len(magic))) != magic[:min(count, len(magic))]:
                raise ValueError(f"Unexpected partial archive signature: {partial}")
    report_download(root, name, "downloading", file=spec["name"], downloaded_bytes=count,
                    expected_bytes=spec["size"], resume_from_bytes=count)
    with ThreadPoolExecutor(max_workers=workers) as pool, partial.open("ab") as destination:
        while count < spec["size"]:
            ranges = [(start, min(start + chunk_size, spec["size"]) - 1)
                      for start in range(count, min(count + workers * chunk_size, spec["size"]), chunk_size)]
            pending = [pool.submit(fetch_range, spec, start, end) for start, end in ranges]
            try:
                for (start, end), future in zip(ranges, pending):
                    content = future.result()
                    if start == 0 and magic and not content.startswith(magic):
                        raise ValueError(f"The endpoint returned an unexpected archive signature for {spec['name']}")
                    destination.write(content)
                    destination.flush()
                    count = end + 1
                    report_download(root, name, "downloading", file=spec["name"], downloaded_bytes=count,
                                    expected_bytes=spec["size"])
            except HTTPError as exc:
                if exc.code in (401, 403, 404):
                    raise
                report_download(root, name, "retrying", file=spec["name"], downloaded_bytes=count,
                                expected_bytes=spec["size"], detail=str(exc))
                time.sleep(15)
            except NETWORK_ERRORS as exc:
                report_download(root, name, "retrying", file=spec["name"], downloaded_bytes=count,
                                expected_bytes=spec["size"], detail=str(exc))
                time.sleep(15)
            finally:
                for future in pending:
                    future.cancel()
                # All responses belong to this batch; finish them before retrying its remaining prefix.
                for future in pending:
                    if future.running():
                        try:
                            future.result()
                        except Exception:
                            pass
    if final.exists():
        raise FileExistsError(f"An archive appeared while downloading: {final}")
    partial.rename(final)


def specifications(name):
    if name == "whbus":
        rows = [dict(row) for row in whbus.FILES]
        for row in rows:
            row["url"] = "https://drive.usercontent.google.com/download?id=" + row["id"] + "&export=download&confirm=t"
            if row["name"] == "buvimgs.zip":
                row["magic"] = whbus.ZIP_MAGIC
        return rows
    return [{"name": buv.NAME, "size": buv.SIZE, "url": buv.DOWNLOAD_URL, "magic": buv.SIGNATURE}]


def sevenzip():
    installed = next((path for path in (shutil.which(name) for name in ("7zz", "7z", "7za")) if path), None)
    if installed:
        return installed
    folder = HERE / "artifacts" / "7zip"
    binary = folder / "7zz"
    if not binary.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        with urlopen(SEVENZIP_URL, timeout=30) as response:
            data = response.read(5 * 1024 * 1024)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as archive:
            member = archive.getmember("7zz")
            if not member.isfile():
                raise ValueError("The official 7-Zip package has no regular 7zz executable.")
            content = archive.extractfile(member).read()
        if not content.startswith(b"\x7fELF"):
            raise ValueError("The official Linux archive contains an unexpected executable.")
        temporary = binary.with_suffix(".tmp")
        temporary.write_bytes(content)
        temporary.chmod(0o755)
        temporary.replace(binary)
    return str(binary)


def check_member(name):
    relative = PurePosixPath(name.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts or any(part.endswith(":") for part in relative.parts):
        raise ValueError(f"Archive contains an invalid output path: {name}")


def extract_dataset(name, root):
    destination = root / ("buvimgs" if name == "whbus" else "extracted")
    if destination.is_dir():
        return destination
    stage = root / ("." + destination.name + ".extracting")
    stage.mkdir(exist_ok=True)
    with output_lock(root, ".extract.lock"):
        if name == "whbus":
            with zipfile.ZipFile(root / "buvimgs.zip") as archive:
                for member in archive.infolist():
                    check_member(member.filename)
                    if stat.S_ISLNK(member.external_attr >> 16):
                        raise ValueError("The image archive contains a symbolic link.")
                archive.extractall(stage)
        else:
            binary = sevenzip()
            listing = subprocess.check_output([binary, "l", "-slt", "-ba", str(root / buv.NAME)], text=True)
            for line in listing.splitlines():
                if line.startswith("Path = "):
                    check_member(line[7:])
                if line.startswith(("Symbolic Link = ", "Hard Link = ")):
                    raise ValueError("The video archive contains a link.")
            subprocess.run([binary, "x", "-y", "-bd", "-o" + str(stage), str(root / buv.NAME)], check=True)
        stage.rename(destination)
    return destination


def verify_frame(path):
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Frame validation failed: {path}: {exc}") from exc
    return 1


def prepare_dataset(name, state_file, workers, chunk_size):
    root = PROJECT / "dataset" / DATASET_FOLDERS[name]
    with output_lock(root, ".download.lock"):
        for spec in specifications(name):
            download_file(root, DATASET_FOLDERS[name], spec, workers, chunk_size)
        report_download(root, DATASET_FOLDERS[name], "verifying")
        if name == "whbus":
            verified = whbus.verify_saved(root)
            verification = "size_and_zip_crc"
        else:
            buv.verify_archive_header(root / buv.NAME)
            verified = {}
            verification = "size_and_7z_headers"
        report_download(root, DATASET_FOLDERS[name], "completed", files=verified,
                        verification=verification, extracted=False)
    write_json(state_file, {"dataset": name, "status": "extracting", "updated_utc": timestamp()})
    extracted = extract_dataset(name, root)
    data_root = root if name == "whbus" else extracted
    frames_root = extracted if name == "whbus" else None
    saved = json.loads((root / "download_status.json").read_text())
    saved.update(extracted=True, extraction_directory=str(extracted), updated_utc=timestamp())
    if name == "miccai-buv":
        saved["verification"] = "7z_extraction_crc"
    write_json(root / "download_status.json", saved)
    write_json(state_file, {"dataset": name, "status": "checking_dataset", "updated_utc": timestamp(),
                           "data_root": str(data_root)})
    settings = training_defaults(name)
    train, val, audit = load_datasets(name, data_root, num_frames=settings["num_frames"],
                                     image_size=settings["image_size"], seed=settings["seed"],
                                     frames_root=frames_root, augmentation=settings["augmentation"])
    write_json(state_file, {"dataset": name, "status": "checking_dataset", "updated_utc": timestamp(),
                           "class_counts": audit["class_counts"]})
    paths = (frame_path(dataset.frames_root, relative) for dataset in (train, val)
             for record in dataset.records for relative in record.frames)
    with ThreadPoolExecutor(max_workers=4) as pool:
        verified_frames = sum(pool.map(verify_frame, paths))
    decoded = 0
    for dataset in (train, val):
        for index in range(len(dataset)):
            sample = dataset[index]
            if sample["video"].shape != (3, settings["num_frames"], settings["image_size"], settings["image_size"]):
                raise ValueError(f"Unexpected training tensor for {sample['sample_id']}")
            decoded += 1
    write_json(state_file.parent / "data_audit.json", audit)
    validation = {"dataset": name, "status": "ready", "updated_utc": timestamp(),
                  "class_counts": audit["class_counts"], "decoded_video_clips": decoded,
                  "verified_frame_files": verified_frames,
                  "tensor_shape": [3, settings["num_frames"], settings["image_size"], settings["image_size"]],
                  "protocol": settings["protocol"], "fingerprint": audit["fingerprint"],
                  "data_root": str(data_root), "frames_root": str(frames_root) if frames_root else None}
    write_json(state_file, validation)
    return validation


def run_dataset(name, gpu_lock, device, workers, chunk_size):
    folder = RUNTIME / name
    folder.mkdir(parents=True, exist_ok=True)
    state_file = folder / "status.json"
    try:
        write_json(state_file, {"dataset": name, "status": "downloading", "pid": os.getpid(), "updated_utc": timestamp()})
        validation = prepare_dataset(name, state_file, workers, chunk_size)
        with gpu_lock:
            output = default_output(name)
            args = [sys.executable, "-u", str(HERE / "train.py"), "--dataset", name,
                    "--data-root", validation["data_root"], "--device", device, "--output", str(output)]
            if validation["frames_root"]:
                args.extend(["--frames-root", validation["frames_root"]])
            if (output / "last.pt").is_file():
                args.append("--resume")
            env = dict(os.environ, TORCH_HOME=str(HERE / "artifacts" / "torch"), PYTHONIOENCODING="utf-8")
            with (folder / "training.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen(args, cwd=str(PROJECT), env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                record = {**validation, "status": "training", "pid": process.pid, "command": args,
                          "output": str(output), "training_log": str(folder / "training.log"), "updated_utc": timestamp()}
                write_json(state_file, record)
                result = process.wait()
            if result:
                raise RuntimeError(f"Training exited with status {result}; see {folder / 'training.log'}")
            write_json(state_file, {**record, "status": "completed", "updated_utc": timestamp()})
    except Exception as exc:
        write_json(state_file, {"dataset": name, "status": "failed", "detail": type(exc).__name__ + ": " + str(exc),
                               "updated_utc": timestamp()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASET_FOLDERS), default=list(DATASET_FOLDERS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--download-workers", type=int, default=2)
    parser.add_argument("--chunk-kib", type=int, default=256)
    args = parser.parse_args()
    if args.download_workers < 1 or args.chunk_kib < 1 or len(set(args.datasets)) != len(args.datasets):
        parser.error("Download workers and chunk size must be positive; datasets must be unique.")
    import torch

    torch.set_num_threads(2)
    gpu_lock = threading.Lock()
    with output_lock(RUNTIME), ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {name: pool.submit(run_dataset, name, gpu_lock, args.device, args.download_workers,
                                 args.chunk_kib * 1024) for name in args.datasets}
        failures = []
        for name, job in jobs.items():
            try:
                job.result()
            except Exception as exc:
                failures.append(name)
                print(name, type(exc).__name__, str(exc), flush=True)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
