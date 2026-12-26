"""Cache the exact official Kinetics-400 checkpoints before queueing training."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import urllib.request

from backbone_specs import BACKBONES, backbone_spec


HERE = Path(__file__).resolve().parent


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_weights(name, cache_dir, proxy=None):
    spec = backbone_spec(name)
    destination = Path(cache_dir) / spec["url"].rsplit("/", 1)[1]
    expected = re.search(r"-([0-9a-f]{8})\.pth$", destination.name)
    prefix = expected.group(1) if expected else None

    def checked(path):
        if path.stat().st_size < 1024 * 1024:
            raise ValueError(f"Checkpoint is unexpectedly small: {path}")
        digest = file_sha256(path)
        if prefix and not digest.startswith(prefix):
            raise ValueError(f"Checkpoint hash mismatch: {path}")
        if spec.get("sha256") and digest != spec["sha256"]:
            raise ValueError(f"Checkpoint differs from the pinned official artifact: {path}")
        return digest

    if destination.exists():
        digest = checked(destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".pth.part")
        failures = []
        routes = [None] + ([proxy] if proxy else [])
        for route in routes:
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler(
                    {"http": route, "https": route} if route else {}))
                request = urllib.request.Request(spec["url"], headers={"User-Agent": "breast-ultrasound-backbones/1.0"})
                with opener.open(request, timeout=45) as source, temporary.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                digest = checked(temporary)
                temporary.replace(destination)
                break
            except Exception as exc:
                failures.append(f"{'proxy' if route else 'direct'}: {exc}")
        else:
            raise RuntimeError(f"Could not download {name}: {'; '.join(failures)}")
    return {"backbone": name, "path": str(destination.resolve()), "url": spec["url"],
            "weights_id": spec["weights_id"], "sha256": digest, "bytes": destination.stat().st_size}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument("--cache-dir", type=Path, default=HERE / "artifacts/torch/hub/checkpoints")
    parser.add_argument("--status", type=Path, default=HERE / "artifacts/backbone_v1_seed42_queue/weights.json")
    parser.add_argument("--proxy", help="Optional fallback HTTP proxy; direct HTTPS is tried first")
    args = parser.parse_args(argv)
    report = {"status": "preparing", "weights": {}, "errors": {}}
    args.status.parent.mkdir(parents=True, exist_ok=True)

    def save():
        report["updated_utc"] = datetime.now(timezone.utc).isoformat()
        temporary = args.status.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.status)

    save()
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(fetch_weights, name, args.cache_dir, args.proxy): name for name in args.backbones}
        for future in as_completed(pending):
            name = pending[future]
            try:
                report["weights"][name] = future.result()
                print(f"READY {name}: {report['weights'][name]['sha256']}", flush=True)
            except Exception as exc:
                report["errors"][name] = str(exc)
                print(f"FAILED {name}: {exc}", flush=True)
            save()
    report["status"] = "failed" if report["errors"] else "ready"
    save()
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
