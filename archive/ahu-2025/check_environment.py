"""Check package versions, project imports and optional inference operations."""

import argparse
import math
import platform
import sys

from ahu.common import project_path, write_json
from ahu.environment import PROFILES, inspect_environment


def print_result(item):
    status = "OK" if item["ok"] else "FAIL"
    detail = item["detail"]
    if isinstance(detail, dict):
        detail = f"{detail['version']} (import {detail['module']})"
    print(f"[{status}] {item['name']}    {detail} ({item['seconds']:.2f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="all")
    parser.add_argument("--smoke", action="store_true", help="Also exercise images, SSIM, plots and the untrained ResNet-18 pooling models")
    parser.add_argument("--device", default="auto", help="Model smoke-check device, e.g. cpu or cuda:0")
    parser.add_argument("--json", help="Optional report path")
    parser.add_argument("--startup-timeout", type=float, default=90.0, help="Maximum seconds for each isolated CLI startup check")
    args = parser.parse_args()
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        parser.error("startup-timeout must be finite and positive.")
    print(f"Python {platform.python_version()}", flush=True)
    print(f"Interpreter {sys.executable}", flush=True)
    report = inspect_environment(args.profile, args.smoke, args.device, on_result=print_result, startup_timeout=args.startup_timeout)
    if args.json:
        write_json(project_path(args.json), report)
    if not report["ok"]:
        print("For the existing mvi environment, install the scientific dependencies with")
        print("  python -m pip install -r requirements-server.txt")
        print("Install matching torch and torchvision builds separately if their checks fail.")
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
