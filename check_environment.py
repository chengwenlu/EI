"""Check package versions, project imports and optional inference operations."""

import argparse

from ahu.common import project_path, write_json
from ahu.environment import PROFILES, inspect_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="all")
    parser.add_argument("--smoke", action="store_true", help="Also exercise images, SSIM, plots and untrained model inference")
    parser.add_argument("--device", default="auto", help="Model smoke-check device, e.g. cpu or cuda:0")
    parser.add_argument("--json", help="Optional report path")
    args = parser.parse_args()
    report = inspect_environment(args.profile, args.smoke, args.device)
    print(f"Python {report['python']}")
    print(f"Interpreter {report['executable']}")
    for item in report["checks"]:
        status = "OK" if item["ok"] else "FAIL"
        detail = item["detail"]
        if isinstance(detail, dict):
            detail = f"{detail['version']} (import {detail['module']})"
        print(f"[{status}] {item['name']}    {detail}")
    if args.json:
        write_json(project_path(args.json), report)
    if not report["ok"]:
        print("For the existing mvi environment, install the scientific dependencies with")
        print("  python -m pip install -r requirements-server.txt")
        print("Install matching torch and torchvision builds separately if their checks fail.")
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
