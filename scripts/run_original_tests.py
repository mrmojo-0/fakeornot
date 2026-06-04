from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geo_forensics.config import CATEGORIES, CHECKPOINTS, DATASET_REQUIREMENTS, MODULES, OUTPUTS_DIR
from geo_forensics.io import relpath


COMMANDS = {
    "prequalifier": ("prequalifier", ["python", "prequalifier_test.py"]),
    "perspective_fields": ("perspective_fields", ["python", "fields_test.py"]),
    "line_segment": ("line_segment", ["python", "lines_test.py"]),
    "object_shadow": ("object_shadow", ["python", "test.py"]),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", choices=MODULES)
    parser.add_argument("--category", choices=CATEGORIES, default="combined")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    modules = list(COMMANDS) if args.all or not args.module else [args.module]

    log_dir = OUTPUTS_DIR / "original_tests"
    log_dir.mkdir(parents=True, exist_ok=True)
    exit_code = 0
    for module in modules:
        checkpoint = CHECKPOINTS[module][args.category]
        missing_dataset = [path for path in DATASET_REQUIREMENTS.get(module, []) if not path.exists()]
        if not checkpoint.exists():
            print(f"[SKIP] {module}: missing checkpoint {relpath(checkpoint)}")
            exit_code = 1
            continue
        if missing_dataset:
            print(f"[SKIP] {module}: missing dataset artifacts")
            for path in missing_dataset:
                print(f"       {relpath(path)}")
            exit_code = 1
            continue
        cwd_name, command = COMMANDS[module]
        cwd = Path(cwd_name)
        (cwd / "plots").mkdir(exist_ok=True)
        command = [*command, "--category", args.category]
        log_path = log_dir / f"{module}_{args.category}.log"
        print(f"+ cd {cwd} && {' '.join(command)}")
        proc = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log_path.write_text(proc.stdout, encoding="utf-8")
        print(f"Log: {relpath(log_path)}")
        if proc.returncode != 0:
            exit_code = proc.returncode
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

