"""Run the webcam demo."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv-demo"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(*args):
    return subprocess.run([str(PYTHON), *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", help="install dependencies and train the classifier")
    parser.add_argument("--check", action="store_true", help="load both models without opening the camera")
    parser.add_argument("--sample", action="store_true", help="train from the bundled samples during setup")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--hand", choices=["left", "right"], default="left")
    args = parser.parse_args()
    if args.sample and not args.setup:
        parser.error("Use --sample together with --setup")
    if args.setup:
        if not (3, 10) <= sys.version_info[:2] <= (3, 12):
            parser.error("Use Python 3.10–3.12 for setup. Python 3.12 is recommended.")
        if not PYTHON.is_file():
            venv.EnvBuilder(with_pip=True).create(ENV)
        run("-m", "pip", "install", "-r", "requirements-demo.txt")
        preparation = ["scripts/prepare_demo.py"]
        if args.sample:
            preparation.append("--sample")
        run(*preparation)
        run("scripts/webcam_demo.py", "--check")
        print("Setup complete. Run this script again to open your webcam.")
    elif not PYTHON.is_file():
        parser.error("Run demo.py --setup first.")
    if args.check and not args.setup:
        run("scripts/webcam_demo.py", "--check")
    elif not args.setup:
        run("scripts/webcam_demo.py", "--camera", str(args.camera), "--hand", args.hand)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode if error.returncode > 0 else 1)
    except OSError as error:
        print(f"Demo could not start: {error}", file=sys.stderr)
        raise SystemExit(1)
