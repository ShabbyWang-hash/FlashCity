#!/usr/bin/env python3
"""Replay a recorded FlashCity run in a fresh directory and check its mesh."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["aerial", "street", "russian", "modern", "residence"])
    parser.add_argument("input", type=Path, help="Root containing sparse/0 and the image directory")
    parser.add_argument("output", type=Path, help="New run directory")
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "flashcity")
    parser.add_argument("--inspect", action="store_true", help="Check the view graph without CUDA")
    parser.add_argument("--images", help="Override the image directory relative to the input root")
    parser.add_argument("--check", action="store_true", help="Check camera files and fail on a digest mismatch")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if not args.binary.is_file():
        parser.error("Build the engine with bash build.sh first")
    expected = json.loads((ROOT / "benchmarks" / "results.json").read_text())[args.scene]
    recipe = "gauu" if expected["dataset"] == "GauU-Scene" else args.scene
    options = json.loads((ROOT / "configs" / (recipe + ".json")).read_text())
    if "--images" in options:
        index = options.index("--images") + 1
        if args.images:
            options[index] = args.images
        folder = options[index]
    else:
        folder = args.images or "images_3.4175"
        if args.images:
            options.extend(["--images", args.images])
    for name in ("sparse/0/cameras.bin", "sparse/0/images.bin", folder):
        if not (args.input / name).exists():
            parser.error(f"Missing input {args.input / name}")
    if args.check:
        for filename, wanted in expected["calibration_sha256"].items():
            camera = args.input / "sparse" / "0" / filename
            if not camera.is_file() or digest(camera) != wanted:
                parser.error(f"{camera} differs from the recorded calibration. "
                             "Omit --check to run with different input files.")
    if args.inspect:
        options.append("--inspect")
    cmd = [str(args.binary.resolve()), "--input", str(args.input.resolve()),
           "--out", str(args.output.resolve()), *options]
    start = time.perf_counter()
    process = subprocess.run(cmd)
    elapsed = time.perf_counter() - start
    if process.returncode:
        return process.returncode
    print(f"Process time {elapsed:.4f} s")
    checks = [("views.txt", "image_list_sha256")]
    if not args.inspect:
        checks.append(("mesh.ply", "mesh_sha256"))
    ok = True
    for name, key in checks:
        got = digest(args.output / name)
        match = got == expected[key]
        print(name, got, "MATCH" if match else "DIFFERENT")
        ok &= match
    if not ok:
        print("The published geometry scores apply only to the recorded meshes.", file=sys.stderr)
    return int(args.check and not ok)


if __name__ == "__main__":
    sys.exit(main())
