#!/usr/bin/env python3
"""Reproduce the FlashCity results, try a dataset preset or replay a historical build."""
import argparse
import fcntl
import hashlib
import json
import os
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


def recorded_binary(dataset, archive):
    """Build the verified source that produced the published mesh."""
    package = ROOT / "benchmarks" / archive["file"]
    data = package.read_bytes()
    if hashlib.sha256(data).hexdigest() != archive["sha256"]:
        raise ValueError(f"Source archive checksum mismatch for {package.name}")

    env = os.environ.copy()
    env.pop("FLASHCITY_WORK", None)  # Keep the two builds and the main engine separate.
    if dataset == "MatrixCity":
        if not env.get("NVCOMP_ROOT"):
            raise ValueError("Set NVCOMP_ROOT to the nvCOMP 6 SDK for MatrixCity replay")
    else:
        env["FLASHCITY_NVJPEG"] = "1"
        env.pop("NVCOMP_ROOT", None)

    # The archive only contains build.sh and src/. Keep compiled objects across runs.
    cache = ROOT / "build" / "replay" / archive["sha256"][:16]
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(f"Replaying {dataset} with {package.name}", flush=True)
        subprocess.run(["tar", "-xzf", "-"], cwd=cache, input=data, check=True)
        subprocess.run(["bash", "build.sh"], cwd=cache, env=env, check=True)
    return cache / "build" / "flashcity"


def selected_images_digest(folder, views):
    """Hash the selected file digests in views.txt order."""
    result = hashlib.sha256()
    for name in views.read_text().splitlines():
        result.update(bytes.fromhex(digest(folder / name)))
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["aerial", "street", "russian", "modern", "residence"])
    parser.add_argument("input", type=Path, help="Root containing sparse/0 and the image directory")
    parser.add_argument("output", type=Path, help="New run directory")
    parser.add_argument("--pipeline", choices=("current", "shared", "recorded"), default="current",
                        help="current (default) runs the published configurations with build/flashcity. shared uses dataset presets. recorded rebuilds the archived sources.")
    parser.add_argument("--binary", type=Path,
                        help="Override the executable for the selected pipeline")
    parser.add_argument("--inspect", action="store_true", help="Check the view graph without CUDA")
    parser.add_argument("--images", help="Override the image directory relative to the input root")
    parser.add_argument("--check", action="store_true", help="Verify input calibration, selected views and the mesh for current or recorded runs")
    parser.add_argument("--check-images", action="store_true",
                        help="Also verify all selected photo bytes after timing. Implies --check.")
    args = parser.parse_args()
    if args.check_images:
        args.check = True
    if args.output.exists():
        parser.error("Choose a new output directory")
    records = "archived-results.json" if args.pipeline == "recorded" else "results.json"
    expected = json.loads((ROOT / "benchmarks" / records).read_text())[args.scene]
    if args.pipeline == "shared":
        # Only the input directory varies within each dataset. The C++ presets
        # supply the matching and fusion settings, including the holdout policy.
        preset = {"MatrixCity": "large", "GauU-Scene": "city"}[expected["dataset"]]
        folder = args.images or expected["image_folder"]
        options = ["--preset", preset, "--images", folder]
        print(f"Shared pipeline, preset {preset}", flush=True)
    else:
        recipe = "gauu" if expected["dataset"] == "GauU-Scene" else args.scene
        options = json.loads((ROOT / "configs" / (recipe + ".json")).read_text())
        index = options.index("--images") + 1
        if args.images:
            options[index] = args.images
        folder = options[index]
    for name in ("sparse/0/cameras.bin", "sparse/0/images.bin", folder):
        if not (args.input / name).exists():
            parser.error(f"Missing input {args.input / name}")
    if args.check:
        for filename, wanted in expected["calibration_sha256"].items():
            camera = args.input / "sparse" / "0" / filename
            if not camera.is_file() or digest(camera) != wanted:
                parser.error(f"{camera} differs from the recorded calibration. "
                             "Omit --check and --check-images to use other input files.")
    if args.pipeline == "recorded" and (args.check_images or args.binary is None):
        replay = json.loads((ROOT / "benchmarks" / "replay.json").read_text())
    if args.binary is None:
        if args.pipeline == "recorded":
            dataset = expected["dataset"]
            try:
                args.binary = recorded_binary(dataset, replay["archives"][dataset])
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                parser.error(f"Cannot build the recorded engine. {exc}")
        else:
            args.binary = ROOT / "build" / "flashcity"
    if not args.binary.is_file():
        parser.error(f"Missing executable {args.binary}. Build the current engine with bash build.sh "
                     "or provide an existing --binary.")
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
        if args.pipeline != "shared":
            checks.append(("mesh.ply", "mesh_sha256"))
        else:
            print("mesh.ply", digest(args.output / "mesh.ply"), "NEW RUN")
    ok = True
    for name, key in checks:
        got = digest(args.output / name)
        match = got == expected[key]
        print(name, got, "MATCH" if match else "DIFFERENT")
        ok &= match
    if args.check_images:
        views = args.output / "views.txt"
        if digest(views) != expected["image_list_sha256"]:
            parser.error("Cannot verify images with a different view list")
        try:
            images = selected_images_digest(args.input / folder, views)
        except OSError as exc:
            parser.error(f"Cannot verify images. {exc}")
        photo_record = replay["scenes"][args.scene] if args.pipeline == "recorded" else expected
        match = images == photo_record["selected_images_sha256"]
        print("selected images", images, "MATCH" if match else "DIFFERENT")
        ok &= match
    if not ok:
        print("Output differs from the benchmark record.", file=sys.stderr)
    return int(args.check and not ok)


if __name__ == "__main__":
    sys.exit(main())
