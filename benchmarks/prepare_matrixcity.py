#!/usr/bin/env python3
"""Prepare the MatrixCity training COLMAP model used by the recorded runs."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile


def pose_only(path, expected_count):
    """Keep the binary poses, image names and IDs in file order. Skip 2D tracks."""
    size = path.stat().st_size
    poses = bytearray()
    with path.open("rb") as src:
        def read(n):
            data = src.read(n)
            if len(data) != n:
                raise ValueError("Truncated COLMAP images.bin")
            return data

        count = read(8)
        if struct.unpack("<Q", count)[0] != expected_count:
            raise ValueError(f"Expected exactly {expected_count} training views")
        poses.extend(count)
        for _ in range(expected_count):
            # Image ID, quaternion, translation and camera ID.
            poses.extend(read(64))
            for _ in range(4096):
                char = read(1)
                poses.extend(char)
                if char == b"\0":
                    break
            else:
                raise ValueError("Invalid COLMAP image name")
            observations = struct.unpack("<Q", read(8))[0]
            if observations > (size - src.tell()) // 24:
                raise ValueError("Truncated COLMAP observations")
            src.seek(observations * 24, 1)
            poses.extend(bytes(8))
        if src.tell() != size:
            raise ValueError("Trailing data in COLMAP images.bin")
    return poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["aerial", "street"])
    parser.add_argument("input", type=Path, help="Training split with sparse/0 and PNG folder")
    parser.add_argument("output", type=Path, help="New directory for the pose-only model")
    args = parser.parse_args()
    record = json.loads(Path(__file__).with_name("results.json").read_text())[args.scene]
    folder = record["image_folder"]
    photos = (args.input / folder).resolve()
    if not photos.is_dir():
        parser.error(f"Missing image directory {photos}")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new output directory")
    model = args.input / "sparse" / "0"
    try:
        files = {"cameras.bin": (model / "cameras.bin").read_bytes(),
                 "images.bin": pose_only(model / "images.bin", record["images"])}
        for name, data in files.items():
            if hashlib.sha256(data).hexdigest() != record["calibration_sha256"][name]:
                parser.error(f"{name} differs from the recorded {args.scene} calibration")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            staged = Path(tmp) / "scene"
            target = staged / "sparse" / "0"
            target.mkdir(parents=True)
            for name, data in files.items():
                (target / name).write_bytes(data)
            (staged / folder).symlink_to(photos, target_is_directory=True)
            staged.rename(args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{args.scene} calibration MATCH. Linked {folder} in {args.output}")


if __name__ == "__main__":
    main()
