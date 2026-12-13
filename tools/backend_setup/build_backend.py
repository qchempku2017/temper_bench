"""Build auditable MACE/MatterSim wheels from hash-pinned upstream
archives.

Run with an isolated build environment containing ``build`` and Git.
This tool never edits installed packages. Install its wheel with
ordinary pip dependency resolution, then run pip check and scheduled GPU
validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen


def _sha256(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file using streaming I/O.

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Lowercase 64-character SHA-256 hexadecimal digest.

    Raises
    ------
    OSError
        If ``path`` cannot be opened or read.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    """Build the selected patched wheel and a provenance JSON beside it.

    Command-line parameters select mace-torch or mattersim, an output
    directory relative to the current directory, and optionally an
    already downloaded archive. Without an archive, download the exact
    recorded upstream source.

    Raises
    ------
    ValueError
        If the source archive checksum differs from the recorded
        upstream hash.
    RuntimeError
        If the patched version marker cannot be updated or the build
        does not emit exactly one expected wheel.
    subprocess.CalledProcessError
        If the patch does not apply exactly or isolated wheel building
        fails.
    OSError
        If downloading, reading source or writing output fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend",
        choices=("mace-torch", "mattersim"),
        help="Backend package to patch and build.",
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Destination directory for the built wheel and provenance JSON.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optional pre-downloaded upstream source tarball.",
    )
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    artifacts = json.loads(
        (here / "upstream-artifacts.json").read_text(encoding="utf-8-sig")
    )
    artifact = next(item for item in artifacts if item["name"] == args.backend)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="temper-backend-") as work:
        root = Path(work)
        archive = args.archive
        if archive is None:
            archive = root / "source.tar.gz"
            with (
                urlopen(artifact["url"], timeout=120) as response,
                archive.open("wb") as destination,
            ):
                shutil.copyfileobj(response, destination)
        digest = _sha256(archive)
        if digest != artifact["sha256"]:
            raise ValueError("Upstream archive SHA256 mismatch.")
        with tarfile.open(archive) as stream:
            stream.extractall(root / "source", filter="data")
        (source,) = (root / "source").iterdir()
        patch = (
            here
            / "patches"
            / (
                "mace-local-checkpoint-dtype.patch"
                if args.backend == "mace-torch"
                else "mattersim-training.patch"
            )
        )
        options = ["--directory=src"] if args.backend == "mattersim" else []
        subprocess.run(
            ["git", "apply", "--check", *options, str(patch)],
            cwd=source,
            check=True,
        )
        subprocess.run(
            ["git", "apply", *options, str(patch)], cwd=source, check=True
        )
        patched_version = artifact["version"] + "+temper.1"
        env = dict(os.environ)
        if args.backend == "mace-torch":
            version_file = source / "mace" / "__version__.py"
            original_version_text = version_file.read_text(encoding="utf-8")
            target_version = f'"{artifact["version"]}"'
            updated_version_text = original_version_text.replace(
                target_version, f'"{patched_version}"'
            )
            if updated_version_text == original_version_text:
                raise RuntimeError(
                    f"Could not replace {target_version} in {version_file}."
                )
            version_file.write_text(updated_version_text, encoding="utf-8")
        else:
            env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MATTERSIM"] = (
                patched_version
            )
        wheel_dir = root / "dist"
        wheel_dir.mkdir()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--outdir",
                str(wheel_dir),
            ],
            cwd=source,
            env=env,
            check=True,
        )
        wheels = list(
            wheel_dir.glob(
                f"{args.backend.replace('-', '_')}-{patched_version}-*.whl"
            )
        )
        if len(wheels) != 1:
            raise RuntimeError("Expected one versioned backend wheel.")
        wheel_path = output / wheels[0].name
        shutil.move(str(wheels[0]), str(wheel_path))
        record = {
            **artifact,
            "patched_version": patched_version,
            "patch_sha256": _sha256(patch),
            "wheel_sha256": _sha256(wheel_path),
            "wheel": wheel_path.name,
        }
        (output / f"{args.backend}-build.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
