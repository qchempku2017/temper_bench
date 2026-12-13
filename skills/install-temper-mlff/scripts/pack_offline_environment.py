"""Relocate an offline Conda prefix using its retained prefix-rewrite
metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tarfile
from typing import BinaryIO

from conda_pack import CondaEnv
from conda_pack.core import File


def _contains_bytes(
    stream: BinaryIO,
    needle: bytes,
    *,
    first: bytes | None = None,
) -> bool:
    """Scan a binary stream in chunks for an exact byte sequence.

    Parameters
    ----------
    stream : BinaryIO
        Open readable binary stream positioned after ``first`` (if given)
        or at the beginning of the file.
    needle : bytes
        Non-empty byte sequence to search for across chunk boundaries.
    first : bytes or None, optional
        Already-read initial chunk to inspect before reading further from
        ``stream``.

    Returns
    -------
    bool
        ``True`` if ``needle`` appears anywhere in the scanned bytes,
        otherwise ``False``.
    """
    overlap = len(needle) - 1
    tail = b""
    block = first if first is not None else stream.read(1024 * 1024)
    while block:
        combined = tail + block
        if needle in combined:
            return True
        tail = combined[-overlap:] if overlap > 0 else b""
        block = stream.read(1024 * 1024)
    return False


def main() -> None:
    """Pack and verify an offline Conda prefix archive.

    Parses ``prefix``, ``destination``, and ``archive`` from CLI
    arguments, restores prefix-rewrite metadata from ``conda-meta`` for
    packages whose package cache was cleared, verifies that unmanaged
    binary files do not embed the source prefix, writes the relocated
    tar archive with ``conda-pack``, and confirms the old prefix is
    absent from all rewritten archive members.

    Raises
    ------
    ValueError
        If ``prefix`` is not a directory, ``destination`` is longer than
        ``prefix``, or a ``conda-meta`` entry has an unsupported
        ``file_mode``.
    FileExistsError
        If ``archive`` already exists.
    RuntimeError
        If Python metadata is missing, relocation metadata is missing, a
        rewritten target does not map to ``prefix``, an unmanaged binary
        embeds the source prefix, or the packed archive retains the old
        prefix.
    OSError
        If environment metadata, files, or the output archive cannot be
        read or written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="Source Conda prefix path.")
    parser.add_argument(
        "destination", type=Path, help="Target destination prefix path."
    )
    parser.add_argument(
        "archive", type=Path, help="Output .tar archive path."
    )
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    destination = args.destination
    archive = args.archive
    if not prefix.is_dir():
        raise ValueError(f"Source Conda prefix is not a directory: {prefix}")
    if archive.exists():
        raise FileExistsError(f"Output archive already exists: {archive}")
    if len(str(destination)) > len(str(prefix)):
        raise ValueError(
            "Destination prefix must not be longer than source prefix."
        )

    metadata_records = [
        (record.name, json.loads(record.read_text(encoding="utf-8")))
        for record in sorted((prefix / "conda-meta").glob("*.json"))
    ]
    python_data = next(
        (data for _, data in metadata_records if data.get("name") == "python"),
        None,
    )
    if python_data is None or "version" not in python_data:
        raise RuntimeError(
            f"Could not find python package metadata in {prefix / 'conda-meta'}."
        )
    python_version = ".".join(str(python_data["version"]).split(".")[:2])

    rewrites: dict[str, str] = {}
    for record_name, data in metadata_records:
        cache = (
            data.get("link", {}).get("source", "") if data.get("link") else ""
        )
        if cache and Path(cache).exists():
            continue
        if not data.get("paths_data"):
            raise RuntimeError(f"Missing relocation metadata: {record_name}")
        for entry in data["paths_data"]["paths"]:
            if entry.get("prefix_placeholder"):
                file_mode = entry.get("file_mode")
                if file_mode not in ("text", "binary"):
                    raise ValueError(
                        f"Unsupported file_mode {file_mode!r} in {record_name}."
                    )
                target = entry["_path"]
                if target.startswith("python-scripts/"):
                    target = "bin/" + target.removeprefix("python-scripts/")
                elif target.startswith("site-packages/"):
                    target = f"lib/python{python_version}/" + target
                rewrites[target] = file_mode

    needle = str(prefix).encode()
    environment = CondaEnv.from_prefix(str(prefix))
    files = []
    handled: set[str] = set()
    for file in environment.files:
        if file.target in rewrites:
            expected_source = prefix / file.target
            if Path(file.source).resolve() != expected_source.resolve():
                raise RuntimeError(
                    f"Source path {file.source} does not match expected"
                    f" {expected_source}."
                )
            file = File(
                file.source,
                file.target,
                is_conda=True,
                file_mode=rewrites[file.target],
                prefix_placeholder=str(prefix),
            )
            handled.add(file.target)
        elif (
            file.file_mode == "unknown"
            and Path(file.source).is_file()
            and not Path(file.source).is_symlink()
        ):
            source = Path(file.source)
            with source.open("rb") as stream:
                first = stream.read(1024 * 1024)
                if b"\0" in first:
                    if _contains_bytes(stream, needle, first=first):
                        raise RuntimeError(
                            f"Unmanaged binary embeds prefix: {file.target}"
                        )
                    file = File(
                        file.source,
                        file.target,
                        is_conda=file.is_conda,
                        file_mode=None,
                        prefix_placeholder=None,
                    )
        files.append(file)
    missing_targets = sorted(set(rewrites) - handled)
    if missing_targets:
        raise RuntimeError(f"Unmapped paths: {missing_targets}")
    print(f"RESTORED_PREFIX_METADATA {len(handled)}", flush=True)
    CondaEnv(str(prefix), files).pack(
        output=str(archive), format="tar", dest_prefix=str(destination)
    )
    with tarfile.open(archive, "r:") as packed:
        for name in sorted(handled):
            member = packed.getmember(name)
            if member.isfile():
                extracted = packed.extractfile(member)
                if extracted is None:
                    raise RuntimeError(
                        f"Could not extract archive member {name} for verification."
                    )
                with extracted:
                    if _contains_bytes(extracted, needle):
                        raise RuntimeError(f"Old prefix retained in {name}")
    print("PACK_COMPLETE_AND_PREFIX_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
