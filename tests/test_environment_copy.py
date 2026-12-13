"""Check the optional installation copy tool without model dependencies."""

from pathlib import Path
import os

import pytest

from tools.backend_setup.copy_environment import copy_environment


def test_environment_copy_preserves_inputs_and_empty_directories(
    tmp_path: Path,
) -> None:
    """Copy a tree with spaces while preserving source bytes and metadata."""
    source = tmp_path / "source"
    (source / "empty directory").mkdir(parents=True)
    binary = source / "data file.bin"
    binary.write_bytes(bytes(range(256)))
    os.utime(binary, (1000000000, 1000000000))
    destination = tmp_path / "permanent environment"
    assert copy_environment(source, destination, workers=2) == 1
    assert (destination / "empty directory").is_dir()
    assert (destination / binary.name).read_bytes() == binary.read_bytes()
    copied_time = (destination / binary.name).stat().st_mtime
    assert copied_time == binary.stat().st_mtime
    with pytest.raises(FileExistsError):
        copy_environment(source, destination)
    with pytest.raises(ValueError):
        copy_environment(source, source / "nested")
    assert binary.read_bytes() == bytes(range(256))


@pytest.mark.skipif(os.name == "nt", reason="Requires unprivileged symlinks")
def test_environment_copy_does_not_follow_symbolic_links(
    tmp_path: Path,
) -> None:
    """Preserve external and dangling links without copying their targets."""
    source = tmp_path / "source"
    source.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "untouched").write_text("not part of the environment")
    (source / "external").symlink_to(outside, target_is_directory=True)
    (source / "dangling").symlink_to("missing")
    destination = tmp_path / "copy"
    assert copy_environment(source, destination) == 2
    assert (destination / "external").is_symlink()
    assert os.readlink(destination / "external") == str(outside)
    assert os.readlink(destination / "dangling") == "missing"


def test_environment_copy_applies_directory_metadata_bottom_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Apply directory permissions bottom-up so read-only dirs do not fail."""
    import shutil

    source = tmp_path / "source"
    nested = source / "parent" / "child"
    nested.mkdir(parents=True)
    (nested / "item.txt").write_text("payload", encoding="utf-8")

    stat_order: list[Path] = []
    real_copystat = shutil.copystat

    def record_copystat(src: Path, dst: Path, *args, **kwargs) -> None:
        stat_order.append(Path(src))
        real_copystat(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copystat", record_copystat)
    destination = tmp_path / "destination"
    assert copy_environment(source, destination, workers=2) == 1
    assert stat_order.index(nested) < stat_order.index(source / "parent")
    assert stat_order.index(source / "parent") < stat_order.index(source)


def test_environment_copy_cancels_queued_work_on_worker_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop executing queued file copies promptly after a worker fails."""
    import shutil

    source = tmp_path / "source"
    source.mkdir()
    for index in range(20):
        (source / f"file_{index:02d}.txt").write_text("x", encoding="utf-8")

    attempted = 0

    def failing_copy2(src: Path, dst: Path, *args, **kwargs) -> None:
        nonlocal attempted
        del src, dst, args, kwargs
        attempted += 1
        raise OSError("simulated disk error")

    monkeypatch.setattr(shutil, "copy2", failing_copy2)
    with pytest.raises(OSError, match="simulated disk error"):
        copy_environment(source, tmp_path / "destination", workers=1)
    assert attempted < 20
