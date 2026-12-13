"""Local JSON job history.

The per-attempt job.json is authoritative.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from temper.job_management.paths import normalize_bundle_root
from temper.utils.file_paths import resolve_path_in_bundle
from temper.job_management.schemas.records import JobRecord, utc_now


class JobStore:
    """Read and write job records below one bundle root.

    Parameters
    ----------
    root : str, Path or None, optional
        Root resolved by bundle_root; defaults to
        DEFAULT_BUNDLE_WRITE_ROOT or ./bundles. Keep this directory to
        preserve successful-bundle history.

    Attributes
    ----------
    root : Path
        Absolute local store directory. Mutating operations require
        callers to hold store_lock(root); JobManager does this
        automatically.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        """Initialize the job store rooted at the given bundle directory.

        Parameters
        ----------
        root : str, Path or None, optional
            Explicit store root, or None to use ``DEFAULT_BUNDLE_WRITE_ROOT``
            or ``./bundles``.
        """
        self.root: Path = normalize_bundle_root(root)

    def path(self, record: JobRecord) -> Path:
        """Resolve an attempt and reject paths outside the store.

        Parameters
        ----------
        record : JobRecord
            Record containing a relative attempt directory.

        Returns
        -------
        Path
            Absolute attempt directory.

        Raises
        ------
        ValueError
            If the record points outside the store or to its root.
        """
        try:
            result = resolve_path_in_bundle(
                self.root, record.attempt_folder_name
            )
        except ValueError as exc:
            raise ValueError(
                "Attempt path must remain below the job store root."
            ) from exc
        if result == self.root.resolve():
            raise ValueError(
                "Attempt path must remain below the job store root."
            )
        return result

    # TODO: Benchmark repeated full scans when the amount of job
    # histories is large,
    #  before changing the job storage method.
    #  Keep using the current per-attempt job.json until storage is
    # redesigned.
    def records(self) -> list[JobRecord]:
        """Read all attempts without contacting remote resources.

        Returns
        -------
        list[JobRecord]
            Records sorted by creation time. Corrupt records raise an
            error instead of being skipped, so duplicate-submission
            checks remain safe.

        Raises
        ------
        ValueError
            If a record is invalid or stored at a different path than
            declared.
        """
        result: list[JobRecord] = []
        for path in self.root.glob("*/*/bundle__*/attempt_*/job.json"):
            record = JobRecord.from_json_file(path)
            if self.path(record) != path.parent.resolve():
                raise ValueError(f"Job record path mismatch: {path}")
            result.append(record)
        return sorted(
            result,
            key=lambda item: (item.created_at, item.attempt_folder_name),
        )

    def save(
        self, record: JobRecord, event: str, *, update_markers: bool = True,
    ) -> None:
        """Commit one record, repair markers, and append a small event
        entry.

        Parameters
        ----------
        record : JobRecord
            State to persist. Its attempt directory must already exist.
        event : str
            Non-secret description, such as uploaded or collected. No
            backend exception bodies or credential values should be
            passed here.
        update_markers : bool, default True
            Update the convenient completed, failed, or cancelled marker files.
            False preserves these files while saving observations for an
            abandonment review. Abandoned records always keep their markers.

        Raises
        ------
        ValueError
            If the record's attempt directory escapes the job store root.
        OSError
            If persistence fails. A later synchronization repairs
            markers from job.json if interruption occurred between
            writing these files.
        """
        root = self.path(record)
        record.updated_at = utc_now()
        record.to_json_file(root / "job.json")
        if update_markers:
            self.repair_markers(record)
        with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps({"time": record.updated_at, "event": event}) + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())

    def repair_markers(self, record: JobRecord) -> None:
        """Make convenient status marker files agree with the job
        record.

        Parameters
        ----------
        record : JobRecord
            Confirmed computation and collection status. The completed marker
            requires verified results; failed and cancelled can precede
            collection. Abandoned records are left untouched, including any
            marker files preserved with their history.

        Raises
        ------
        ValueError
            If the record's attempt directory escapes the job store root.
        OSError
            If a status marker file cannot be created or removed.
        """
        if record.abandoned_at is not None:
            return
        expected = (
            record.computation_status
            if record.computation_status in {"failed", "cancelled"}
            else None
        )
        if (
            record.computation_status == "completed"
            and record.collection_status == "verified"
        ):
            expected = "completed"
        for name in ("completed", "failed", "cancelled"):
            marker = self.path(record) / name
            if name == expected:
                marker.touch(exist_ok=True)
            else:
                marker.unlink(missing_ok=True)
