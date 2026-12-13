"""Persisted reference to a single structure frame in a domain file."""

from __future__ import annotations

from pydantic import field_validator

from temper.schemas.base import DomainName, MSONableModel
from temper.utils.file_paths import validate_relative_extxyz_path


class FrameReference(MSONableModel):
    """Persisted reference to a single structure frame in a data group.

    References are lightweight: they only store the identity of a frame
    (domain, relative extxyz source filename, and nonnegative frame
    index). Structures and descriptors are never stored.

    Parameters
    ----------
    domain : str
        Name of the data domain the frame belongs to. Must be a single safe
        directory-name segment without path separators, drive syntax, or
        traversal components.
    filename : str
        Relative path to the extxyz source file, relative to the domain
        directory. Must be relative, end with ``.extxyz``, and must not
        contain directory-traversal segments.
    frame_index : int
        Zero-based, nonnegative index of the frame within the source file.

    Attributes
    ----------
    domain : str
        Name of the data domain the frame belongs to.
    filename : str
        Relative path to the extxyz source file within the domain directory.
    frame_index : int
        Zero-based, nonnegative index of the frame within the source file.
    """

    domain: DomainName
    filename: str
    frame_index: int

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        """Require a safe relative extxyz source path.

        Parameters
        ----------
        value : str
            Relative source filename within the domain directory.

        Returns
        -------
        str
            Validated relative ``.extxyz`` path.

        Raises
        ------
        TypeError
            If ``value`` is not a string.
        ValueError
            If ``value`` is absolute, contains traversal or backslashes, or
            does not end with ``.extxyz``.
        """
        return validate_relative_extxyz_path(value)

    @field_validator("frame_index")
    @classmethod
    def validate_frame_index(cls, value: int) -> int:
        """Reject negative frame indices.

        Parameters
        ----------
        value : int
            Zero-based frame index within the source file.

        Returns
        -------
        int
            Validated nonnegative frame index.

        Raises
        ------
        ValueError
            If ``value < 0``.
        """
        if value < 0:
            raise ValueError(f"frame_index must be nonnegative, got {value}.")
        return value

    @property
    def identity(self) -> tuple[str, str, int]:
        """Return a hashable identity tuple ``(domain, filename, frame_index)``.

        Used for set-membership checks (e.g. duplicate detection and
        train/validation complement computation) without relying on
        model hashing.

        Returns
        -------
        tuple[str, str, int]
            Tuple of ``(domain, filename, frame_index)`` uniquely identifying
            the referenced frame.
        """
        return self.domain, self.filename, self.frame_index
