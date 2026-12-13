"""Defines and loads dataset-metadata entries for extxyz files in a
domain.

The schema validates required metadata and detects structure properties
from source files.
"""

from __future__ import annotations

import json
import logging
import re
import warnings
from pathlib import Path
from typing import Any, ClassVar, Self

from ase.formula import Formula
from ase.calculators.calculator import all_properties

from pydantic import Field, field_validator, model_validator

from temper.schemas.base import DomainName, MSONableModel
from temper.utils.defaults import DEFAULT_METADATA_FILE, DEFAULT_METRIC_NAMES
from temper.utils.extxyz import check_extxyz_properties, iter_extxyz_metadata
from temper.logging import DataQualityWarning, progress_task

logger = logging.getLogger(__name__)


class InfoEntry(MSONableModel):
    """Describe one source extxyz file in a domain's metadata.json.

    GroupedDomain loads these entries through from_extxyz, which inspects the
    file and rejects overrides of automatically detected structure metadata.

    Parameters
    ----------
    **data : object
        Values for the attributes below. Name, source, domain, filename and
        system_type must be nonempty. Optional descriptive strings default
        to empty. An omitted metric selection requests inference.

    Attributes
    ----------
    name, description : str
        Dataset name (normally the filename stem) and optional description.
    source : str
        Organization, author, or download location for the data.
    domain, filename : str
        Domain directory name and source extxyz filename within it.
    first_principle_software, first_principles_settings, theory_level : str
        Electronic-structure software, calculation settings and level of theory.
    system_type, structure_generation_method : list[str]
        Types of structures present and methods used to generate them.
    required_metric_names : tuple[str, ...] or None
        Registry names of MLFF performance/error metrics explicitly requested for this file.
        An empty tuple selects none. None requests inference from domain and system type.
    has_stress, has_other_properties : bool, list[str]
        Whether all frames have stress and which other labels all frames share.
    num_systems, num_frames_per_system, num_atoms_per_system : int, list[int], list[int]
        Number of distinct atom-count/formula pairs and their frame and atom counts.
    formulas : list[str]
        Chemical formulas in the same order as the system counts.
    additional_info : str
        Optional notes about the dataset.
    required_fields, optional_fields, auto_detected_fields : list[str]
        Field names used to check metadata completeness and detect attempted
        overrides of values read from the file.

    Raises
    ------
    ValueError
        If required metadata are empty or supplied values fail validation.
    """

    # Class variables.
    required_fields: ClassVar[list[str]] = [
        "name",
        "source",
        # Required, but often inferred from the folder name.
        "domain",
        "filename",
        "system_type",
    ]
    auto_detected_fields: ClassVar[list[str]] = [
        "num_systems",
        "num_frames_per_system",
        "num_atoms_per_system",
        "formulas",
        "has_stress",
        "has_other_properties",
    ]
    optional_fields: ClassVar[list[str]] = [
        "description",
        "additional_info",
        "theory_level",
        "first_principle_software",
        "first_principles_settings",
        "structure_generation_method",
    ]

    name: str
    description: str = ""
    source: str
    domain: DomainName
    filename: str

    first_principle_software: str = ""
    first_principles_settings: str = ""
    theory_level: str = ""

    system_type: list[str]
    structure_generation_method: list[str] = Field(default_factory=list)

    has_stress: bool = False
    has_other_properties: list[str] = Field(default_factory=list)

    num_systems: int = 0
    num_frames_per_system: list[int] = Field(default_factory=list)
    num_atoms_per_system: list[int] = Field(default_factory=list)
    formulas: list[str] = Field(default_factory=list)

    required_metric_names: tuple[str, ...] | None = None
    additional_info: str = ""

    @field_validator("required_metric_names")
    @classmethod
    def _validate_required_metric_names(
        cls, value: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        """Reject empty or duplicate entries in explicit metric selections.

        Parameters
        ----------
        value : tuple[str, ...] or None
            Explicit metric names or ``None`` to infer defaults. An empty tuple
            is allowed and disables analysis for this file.

        Returns
        -------
        tuple[str, ...] or None
            Validated metric names unchanged.

        Raises
        ------
        ValueError
            If any entry is empty/whitespace or if duplicate names are present.
        """
        if value is None:
            return None
        if any(not name.strip() for name in value):
            raise ValueError(
                "required_metric_names must not contain empty or "
                "whitespace-only entries."
            )
        if len(set(value)) != len(value):
            raise ValueError(
                "required_metric_names must not contain duplicate entries."
            )
        return value

    @property
    def resolved_metric_names(self) -> tuple[str, ...]:
        """Return this file's explicit or inferred analysis selection.

        Returns
        -------
        tuple[str, ...]
            Explicit names, including an empty selection, when supplied. Otherwise
            the common timing and error metrics, plus regional force errors when
            the domain or a system type contains the token ``'surface'``/``'surfaces'``
            or ``'interface'``/``'interfaces'`` (case-insensitive, delimited by
            non-alphanumeric boundaries).
        """
        if self.required_metric_names is not None:
            return self.required_metric_names
        names = list(DEFAULT_METRIC_NAMES)
        tokens = {
            token
            for label in (self.domain, *self.system_type)
            for token in re.split(r"[^a-z0-9]+", label.casefold())
            if token
        }
        for kind in ("surface", "interface"):
            if kind in tokens or f"{kind}s" in tokens:
                names.append(f"{kind}_force_errors")
        return tuple(sorted(names))

    @model_validator(mode="after")
    def check_required_and_optional_information(self) -> Self:
        """Check the metadata needed to reproduce a dataset.

        Returns
        -------
        Self
            This validated entry, without changing its field values.

        Raises
        ------
        ValueError
            If a field listed in required_fields is empty or whitespace-only,
            or if ``system_type`` contains an empty or whitespace-only entry.

        Warns
        -----
        DataQualityWarning
            If a field listed in optional_fields is empty. The entry remains
            usable, but its description lacks some reproducibility details.
        """

        def _is_empty(value: Any) -> bool:
            """Return whether a field value is empty or whitespace-only.

            Parameters
            ----------
            value : Any
                Field value read from ``self``.

            Returns
            -------
            bool
                ``True`` when ``value`` is falsy or a blank string.
            """
            if isinstance(value, str):
                return not value.strip()
            return not value

        missing_required = [
            field
            for field in self.required_fields
            if _is_empty(getattr(self, field))
        ]

        if missing_required:
            raise ValueError(
                f"Missing required fields to InfoEntry: {missing_required}"
            )
        if any(not entry.strip() for entry in self.system_type):
            raise ValueError(
                "system_type must not contain empty or whitespace-only entries."
            )

        missing_optional = [
            field
            for field in self.optional_fields
            if _is_empty(getattr(self, field))
        ]

        if missing_optional:
            warnings.warn(
                f"Missing optional fields to InfoEntry: {missing_optional}",
                DataQualityWarning,
                stacklevel=2,
            )

        return self

    # TODO: Efficiency issue in current design: extxyz files loaded
    # twice, once here, once
    #  in ReferenceResolver. May improve in the future. (not urgent)
    @classmethod
    def from_extxyz(
        cls,
        extxyz_path: str | Path,
        **kwargs: Any,
    ) -> InfoEntry:
        """Construct metadata automatically from an extxyz file.

        Parameters
        ----------
        extxyz_path : str | Path
            Path to the extxyz file. ``~`` is expanded and relative paths are
            resolved against the current working directory before inferring
            the default ``domain`` from the parent directory name.
        **kwargs : Any
            Additional keyword arguments to pass to the constructor,
            including necessary and optional fields beyond automatically
            detected ones.

        Returns
        -------
        InfoEntry
            Validated metadata entry with structure counts, formulas, and
            property flags populated from ``extxyz_path``.

        Raises
        ------
        FileNotFoundError
            If ``extxyz_path`` does not exist.
        ValueError
            If the file contains no structures, any frame is missing energy or
            forces, ``kwargs`` attempts to override an automatically detected
            field, or required provenance fields are missing.

        Warns
        -----
        DataQualityWarning
            If one or more frames lack stress labels or if optional provenance
            fields are missing.
        """

        extxyz_path = Path(extxyz_path).expanduser().resolve()

        if not extxyz_path.exists():
            raise FileNotFoundError(extxyz_path)

        logger.debug("Reading source metadata from %s.", extxyz_path)

        systems: dict[tuple[int, str], int] = {}
        has_stress = True
        other_properties: set[str] | None = None
        for index, frame in enumerate(
            iter_extxyz_metadata(extxyz_path, read_symbols=True)
        ):
            formula = Formula.from_list(list(frame.symbols)).format("hill")
            key = (frame.number_of_atoms, formula)
            systems[key] = systems.get(key, 0) + 1
            has_stress &= check_extxyz_properties(
                frame,
                source=f"{extxyz_path} frame {index}",
            )
            other = (
                set(frame.info) | (frame.properties & set(all_properties))
            ) - {
                "energy",
                "forces",
                "stress",
                "virial",
                "Lattice",
                "pbc",
            }
            other_properties = (
                other if other_properties is None else other_properties & other
            )

        if not systems:
            raise ValueError(f"No structures found in {extxyz_path}")
        if not has_stress:
            warnings.warn(
                "Stress information is missing in one or more frames. The"
                " dataset may not be suitable for stress-dependent"
                " benchmarks.",
                DataQualityWarning,
                stacklevel=2,
            )
        num_systems = len(systems)
        num_frames_per_system = list(systems.values())
        num_atoms_per_system = [key[0] for key in systems]
        formulas = [key[1] for key in systems]
        has_other_properties = sorted(other_properties or set())

        metadata = dict(
            # Required identity fields can be inferred from the input path.
            name=extxyz_path.stem,
            domain=extxyz_path.parent.name,
            filename=extxyz_path.name,
            has_stress=has_stress,
            has_other_properties=has_other_properties,
            num_systems=num_systems,
            num_frames_per_system=num_frames_per_system,
            num_atoms_per_system=num_atoms_per_system,
            formulas=formulas,
        )

        supplied_auto_detected_fields = set(kwargs) & set(
            cls.auto_detected_fields
        )
        if supplied_auto_detected_fields:
            raise ValueError(
                "Cannot override automatically detected metadata fields: "
                f"{sorted(supplied_auto_detected_fields)}."
            )
        metadata.update(kwargs)

        return cls(**metadata)


def load_info_entries_from_datadir(
    datadir: str | Path, metadata_file_name: str = DEFAULT_METADATA_FILE
) -> list[InfoEntry]:
    """Load all metadata entries from a data-hosting directory.

    Parameters
    ----------
    datadir : str | Path
        The path to data-hosting directory. Should contain a metadata
        file named `metadata_file_name`, as well as structure data files in
        extxyz format.
    metadata_file_name : str, optional
        Name of metadata file. Defaults to "metadata.json" under
        datadir. Must contain `info` as a top-level key. For file
        structure, see README.md for details.

    Returns
    -------
    list[InfoEntry]
        List of InfoEntry objects.

    Raises
    ------
    FileNotFoundError
        If ``metadata_file_name`` does not exist in ``datadir``.
    KeyError
        If ``metadata_file_name`` does not contain the top-level ``"info"``
        key or an entry omits ``"filename"``.
    ValueError
        If number of data files does not match number of entries in
        metadata file, if duplicate filenames appear in metadata, or if the
        filenames on disk do not match the filenames listed in the metadata
        file.
    """
    datadir = Path(datadir)
    info_path = datadir / metadata_file_name

    info = json.loads(info_path.read_text(encoding="utf-8"))["info"]

    datafiles = list(datadir.glob("*.extxyz"))
    if len(datafiles) != len(info):
        raise ValueError(
            f"Number of data files ({len(datafiles)})"
            f" does not match number of entries in {info_path} ({len(info)})."
        )
    # Sort datafiles to match the order of entries in info.
    filenames_in_info = [entry["filename"] for entry in info]
    disk_filenames = {datafile.name for datafile in datafiles}
    info_filename_set = set(filenames_in_info)
    if len(info_filename_set) != len(filenames_in_info):
        raise ValueError(
            f"Duplicate filenames in {info_path}: {filenames_in_info}."
        )
    if disk_filenames != info_filename_set:
        missing_on_disk = sorted(info_filename_set - disk_filenames)
        unreferenced_on_disk = sorted(disk_filenames - info_filename_set)
        raise ValueError(
            f"Data files in {datadir} do not match filenames in {info_path}; "
            f"missing on disk: {missing_on_disk}, "
            f"unreferenced on disk: {unreferenced_on_disk}."
        )
    filename_order = {
        filename: index for index, filename in enumerate(filenames_in_info)
    }
    datafiles = sorted(datafiles, key=lambda x: filename_order[x.name])

    # A file may omit metric names and use its domain and system type instead.
    fields = set(InfoEntry.required_fields + InfoEntry.optional_fields)
    fields.remove("filename")
    fields.add("required_metric_names")
    info = [{k: v for k, v in entry.items() if k in fields} for entry in info]

    entries: list[InfoEntry] = []
    with progress_task(
        logger,
        f"Inspecting metadata in {datadir.name!r}",
        total=len(datafiles),
        unit="files",
    ) as progress:
        for datafile, entry in zip(datafiles, info):
            progress.update(detail=f"current file {datafile.name!r}")
            entries.append(InfoEntry.from_extxyz(datafile, **entry))
            progress.advance()
            logger.debug("Loaded metadata from %s.", datafile)
    return entries
