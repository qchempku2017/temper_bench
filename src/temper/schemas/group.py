"""Defines the schema for a data domain partitioned into file groups.

It also builds the schema from domain metadata and grouping strategies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import field_validator, model_validator

from temper.utils.defaults import DEFAULT_METADATA_FILE
from temper.utils.file_paths import validate_relative_extxyz_path
from temper.schemas.frame_reference import FrameReference
from temper.schemas.base import DomainName, MSONableModel
from temper.schemas.info import InfoEntry, load_info_entries_from_datadir


class GroupedDomain(MSONableModel):
    """Storage of a data domain that has been grouped into multiple
    groups by a strategy.

    This is the recommended top-level API to access domain data.

    Parameters
    ----------
    **data : object
        Values for the fields below. Groups must be non-empty and contain
        disjoint, valid relative ``.extxyz`` source filenames.

    Attributes
    ----------
    domain : str
        Domain directory to which the grouping strategy applies.
    info_entries : list[InfoEntry]
        Metadata for every source file in the domain, across all groups.
    grouping_strategy : str
        Name of the strategy that assigned files to groups.
    groups : dict[str, list[str]]
        Source filenames for each named group. The splitter pools their frames
        to produce its training, validation and test sets.
    add_extra_cross_tests : bool
        If true, each trained group is also tested against every other group.
        The results remain separate for each evaluated group.
    specify_cross_tests : dict[str, list[str]] or None
        Additional test groups keyed by the training group. When supplied, it
        takes precedence over automatic cross-test generation. None requests no
        explicit cross-tests.
    required_metric_names : tuple[str, ...]
        Sorted analyses shared by all info_entries, including files assigned
        to groups other than the one used for training.
    """

    domain: DomainName

    info_entries: list[InfoEntry]

    grouping_strategy: str

    groups: dict[str, list[str]]

    add_extra_cross_tests: bool = False

    specify_cross_tests: dict[str, list[str]] | None = None

    @property
    def required_metric_names(self) -> tuple[str, ...]:
        """Return the analyses shared by every source file in this domain.

        Returns
        -------
        tuple[str, ...]
            Sorted registry names, including only metrics applicable to all
            files across all groups. An empty intersection selects no analyses.
        """
        selections = [set(entry.resolved_metric_names) for entry in self.info_entries]
        return tuple(sorted(set.intersection(*selections))) if selections else ()

    @field_validator("groups")
    @classmethod
    def validate_groups(
        cls,
        value: dict[str, list[str]],
    ) -> dict[str, list[str]]:
        """Validate group names, non-emptiness, and relative ``.extxyz`` paths.

        Parameters
        ----------
        value : dict[str, list[str]]
            Mapping from group names to non-empty lists of safe relative
            ``.extxyz`` source filenames.

        Returns
        -------
        dict[str, list[str]]
            Validated group mapping.

        Raises
        ------
        TypeError
            If ``value`` is not a dictionary or contains non-string group names,
            non-list group entries, or non-string filenames.
        ValueError
            If ``value`` is empty, any group name is empty/whitespace, any
            group list is empty, or any filename is not a safe relative
            ``.extxyz`` path.
        """
        if not isinstance(value, dict):
            raise TypeError(
                "groups must be a dict mapping from string to list of strings."
            )
        if not value:
            raise ValueError("groups must not be empty.")

        for name, group in value.items():
            if not isinstance(name, str):
                raise TypeError(f"Group name: {name} must be a string.")
            if not name.strip():
                raise ValueError("Group names must be non-empty strings.")

            if not isinstance(group, list):
                raise TypeError(f"groups[{name}] must be a list.")
            if not group:
                raise ValueError(f"groups[{name!r}] must not be empty.")

            for filename in group:
                if not isinstance(filename, str):
                    raise TypeError(
                        f"groups[{name}] contains non-string value: {filename}"
                    )
                validate_relative_extxyz_path(filename)

        return value

    @model_validator(mode="after")
    def validate_group_membership(self) -> GroupedDomain:
        """Ensure groups partition filenames in info entries and cross-tests exist.

        Returns
        -------
        GroupedDomain
            This validated grouped-domain instance.

        Raises
        ------
        ValueError
            If ``info_entries`` contains duplicate filenames, any grouped
            filename is absent from ``info_entries`` or appears more than once
            across or within groups, or ``specify_cross_tests`` references a
            source or target group name not present in ``groups``.
        """
        entry_filenames = [entry.filename for entry in self.info_entries]
        if len(set(entry_filenames)) != len(entry_filenames):
            raise ValueError(
                "info_entries must not contain duplicate filenames."
            )
        info_filenames = set(entry_filenames)
        filenames_to_groups: dict[str, str] = {}
        for group_name, filenames in self.groups.items():
            for filename in filenames:
                if filename not in info_filenames:
                    raise ValueError(
                        f"groups[{group_name}] contains filename {filename!r} "
                        "that is not present in info_entries."
                    )
                previous_group = filenames_to_groups.get(filename)
                if previous_group is not None:
                    raise ValueError(
                        f"Filename {filename!r} occurs more than once: "
                        f"in groups {previous_group!r} and {group_name!r}."
                    )
                filenames_to_groups[filename] = group_name

        if self.specify_cross_tests is not None:
            for source_group, targets in self.specify_cross_tests.items():
                if source_group not in self.groups:
                    raise ValueError(
                        "specify_cross_tests references unknown group "
                        f"{source_group!r}."
                    )
                unknown_targets = [
                    target for target in targets if target not in self.groups
                ]
                if unknown_targets:
                    raise ValueError(
                        f"specify_cross_tests[{source_group!r}] references "
                        f"unknown target group(s): {unknown_targets}."
                    )
        return self

    @classmethod
    def from_datadir_with_strategy(
        cls,
        datadir: str | Path,
        grouping_strategy: str,
        add_extra_cross_tests: bool = False,
        specify_cross_tests: dict[str, list[str]] | None = None,
        metadata_file_name: str = DEFAULT_METADATA_FILE,
        info_entries: list[InfoEntry] | None = None,
        **grouping_strategy_kwargs: Any,
    ) -> GroupedDomain:
        """Create a GroupedDomain from a directory of structure data files.

        Parameters
        ----------
        datadir : str | Path
            The directory containing the structure data files in the
            domain. ``~`` is expanded and relative paths are resolved against
            the current working directory before deriving the domain name.
        grouping_strategy : str
            The name of the grouping strategy.
        add_extra_cross_tests : bool, optional
            Whether to add extra cross tests. Defaults to False.
        specify_cross_tests : dict[str, list[str]] | None, optional
            Specify the cross tests to be added. When supplied, takes
            precedence over ``add_extra_cross_tests``. Defaults to None.
        metadata_file_name : str, optional
            The name of the metadata file. Defaults to
            ``DEFAULT_METADATA_FILE``. See ``temper.utils.defaults``.
        info_entries : list[InfoEntry] | None, optional
            Pre-loaded info entries. If not provided, the info entries
            will be loaded from the metadata file. Defaults to None.
            Recommended to use if you have one available because it is
            faster.
        **grouping_strategy_kwargs : Any
            Additional keyword arguments for the grouping strategy
            function. See ``temper.grouping.strategies`` for details.

        Returns
        -------
        GroupedDomain
            Grouped domain constructed by applying ``grouping_strategy`` to
            the domain's source filenames.

        Raises
        ------
        ValueError
            If the grouping strategy is not recognized or grouping fails.
        """
        # Move local to avoid circular imports.
        from temper.grouping.strategies import GROUPING_STRATEGIES

        if grouping_strategy not in GROUPING_STRATEGIES:
            raise ValueError(
                f"Unknown grouping strategy: {grouping_strategy!r}. "
                f"Available strategies: {sorted(GROUPING_STRATEGIES)}."
            )
        datadir = Path(datadir).expanduser().resolve()
        domain = datadir.name
        if info_entries is None:
            info_entries = load_info_entries_from_datadir(
                datadir,
                metadata_file_name=metadata_file_name,
            )
        files = [entry.filename for entry in info_entries]
        groups = GROUPING_STRATEGIES[grouping_strategy](
            files, **grouping_strategy_kwargs
        )
        if specify_cross_tests is not None:
            specify_cross_tests = {
                group_name: sorted(set(targets) - {group_name})
                for group_name, targets in specify_cross_tests.items()
            }

        return cls(
            domain=domain,
            info_entries=info_entries,
            grouping_strategy=grouping_strategy,
            groups=groups,
            add_extra_cross_tests=add_extra_cross_tests,
            specify_cross_tests=specify_cross_tests,
        )

    def load_frame_references_in_groups(
        self,
    ) -> dict[str, list[FrameReference]]:
        """Load the frames in the form of FrameReference objects in each
        group.

        Returns
        -------
        dict[str, list[FrameReference]]
            Mapping group names to lists of FrameReference objects.
        """
        frame_references: dict[str, list[FrameReference]] = {}
        entries_by_filename = {
            entry.filename: entry for entry in self.info_entries
        }
        for group_name, group in self.groups.items():
            frame_references[group_name] = []
            for filename in group:
                info_entry = entries_by_filename[filename]
                n_frames_in_file = sum(info_entry.num_frames_per_system)
                frame_references[group_name].extend(
                    [
                        FrameReference(
                            domain=self.domain,
                            filename=filename,
                            frame_index=index,
                        )
                        for index in range(n_frames_in_file)
                    ]
                )
        return frame_references
