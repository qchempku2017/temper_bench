"""Loads a domain metadata and builds grouped-domain objects using its
configured grouping strategies."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import time

from temper.schemas.group import GroupedDomain
from temper.utils.defaults import DEFAULT_DATA_DIR, DEFAULT_METADATA_FILE
from temper.utils.file_paths import validate_safe_path_component
from temper.logging import format_elapsed, progress_task

logger = logging.getLogger(__name__)


def partition_domain_into_groups(
    domain_name: str,
    root_path: str | Path = DEFAULT_DATA_DIR,
    metadata_file_name: str = DEFAULT_METADATA_FILE,
) -> list[GroupedDomain]:
    """Load data from a domain folder and partition data into groups.

    Read the grouping strategies from the domain's metadata file.

    Parameters
    ----------
    domain_name : str
        Name of the domain to load data from. Must be a single safe
        directory name without path traversal segments.
    root_path : str | Path
        The path to the directory containing the data. Defaults to
        ``DEFAULT_DATA_DIR``. See ``temper.utils.defaults`` for more
        information.
    metadata_file_name : str
        Name of the metadata file. Default is ``DEFAULT_METADATA_FILE``.

    Returns
    -------
    list[GroupedDomain]
        A list of grouped domains, each represents a collection of
        groups partitioned using one of the grouping strategies defined
        in the metadata file.

    Raises
    ------
    KeyError
        If the metadata file does not contain a ``"groupings"`` entry.
    OSError
        If the metadata file or domain data directory cannot be read.
    ValueError
        If ``domain_name`` is unsafe, the domain has no grouping
        strategies, duplicate ``grouping_strategy`` entries appear in
        metadata, or a grouping is invalid.
    """
    validated_domain_name = validate_safe_path_component(
        domain_name,
        label="domain_name",
    )
    domain_path = (
        Path(root_path).expanduser() / validated_domain_name
    ).resolve()
    started_at = time.monotonic()

    metadata = json.loads(
        (domain_path / metadata_file_name).read_text(encoding="utf-8")
    )
    grouping_strategies_and_kwargs = metadata["groupings"]
    if not grouping_strategies_and_kwargs:
        raise ValueError(
            f"{domain_path}: metadata must specify at least one grouping."
        )
    seen_strategies: set[str] = set()
    for kwargs in grouping_strategies_and_kwargs:
        if not isinstance(kwargs, dict) or "grouping_strategy" not in kwargs:
            raise ValueError(
                f"{domain_path}: each grouping entry in metadata must be a "
                "mapping containing 'grouping_strategy'."
            )
        strategy_key = str(kwargs["grouping_strategy"])
        if strategy_key in seen_strategies:
            raise ValueError(
                f"{domain_path}: duplicate grouping_strategy {strategy_key!r} "
                "in metadata."
            )
        seen_strategies.add(strategy_key)

    logger.info(
        "Grouping domain %r with %d configured strategy/strategies.",
        validated_domain_name,
        len(grouping_strategies_and_kwargs),
    )

    # Build group entries.
    grouped_domains: list[GroupedDomain] = []
    with progress_task(
        logger,
        f"Grouping domain {validated_domain_name!r}",
        total=len(grouping_strategies_and_kwargs),
        unit="strategies",
    ) as progress:
        for strategy_index, kwargs in enumerate(
            grouping_strategies_and_kwargs,
            start=1,
        ):
            strategy_name = str(kwargs["grouping_strategy"])
            progress.update(
                detail=(
                    "strategy"
                    f" {strategy_index}/{len(grouping_strategies_and_kwargs)}"
                    f" {strategy_name!r}"
                )
            )
            if len(grouped_domains) == 0:
                preload_info_entries = None
            else:
                preload_info_entries = grouped_domains[-1].info_entries
            grouped_domain = GroupedDomain.from_datadir_with_strategy(
                domain_path,
                info_entries=preload_info_entries,
                metadata_file_name=metadata_file_name,
                **kwargs,
            )
            grouped_domains.append(grouped_domain)
            progress.advance()
            logger.debug(
                "Grouping strategy %r produced %d group(s).",
                strategy_name,
                len(grouped_domain.groups),
            )

    group_count = sum(len(grouped.groups) for grouped in grouped_domains)
    info_entries = grouped_domains[0].info_entries
    frame_count = sum(
        sum(entry.num_frames_per_system) for entry in info_entries
    )
    files_without_stress = sum(not entry.has_stress for entry in info_entries)
    logger.info(
        "Grouped domain %r into %d group(s) across %d strategy/strategies "
        "from %d file(s) and %d frame(s) in %s.",
        domain_name,
        group_count,
        len(grouped_domains),
        len(info_entries),
        frame_count,
        format_elapsed(time.monotonic() - started_at),
    )
    if files_without_stress:
        logger.warning(
            "Domain %r has %d/%d source file(s) without stress labels.",
            domain_name,
            files_without_stress,
            len(info_entries),
        )

    return grouped_domains
