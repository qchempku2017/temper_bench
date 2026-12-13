"""Command-line entry point for splitting configured TEMPER domains."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING

from ruamel.yaml import YAML

if TYPE_CHECKING:
    from temper.schemas.split import SplitConfig, SplitGroup
    from temper.schemas.train_unit import TrainingUnit

from temper.utils.defaults import (
    DEFAULT_SPLIT_CONFIG_FILE,
    DEFAULT_METADATA_FILE,
    DEFAULT_GROUPED_DOMAIN_FILE,
    DEFAULT_SPLIT_GROUPS_FILE,
    DEFAULT_TRAINING_UNITS_FILE,
)
from temper.utils.file_hashing import cache_dataset_hashes
from temper.utils.file_writing import write_json_atomically
from temper.logging import format_elapsed, progress_task

logger = logging.getLogger(__name__)


def add_split_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the split command and its configuration-file argument.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        Top-level parser's subcommand collection. Registration adds
        argument definitions without loading datasets or preprocessing
        code. The config path defaults to DEFAULT_SPLIT_CONFIG_FILE or
        split_config.json; relative paths are resolved from the working
        directory when executed.
    """
    split = subparsers.add_parser(
        "split",
        help="Group and split local datasets (requires [preprocess]).",
        description=(
            "Resolve configured domains, write a JSON reproduction"
            " configuration beside the input config, partition each domain"
            " into groups, split into train/validation/test sets, and export"
            " .extxyz datasets and training-unit metadata."
        ),
    )
    split.add_argument(
        "-c",
        "--config-file",
        type=Path,
        default=Path(DEFAULT_SPLIT_CONFIG_FILE),
        help=(
            "JSON or YAML SplitConfig (default: DEFAULT_SPLIT_CONFIG_FILE or"
            " split_config.json)."
        ),
    )


def _load_split_config(config_file: Path) -> SplitConfig:
    """Load and validate a JSON or YAML split configuration.

    Parameters
    ----------
    config_file : Path
        Path to a ``.json``, ``.yaml``, or ``.yml`` file defining a
        :class:`~temper.schemas.split.SplitConfig`. ``~`` is expanded before
        reading.

    Returns
    -------
    SplitConfig
        Validated split configuration model.

    Raises
    ------
    ValueError
        If ``config_file`` does not have a supported JSON or YAML file
        extension, or if its contents fail ``SplitConfig`` schema
        validation.
    OSError
        If ``config_file`` cannot be read.
    ruamel.yaml.YAMLError
        If a YAML configuration file cannot be parsed.
    """
    from temper.schemas.split import SplitConfig

    config_file = Path(config_file).expanduser()
    if config_file.suffix.lower() not in {".json", ".yaml", ".yml"}:
        raise ValueError(
            f"Split configuration must be JSON or YAML, got {config_file}."
        )
    if config_file.suffix.lower() == ".json":
        return SplitConfig.from_json_file(config_file)
    loaded = YAML(typ="safe").load(config_file.read_text(encoding="utf-8"))
    if loaded is None:
        raise ValueError(
            f"Split configuration file is empty: {config_file}."
        )
    return SplitConfig.model_validate(loaded)


def _reproduce_config_path(config_file: Path) -> Path:
    """Return the non-overwriting JSON reproduction path for
    ``config_file``.

    Parameters
    ----------
    config_file : Path
        Source split configuration file path.

    Returns
    -------
    Path
        Sibling path named ``<stem>_reproduce.json`` beside
        ``config_file``.
    """
    return config_file.with_name(f"{config_file.stem}_reproduce.json")


def split_cli(config_file: Path | str = DEFAULT_SPLIT_CONFIG_FILE) -> None:
    """Resolve configuration, persist provenance, then group, split, and
    export.

    Return None on success; errors propagate to the CLI exit-status
    handler.

    Parameters
    ----------
    config_file : Path or str, optional
        JSON or YAML split configuration. ``~`` is expanded and relative paths
        are resolved from the working directory. Defaults to
        DEFAULT_SPLIT_CONFIG_FILE. The command writes a reproduction
        configuration beside this file and exports datasets to the
        output directory specified in the configuration.

    Raises
    ------
    ValueError
        If ``config_file`` is invalid, domain resolution finds no valid
        domains, or grouping/splitting validation fails.
    OSError
        If ``config_file`` or input dataset files cannot be read, or if
        the reproduction configuration, intermediate JSON records, or
        exported ``.extxyz`` datasets cannot be written.
    """
    from temper.grouping import partition_domain_into_groups
    from temper.splitting.split import split_grouped_domain
    from temper.splitting.io import write_all_sets_in_split_group_to_extxyz

    command_started_at = time.monotonic()
    config_file = Path(config_file).expanduser()
    split_config = _load_split_config(config_file).resolve_domains()
    reproduce_path = _reproduce_config_path(config_file)
    split_config.to_json_file(reproduce_path)

    root_path = split_config.root_path
    output_path = split_config.output_path
    assert split_config.domains is not None
    valid_domains = split_config.domains
    logger.info(
        "Starting split command from %s: %d domain(s), %d repeat(s), "
        "method=%s, requested device=%s.",
        config_file.resolve(),
        len(valid_domains),
        split_config.split_repeats,
        split_config.train_val_split_method,
        split_config.quests_adapter_config.device,
    )
    logger.info(
        "Input root: %s; output root: %s; reproduction config: %s.",
        root_path,
        output_path,
        reproduce_path.resolve(),
    )
    logger.debug(
        "Resolved split seeds: train/test=%s; train/validation=%s.",
        split_config.trainval_test_split_seeds,
        split_config.train_val_split_seeds,
    )

    for domain_index, domain in enumerate(valid_domains, start=1):
        domain_started_at = time.monotonic()
        domain_context = (
            f"[domain {domain_index}/{len(valid_domains)}: {domain}]"
        )
        logger.info("%s Starting domain.", domain_context)
        domain_output_path = output_path / domain
        domain_output_path.mkdir(parents=True, exist_ok=True)
        # Partition domain into groups.
        grouped_domains = partition_domain_into_groups(
            domain,
            root_path=root_path,
            metadata_file_name=DEFAULT_METADATA_FILE,
        )
        write_json_atomically(
            domain_output_path / DEFAULT_GROUPED_DOMAIN_FILE,
            [item.to_dict() for item in grouped_domains],
        )
        logger.debug(
            "%s Persisted %d grouped-domain record(s) to %s.",
            domain_context,
            len(grouped_domains),
            domain_output_path / DEFAULT_GROUPED_DOMAIN_FILE,
        )
        # Split groups into train, validation and test sets.
        split_groups: list[SplitGroup] = []
        for strategy_index, grouped_domain in enumerate(
            grouped_domains, start=1
        ):
            logger.debug(
                "%s Starting grouping strategy %d/%d: %r.",
                domain_context,
                strategy_index,
                len(grouped_domains),
                grouped_domain.grouping_strategy,
            )
            split_groups.extend(
                split_grouped_domain(grouped_domain, split_config)
            )
        write_json_atomically(
            domain_output_path / DEFAULT_SPLIT_GROUPS_FILE,
            [item.to_dict() for item in split_groups],
        )
        logger.debug(
            "%s Persisted %d split-group record(s) to %s.",
            domain_context,
            len(split_groups),
            domain_output_path / DEFAULT_SPLIT_GROUPS_FILE,
        )
        # Write train, val and test sets to files.
        training_units: list[TrainingUnit] = []
        resolver = None
        logger.info(
            "%s Exporting split datasets for %d split group(s).",
            domain_context,
            len(split_groups),
        )
        # Groups can use each other's test sets during this domain export.
        with cache_dataset_hashes(), progress_task(
            logger,
            f"Exporting split datasets for domain {domain!r}",
            total=len(split_groups),
            unit="split groups",
        ) as progress:
            for split_group in split_groups:
                progress.update(
                    detail=f"group {split_group.group_name!r}, repeat {split_group.repeat_id}"
                )
                training_units_local, resolver = (
                    write_all_sets_in_split_group_to_extxyz(
                        split_group,
                        root_path,
                        output_path,
                        write_validation=split_config.write_validation,
                        write_extra_tests=split_config.write_extra_tests,
                        all_split_groups=split_groups,
                        resolver=resolver,
                    )
                )
                training_units.extend(training_units_local)
                progress.advance()
        write_json_atomically(
            domain_output_path / DEFAULT_TRAINING_UNITS_FILE,
            [item.to_dict() for item in training_units],
        )
        logger.info(
            "%s Completed domain with %d split group(s) and %d training "
            "unit(s) in %s. Artifacts: %s.",
            domain_context,
            len(split_groups),
            len(training_units),
            format_elapsed(time.monotonic() - domain_started_at),
            domain_output_path,
        )
    logger.info(
        "Split command completed for %d domain(s) in %s. Output root: %s.",
        len(valid_domains),
        format_elapsed(time.monotonic() - command_started_at),
        output_path,
    )
