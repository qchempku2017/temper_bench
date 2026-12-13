"""Selects nested training-frame sets from a train-validation pool.

It provides random and QUESTS-based maximum-information-gain selection
with entropy profiles.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import time
import warnings

import numpy as np

from temper.schemas.entropy import EntropyProfilePoint, EntropyProfile
from temper.splitting.quests_adapter import (
    QuestsDescriptorsStorage,
    QuestsAdapter,
    compute_information_gain_per_candidate_frame,
)
from temper.utils.dataset_sizes import get_requested_train_sizes_from_ratios

from temper.utils.defaults import DEFAULT_TRAIN_RATIOS, DEFAULT_MAX_N_TRAIN
from temper.logging import PerformanceWarning, format_elapsed, progress_task

logger = logging.getLogger(__name__)


def _entropy_difference(current: float, previous: float) -> float:
    """Subtract profile entropies without turning equal infinities into
    NaN.

    Parameters
    ----------
    current : float
        Cumulative entropy at the current checkpoint.
    previous : float
        Cumulative entropy at the previous checkpoint.

    Returns
    -------
    float
        Difference ``current - previous``, or ``current`` when both are
        identical infinities.
    """
    if current == previous and np.isinf(current):
        return current
    return current - previous


class BaseIndicesSelector(ABC):
    """Base selector that defines shared training frame selection
    mechanism from the trainval set.

    Currently shared by Quests and Random.

    The ``run`` method is the main entry point, which returns a list of
    training indices in the pool, a list of extra validation indices in
    the pool, and an entropy profile of the training set.

    Parameters
    ----------
    pool_descriptors : QuestsDescriptorsStorage
        Descriptors storage for the full pool.
    trainval_indices_in_pool : list[int]
        Indices of the trainval set in the full pool.
    requested_train_ratios : list[float] | None, optional
        List of requested training ratios, by default None.
    max_train_size : int, optional
        Maximum number of training frames, by default
        ``DEFAULT_MAX_N_TRAIN``. See ``temper.utils.defaults``.
    seed : int | None, optional
        Random seed, by default None.
    num_selected_per_step : int | None, optional
        Frames added per step. The default is one fortieth of the largest
        requested training size, rounded down with a minimum of one.
        The random start leaves room for a ranked frame in every QUESTS
        training set of at least two frames.

    Attributes
    ----------
    pool_descriptors : QuestsDescriptorsStorage
        Descriptors storage for the full pool.
    trainval_indices_in_pool : list[int]
        Indices of the trainval set in the full pool.
    requested_train_ratios : list[float]
        Effective requested training ratios.
    seed : int
        Effective non-negative random seed.
    rng : np.random.Generator
        Random number generator seeded with ``seed``.
    adapter : QuestsAdapter
        QUESTS entropy adapter bound to ``pool_descriptors``.
    n_trainval : int
        Number of frames in the trainval set.
    requested_train_sizes : list[int]
        Strictly increasing requested training frame counts derived from
        ``requested_train_ratios``.
    num_selected_per_step : int
        Usual batch size. The first and last batches may be smaller.
    """

    def __init__(
        self,
        pool_descriptors: QuestsDescriptorsStorage,
        trainval_indices_in_pool: list[int],
        requested_train_ratios: list[float] | None = None,
        max_train_size: int = DEFAULT_MAX_N_TRAIN,
        seed: int | None = None,
        num_selected_per_step: int | None = None,
    ) -> None:
        """Selector class for selecting training frames from the
        trainval set.

        Call the ``run`` method to get the training indices in the full
        pool, as well as the entropy profile of the training set.

        Parameters
        ----------
        pool_descriptors : QuestsDescriptorsStorage
            Descriptors storage for the full pool.
        trainval_indices_in_pool : list[int]
            Indices of the trainval set in the full pool.
        requested_train_ratios : list[float] | None, optional
            List of requested training ratios, by default None.
        max_train_size : int, optional
            Maximum number of training frames, by default
            ``DEFAULT_MAX_N_TRAIN``. See ``temper.utils.defaults``.
        seed : int | None, optional
            Random seed, by default None.
        num_selected_per_step : int | None, optional
            Frames added per step. The default is one fortieth of the largest
            requested training size, rounded down with a minimum of one.
            The random start leaves room for a ranked frame in every QUESTS
            training set of at least two frames.

        Raises
        ------
        ValueError
            If ``seed`` is negative, ``requested_train_ratios`` yields
            duplicate training sizes, or ``num_selected_per_step`` is
            less than 1 or exceeds the maximum requested training size.

        Warns
        -----
        PerformanceWarning
            If ``num_selected_per_step`` exceeds 10% of the maximum
            requested training size.
        """
        self.pool_descriptors = pool_descriptors
        self.trainval_indices_in_pool = list(trainval_indices_in_pool)
        self.requested_train_ratios = (
            list(DEFAULT_TRAIN_RATIOS)
            if requested_train_ratios is None
            else list(requested_train_ratios)
        )
        if seed is None:
            self.seed = int(
                np.random.default_rng().integers(0, 2**32, dtype=np.uint32)
            )
        else:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError(
                    f"seed must be a non-negative integer, got {seed!r}."
                )
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.adapter = QuestsAdapter(pool_descriptors.quests_adapter_config)
        self.logger = logger.getChild(type(self).__name__)

        self.n_trainval = len(self.trainval_indices_in_pool)
        self.requested_train_sizes = get_requested_train_sizes_from_ratios(
            self.n_trainval,
            self.requested_train_ratios,
            max_train_size=max_train_size,
        )
        if len(set(self.requested_train_sizes)) != len(
            self.requested_train_sizes
        ):
            raise ValueError(
                "requested_train_ratios produced duplicate "
                f"requested_train_sizes {self.requested_train_sizes} for "
                f"trainval pool of size {self.n_trainval}; choose distinct "
                "ratios that round to strictly increasing frame counts."
            )
        max_requested = max(self.requested_train_sizes)
        if num_selected_per_step is None:
            self.num_selected_per_step = max(1, max_requested // 40)
        else:
            if (
                isinstance(num_selected_per_step, bool)
                or not isinstance(num_selected_per_step, int)
                or num_selected_per_step < 1
            ):
                raise ValueError(
                    "num_selected_per_step must be a positive integer, got "
                    f"{num_selected_per_step!r}."
                )
            self.num_selected_per_step = num_selected_per_step
        if self.num_selected_per_step > max_requested:
            raise ValueError(
                "Number of selected frames per step"
                f" ({self.num_selected_per_step}) must be less than or equal"
                " to the maximum requested train size"
                f" ({max_requested})."
            )
        # A one-frame set is necessarily random. Keep subsequent batches
        # large even when the first requested set is very small.
        self._initial_size: int = min(
            self.num_selected_per_step, max(1, self.requested_train_sizes[0] - 1)
        )
        if self.num_selected_per_step > max_requested // 10:
            warnings.warn(
                "Number of selected frames per step is more than 10% of the "
                "maximum requested train size. This may produce an overly "
                "sparse entropy profile; consider using finer steps.",
                PerformanceWarning,
                stacklevel=2,
            )

    def _initialize_selection(self) -> list[int]:
        """Randomly select initial frames from the trainval pool.

        Returns
        -------
        list[int]
            Indices in the full pool, in random draw order. The initial
            order matters because small training sets use the first frames.
        """
        return [
            int(idx)
            for idx in self.rng.choice(
                self.trainval_indices_in_pool,
                self._initial_size,
                replace=False,
            )
        ]

    @abstractmethod
    def _select_func(
        self,
        selected_frame_indices: list[int],
        step_size: int,
    ) -> list[int]:
        """Select the next batch of frame indices from the remaining pool.

        Parameters
        ----------
        selected_frame_indices : list[int]
            Currently selected frame indices in the full pool.
        step_size : int
            Number of additional frames to select in this step.

        Returns
        -------
        list[int]
            Newly selected frame indices in the full pool.
        """
        raise NotImplementedError

    def run(self) -> tuple[list[int], list[int], EntropyProfile]:
        """Perform the selection process.

        Returns
        -------
        tuple[list[int], list[int], EntropyProfile]
            Tuple of ``(selected_frame_indices, remaining_frame_indices,
            entropy_profile)``.
        """
        max_size = self.requested_train_sizes[-1]
        steps = list(range(self._initial_size, max_size, self.num_selected_per_step))
        steps.append(max_size)

        with progress_task(
            self.logger,
            f"Selecting up to {max_size} training frame(s)",
            total=max_size,
            unit="frames",
            detail="computing initial entropy",
        ) as progress:
            # Initialize the selection with a random subset of the
            # trainval pool.
            self.logger.debug(
                "Initializing selection with %d random frame(s) from a pool"
                " of %d.",
                self._initial_size,
                self.n_trainval,
            )
            selected_frame_indices = self._initialize_selection()
            entropy = self.adapter.get_entropy(
                self.pool_descriptors.get_multiple_frames(
                    selected_frame_indices
                )
            )
            entropy_trace = [
                EntropyProfilePoint(
                    training_size=self._initial_size,
                    cumulative_entropy=entropy,
                    information_gain=entropy,
                )
            ]
            progress.update(
                completed=len(selected_frame_indices),
                detail=f"checkpoint 1/{len(steps)}",
            )

            for step_id in range(1, len(steps)):
                step_started_at = time.monotonic()
                step_size = steps[step_id] - steps[step_id - 1]
                progress.update(
                    detail=f"evaluating checkpoint {step_id + 1}/{len(steps)}"
                )
                new_frame_indices = self._select_func(
                    selected_frame_indices,
                    step_size,
                )  # Returns indices in full pool.
                selected_frame_indices.extend(new_frame_indices)
                entropy = self.adapter.get_entropy(
                    self.pool_descriptors.get_multiple_frames(
                        selected_frame_indices,
                    )
                )
                entropy_trace.append(
                    EntropyProfilePoint(
                        training_size=len(selected_frame_indices),
                        cumulative_entropy=entropy,
                        information_gain=_entropy_difference(
                            entropy,
                            entropy_trace[-1].cumulative_entropy,
                        ),
                    )
                )
                progress.update(
                    completed=len(selected_frame_indices),
                    detail=f"checkpoint {step_id + 1}/{len(steps)}",
                )
                self.logger.debug(
                    "Selection checkpoint %d/%d reached %d/%d frame(s) in %s.",
                    step_id + 1,
                    len(steps),
                    len(selected_frame_indices),
                    max_size,
                    format_elapsed(time.monotonic() - step_started_at),
                )

        # Convert to indices in pool.
        remaining_indices = (
            np.sort(
                np.setdiff1d(
                    self.trainval_indices_in_pool, selected_frame_indices
                )
            )
            .astype(int)
            .tolist()
        )
        entropy_profile = EntropyProfile(points=entropy_trace)

        # Returns indices in the full pool.
        return selected_frame_indices, remaining_indices, entropy_profile


#####
# Greedy selection by entropy gain
#####
def greedy_select_frame_indices_by_entropy_gain(
    descriptors: QuestsDescriptorsStorage,
    adapter: QuestsAdapter,
    selected_frame_indices: list[int],
    num_select: int,
    total_frame_indices: list[int] | None = None,
) -> list[int]:
    """Greedily select ``K`` frame indices to maximize information gain.

    The candidates with the top-``K`` summed per-atom differential entropy
    given the currently selected descriptors are chosen.

    Parameters
    ----------
    descriptors : QuestsDescriptorsStorage
        Descriptor slices for the full pool.
    adapter : QuestsAdapter
        Entropy adapter.
    selected_frame_indices : list[int]
        Indices of selected frames in structure pool (i.e, descriptors),
        respecting selection order.
    num_select : int
        Positive number of frames to select (at most the remaining pool
        size), i.e., ``K``.
    total_frame_indices : list[int] | None, optional
        Indices of all selectable frames in structure pool (i.e,
        descriptors). If ``None``, all frames in the pool are used.

    Returns
    -------
    list[int]
        Selected candidate indices in pool, following order of
        decreasing information gain.

    Raises
    ------
    ValueError
        If ``num_select`` is not positive, if ``selected_frame_indices``
        are not all within ``total_frame_indices``, or if ``num_select``
        exceeds the number of remaining frames.
    """
    if (
        isinstance(num_select, bool)
        or not isinstance(num_select, int)
        or num_select <= 0
    ):
        raise ValueError(
            f"num_select must be a positive integer, got {num_select!r}."
        )
    if total_frame_indices is None:
        total_frame_indices = list(range(descriptors.n_frames))
    # Selected frames must all be within total frames.
    if not np.all(np.isin(selected_frame_indices, total_frame_indices)):
        raise ValueError(
            f"Selected frame indices {selected_frame_indices} are not all"
            f" within total frame indices {total_frame_indices}."
        )

    remaining = (
        np.setdiff1d(total_frame_indices, selected_frame_indices)
        .astype(int)
        .tolist()
    )
    if num_select > len(remaining):
        raise ValueError(
            f"Cannot select {num_select} frames from a pool of "
            f"{len(remaining)} remaining frames."
        )

    deltas = compute_information_gain_per_candidate_frame(
        descriptors,
        adapter,
        selected_frame_indices,
        remaining,
    )

    # Select by decreasing delta entropy. Select top-K. Map to indices
    # in total pool.
    selected = np.array(remaining)[
        np.argsort(deltas, kind="stable")[-num_select:][::-1]
    ].tolist()
    return selected


class QuestsIndicesSelector(BaseIndicesSelector):
    """Quests selector that provides selection of training frames by
    maximization of entropy.

    Parameters
    ----------
    pool_descriptors : QuestsDescriptorsStorage
        Descriptors storage for the full pool.
    trainval_indices_in_pool : list[int]
        Indices of the trainval set in the full pool.
    requested_train_ratios : list[float] | None, optional
        List of requested training ratios, by default None.
    max_train_size : int, optional
        Maximum number of training frames, by default
        ``DEFAULT_MAX_N_TRAIN``.
    seed : int | None, optional
        Random seed, by default None.
    num_selected_per_step : int | None, optional
        Frames added per step. The default is one fortieth of the largest
        requested training size, rounded down with a minimum of one.
        The random start leaves room for a ranked frame in every QUESTS
        training set of at least two frames.

    Attributes
    ----------
    pool_descriptors : QuestsDescriptorsStorage
        Descriptors storage for the full pool.
    trainval_indices_in_pool : list[int]
        Indices of the trainval set in the full pool.
    adapter : QuestsAdapter
        QUESTS entropy adapter bound to ``pool_descriptors``.
    """

    def _select_func(
        self,
        selected_frame_indices: list[int],
        step_size: int,
    ) -> list[int]:
        """Select the next batch of frames by maximum entropy gain.

        Parameters
        ----------
        selected_frame_indices : list[int]
            Currently selected frame indices in the full pool.
        step_size : int
            Number of additional frames to select.

        Returns
        -------
        list[int]
            Newly selected frame indices in decreasing order of
            information gain.
        """
        return greedy_select_frame_indices_by_entropy_gain(
            self.pool_descriptors,
            self.adapter,
            selected_frame_indices,
            step_size,
            total_frame_indices=self.trainval_indices_in_pool,
        )


#####
# Select at fully random
#####
def select_frame_indices_at_random(
    selected_frame_indices: list[int],
    num_select: int,
    total_frame_indices: list[int],
    rng: np.random.Generator,
) -> list[int]:
    """Select ``K`` frame indices at random.

    Parameters
    ----------
    selected_frame_indices : list[int]
        Indices of selected frames in structure pool (i.e, descriptors),
        respecting selection order.
    num_select : int
        Positive number of frames to select (at most the remaining pool
        size), i.e., ``K``.
    total_frame_indices : list[int]
        Indices of all selectable frames in structure pool (i.e,
        descriptors). Must be provided.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    list[int]
        Randomly selected candidate indices in the pool in random draw
        order.

    Raises
    ------
    ValueError
        If ``num_select`` is not positive, if ``selected_frame_indices``
        are not all within ``total_frame_indices``, or if ``num_select``
        exceeds the number of remaining frames.
    """
    if (
        isinstance(num_select, bool)
        or not isinstance(num_select, int)
        or num_select <= 0
    ):
        raise ValueError(
            f"num_select must be a positive integer, got {num_select!r}."
        )
    # Selected frames must all be within total frames.
    if not np.all(np.isin(selected_frame_indices, total_frame_indices)):
        raise ValueError(
            f"Selected frame indices {selected_frame_indices} are not all"
            f" within total frame indices {total_frame_indices}."
        )

    remaining = (
        np.setdiff1d(total_frame_indices, selected_frame_indices)
        .astype(int)
        .tolist()
    )
    if num_select > len(remaining):
        raise ValueError(
            f"Cannot select {num_select} frames from a pool of "
            f"{len(remaining)} remaining frames."
        )

    # Select at random without sorting so prefix checkpoints remain unbiased.
    return [int(idx) for idx in rng.choice(remaining, num_select, replace=False)]


class RandomIndicesSelector(BaseIndicesSelector):
    """Random selector that selects training frames at random.

    Parameters
    ----------
    pool_descriptors : QuestsDescriptorsStorage
        Descriptors storage for the full pool.
    trainval_indices_in_pool : list[int]
        Indices of the trainval set in the full pool.
    requested_train_ratios : list[float] | None, optional
        List of requested training ratios, by default None.
    max_train_size : int, optional
        Maximum number of training frames, by default
        ``DEFAULT_MAX_N_TRAIN``.
    seed : int | None, optional
        Random seed, by default None.
    num_selected_per_step : int | None, optional
        Frames added per step. The default is one fortieth of the largest
        requested training size, rounded down with a minimum of one.
        The random start leaves room for a ranked frame in every QUESTS
        training set of at least two frames.

    Attributes
    ----------
    pool_descriptors : QuestsDescriptorsStorage
        Descriptors storage for the full pool.
    trainval_indices_in_pool : list[int]
        Indices of the trainval set in the full pool.
    rng : np.random.Generator
        Random number generator seeded with ``seed``.
    """

    def _select_func(
        self,
        selected_frame_indices: list[int],
        step_size: int,
    ) -> list[int]:
        """Select the next batch of frames uniformly at random.

        Parameters
        ----------
        selected_frame_indices : list[int]
            Currently selected frame indices in the full pool.
        step_size : int
            Number of additional frames to select.

        Returns
        -------
        list[int]
            Randomly selected frame indices in random draw order.
        """
        return select_frame_indices_at_random(
            selected_frame_indices,
            step_size,
            total_frame_indices=self.trainval_indices_in_pool,
            rng=self.rng,
        )


SELECTOR_REGISTRY: dict[str, type[BaseIndicesSelector]] = {
    "random": RandomIndicesSelector,
    "quests": QuestsIndicesSelector,
}


def selector_class_factory(
    selection_method: str,
) -> type[BaseIndicesSelector]:
    """Return the selector class corresponding to ``selection_method``.

    Parameters
    ----------
    selection_method : str
        Name of the selection method (a key in ``SELECTOR_REGISTRY``,
        such as ``"random"`` or ``"quests"``).

    Returns
    -------
    type[BaseIndicesSelector]
        Concrete selector subclass for ``selection_method``.

    Raises
    ------
    ValueError
        If ``selection_method`` is not registered in ``SELECTOR_REGISTRY``.
    """
    try:
        return SELECTOR_REGISTRY[selection_method]
    except KeyError as exc:
        raise ValueError(
            f"Unknown train_val_split_method: {selection_method!r}. "
            f"Available methods: {sorted(SELECTOR_REGISTRY)}."
        ) from exc
