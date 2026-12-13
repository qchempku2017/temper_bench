"""Class registry and calculation contract for experiment metrics."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar, Self, TypeVar

from temper.schemas.metrics import MetricResult
from temper.schemas.mlff_experiment_result import MLFFExperimentResult

_M = TypeVar("_M", bound="BaseMetric")


class BaseMetric(ABC):
    """Calculate one named family of measurements on a loaded experiment.

    Attributes
    ----------
    registry : dict[str, type[BaseMetric]]
        Classes indexed by their stable metadata selection names.
    """

    registry: ClassVar[dict[str, type[BaseMetric]]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[type[_M]], type[_M]]:
        """Register a calculation under a unique metadata name.

        Parameters
        ----------
        name : str
            Nonempty key used in required_metric_names.

        Returns
        -------
        Callable[[type[_M]], type[_M]]
            Class decorator that returns the registered class unchanged.

        Raises
        ------
        ValueError
            If the key is empty or already registered.
        """
        def register_class(metric: type[_M]) -> type[_M]:
            """Bind the decorated metric class to the requested registry key.

            Parameters
            ----------
            metric : type[_M]
                Concrete calculation class.

            Returns
            -------
            type[_M]
                The supplied class.
            """
            if not name.strip() or name in cls.registry:
                raise ValueError(
                    f"Invalid or duplicate metric registration: {name!r}"
                )
            cls.registry[name] = metric
            return metric

        return register_class

    @classmethod
    def from_options(cls, **options: Any) -> Self:
        """Instantiate this metric from shared analysis options.

        Subclasses with configurable parameters override this hook to select
        and validate only the keyword options they consume. The default
        implementation ignores all options and calls ``cls()``.

        Parameters
        ----------
        **options : Any
            Shared metric configuration keyword arguments passed by the
            metric factory.

        Returns
        -------
        Self
            Configured metric instance.
        """
        del options
        return cls()

    @abstractmethod
    def compute(
        self, experiment: MLFFExperimentResult
    ) -> tuple[MetricResult, ...]:
        """Calculate measurements without changing the experiment.

        Parameters
        ----------
        experiment : MLFFExperimentResult
            Checked labels, predictions and measurements from one attempt.

        Returns
        -------
        tuple[MetricResult, ...]
            Measurements with their scope, counts and physical units.

        Raises
        ------
        ValueError
            If required settings or geometry cannot define the measurement.
        """
