"""Per-bundle explanations of submission checks and actions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class SubmissionDecision(BaseModel):
    """Describe what submitting a bundle would do, or has done.

    Parameters
    ----------
    bundle_id : str
        Full scientific bundle identity, or the input path if loading failed.
    action : Literal["new", "retry", "resume", "submitted", "resumed", "monitor", "completed", "cancelled", "blocked", "operation_failed"]
        Previewed or completed submission action for the bundle.
    reason : str
        Explanation of the decision and, when needed, what to check next.
    attempt : str or None, default None
        Attempt directory relative to the store.
    resource : str or None, default None
        Execution profile name, absent when no profile could be selected.

    Attributes
    ----------
    bundle_id : str
        Full scientific bundle identity, or the input path if loading failed.
    action : Literal["new", "retry", "resume", "submitted", "resumed", "monitor", "completed", "cancelled", "blocked", "operation_failed"]
        ``new``, ``retry``, or ``resume`` describes a preview. ``submitted``
        and ``resumed`` mean a launch was confirmed. ``monitor``, ``completed``,
        and ``cancelled`` need no new launch. ``blocked`` means evidence or
        inputs are insufficient; ``operation_failed`` means a submission,
        collection or cleanup operation failed. The calculation itself may
        already be completed.
    reason : str
        Explanation of the decision and, when needed, what to check next.
    attempt : str or None
        Attempt directory relative to the store, absent before a first launch
        or when the input cannot be read. A retry preview identifies the
        previous attempt; after submission this identifies the new attempt.
    resource : str or None
        Execution profile name, absent when no profile could be selected.
    """

    model_config = ConfigDict(extra="forbid")

    bundle_id: str
    action: Literal[
        "new", "retry", "resume", "submitted", "resumed", "monitor",
        "completed", "cancelled", "blocked", "operation_failed",
    ]
    reason: str
    attempt: str | None = None
    resource: str | None = None
