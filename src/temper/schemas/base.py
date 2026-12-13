"""Base Pydantic and MSONable models with deterministic identity management."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
import json
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, ClassVar, Self, cast
from uuid import UUID, uuid5

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    FiniteFloat,
    GetJsonSchemaHandler,
    JsonValue,
    PrivateAttr,
    ValidationInfo,
    model_serializer,
    model_validator,
)
from monty.json import MSONable
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from temper.utils.file_paths import validate_safe_path_component
from temper.utils.file_writing import write_json_atomically

__all__ = [
    "DomainName",
    "FiniteFloat",
    "MSONableModel",
    "ManagedIdentityModel",
    "canonical_uuid",
]


DomainName = Annotated[str, AfterValidator(validate_safe_path_component)]


class MSONableModel(BaseModel, MSONable):
    """Validate model fields and share dictionary and JSON file conversion.

    Parameters
    ----------
    **data : object
        Fields defined by the concrete subclass, validated by Pydantic.

    Notes
    -----
    from_json_file and to_json_file read and write one model per file.
    Dataset paths stored in fields retain the subclass's resolution rules;
    they are not automatically resolved against the JSON file's directory.
    """

    model_config = ConfigDict(ser_json_inf_nan="strings")

    @classmethod
    def from_json_file(
        cls, path: str | Path, *, context: dict[str, Any] | None = None,
    ) -> Self:
        """Read one model from a JSON file and validate its fields.

        Parameters
        ----------
        path : str or Path
            Input JSON path. Expands ~ and resolves relative paths against the
            working directory. The file must contain a dictionary of fields.
        context : dict[str, Any] or None, optional
            Passed to Pydantic validators, including nested models. None uses
            their defaults. For training bundles and units,
            context={"verify_files": False} permits reading settings when the
            original datasets are unavailable.

        Returns
        -------
        Self
            Validated instance of the class on which this method was called.

        Raises
        ------
        ValueError
            If JSON is malformed or fields fail model validation.
        OSError
            If the file or a dataset required by validation cannot be read.
        """
        path = Path(path).expanduser().resolve()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), context=context)

    def to_json_file(
        self, path: str | Path, *, context: dict[str, Any] | None = None,
    ) -> None:
        """Validate and atomically write this model's fields as JSON.

        Parameters
        ----------
        path : str or Path
            Destination JSON path. Expands ~ and resolves relative paths against
            the working directory. Creates missing parents and replaces an
            existing file. Stored file references are not rewritten.
        context : dict[str, Any] or None, optional
            Passed to Pydantic when revalidating the fields before saving.
            None uses the validators' defaults. Use
            context={"verify_files": False} for training settings whose original
            datasets are unavailable.

        Raises
        ------
        ValueError
            If current fields fail model validation.
        pydantic_core.PydanticSerializationError
            If a field cannot be serialized as JSON.
        OSError
            If directories cannot be created or the file cannot be written.
        """
        validated = type(self).from_dict(self.as_dict(), context=context)
        path = Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomically(path, validated.to_dict())

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        """Use Pydantic's schema generation instead of Monty's legacy hook.

        Parameters
        ----------
        core_schema : pydantic_core.CoreSchema
            Core validation schema for the model class.
        handler : pydantic.GetJsonSchemaHandler
            Pydantic handler that converts ``core_schema`` into a JSON schema.

        Returns
        -------
        pydantic.json_schema.JsonSchemaValue
            Generated JSON schema dictionary for this model.
        """
        return handler(core_schema)

    def as_dict(self) -> dict[str, Any]:
        """Return the model's serialized fields as a dictionary.

        Returns
        -------
        dict[str, Any]
            Pydantic's default Python-mode representation, including any
            field serializers. Values may require further JSON conversion.
        """
        return self.model_dump()

    def to_dict(self) -> dict[str, JsonValue]:
        """Return the model's fields as JSON-compatible values.

        Returns
        -------
        dict[str, JsonValue]
            Field values with paths and UUIDs converted to strings and nested
            models converted to dictionaries. Infinite floats are represented
            as "Infinity" or "-Infinity", preserving entropy values when read
            back through from_dict; NaN is represented as "NaN" when allowed
            by the model. No Monty class tags are added.

        Raises
        ------
        pydantic_core.PydanticSerializationError
            If a field cannot be represented as JSON.
        """
        return json.loads(self.model_dump_json())

    @classmethod
    def from_dict(
        cls, d: dict[str, Any], *, context: dict[str, Any] | None = None,
    ) -> Self:
        """Validate a dictionary and construct an instance of this class.

        Parameters
        ----------
        d : dict[str, Any]
            Field values to validate using this model's schema.
        context : dict[str, Any] or None, optional
            Passed to Pydantic validators, including nested models. None uses
            their defaults. For training bundles and units,
            context={"verify_files": False} skips checks on source datasets.

        Returns
        -------
        Self
            Validated model, with field defaults applied where appropriate.

        Raises
        ------
        pydantic.ValidationError
            If required values are absent or violate the model's constraints.
        """
        return cls.model_validate(d, context=context)


def canonical_uuid(namespace: UUID, payload: Any) -> UUID:
    """Return a deterministic UUIDv5 for a JSON-compatible payload.

    Compact, key-sorted JSON is used as the UUID name so identity does
    not depend on dictionary insertion order or presentation-only
    whitespace. Callers are responsible for normalizing collections
    whose order is not semantically significant before passing them
    here.

    Parameters
    ----------
    namespace : uuid.UUID
        UUIDv5 namespace identifier for the domain schema.
    payload : Any
        JSON-serializable data structure without NaN or infinite floats.

    Returns
    -------
    uuid.UUID
        Deterministic version-5 UUID derived from ``namespace`` and the
        canonical JSON representation of ``payload``.

    Raises
    ------
    TypeError
        If ``payload`` contains objects that are not JSON-serializable.
    ValueError
        If ``payload`` contains NaN or infinite floating-point values.
    """
    canonical_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return uuid5(namespace, canonical_payload)


class ManagedIdentityModel(MSONableModel):
    """MSONable model with a stored, content-derived identity lifecycle.

    Subclasses declaratively specify the stored identity field, UUIDv5
    namespace, payload schema, and identity-source attribute paths.
    Dotted paths select nested attributes. The base class constructs the
    canonical payload, verifies or initializes the ID, serializes it as
    a UUID string, and regenerates it after validated source-field
    reassignment.

    Model-wide consistency checks that must precede identity
    verification belong in :meth:`_validate_before_identity`.
    Managed-identity subclasses must not add independent
    ``mode="after"`` or ``mode="wrap"`` model validators, because their
    ordering relative to this inherited finalizer would be unclear.

    Parameters
    ----------
    **data : object
        Fields defined by the concrete subclass. If the managed identity field
        is omitted or ``None``, it is computed and assigned during validation;
        if provided, it is verified against the computed identity.
    """

    model_config = ConfigDict(validate_assignment=True)

    _identity_initialized: bool = PrivateAttr(default=False)
    _IDENTITY_FIELD_NAME: ClassVar[str]
    _IDENTITY_SOURCE_FIELDS: ClassVar[tuple[str, ...]]
    _IDENTITY_SOURCE_NORMALIZERS: ClassVar[dict[str, Callable[[Any], Any]]] = (
        {}
    )
    _IDENTITY_NAMESPACE: ClassVar[UUID]
    _IDENTITY_SCHEMA: ClassVar[str]
    _IDENTITY_LABEL: ClassVar[str]

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Validate a subclass's declarative identity configuration.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to Pydantic's subclass initializer.

        Raises
        ------
        TypeError
            If the subclass overrides ``_finalize_managed_identity``, declares
            incompatible model validators, or defines an invalid identity field,
            namespace, schema, source path tuple, or normalizer mapping.
        """
        super().__pydantic_init_subclass__(**kwargs)

        if "_finalize_managed_identity" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must not override _finalize_managed_identity;"
                " override _validate_before_identity instead."
            )
        incompatible_validators = [
            name
            for name, decorator in (
                cls.__pydantic_decorators__.model_validators.items()
            )
            if name != "_finalize_managed_identity"
            and decorator.info.mode in {"after", "wrap"}
        ]
        if incompatible_validators:
            raise TypeError(
                f"{cls.__name__} declares model validators that may run after "
                "managed identity finalization: "
                f"{sorted(incompatible_validators)!r}. Move those checks to "
                "_validate_before_identity."
            )

        identity_field = getattr(cls, "_IDENTITY_FIELD_NAME", None)
        if not isinstance(identity_field, str) or identity_field not in cls.model_fields:
            raise TypeError(
                f"{cls.__name__}._IDENTITY_FIELD_NAME must name an existing "
                f"model field, got {identity_field!r}."
            )
        identity_namespace = getattr(cls, "_IDENTITY_NAMESPACE", None)
        if not isinstance(identity_namespace, UUID):
            raise TypeError(
                f"{cls.__name__}._IDENTITY_NAMESPACE must be a UUID."
            )
        identity_schema = getattr(cls, "_IDENTITY_SCHEMA", None)
        if not isinstance(identity_schema, str) or not identity_schema:
            raise TypeError(
                f"{cls.__name__}._IDENTITY_SCHEMA must be a non-empty string."
            )
        identity_label = getattr(cls, "_IDENTITY_LABEL", None)
        if not isinstance(identity_label, str) or not identity_label:
            raise TypeError(
                f"{cls.__name__}._IDENTITY_LABEL must be a non-empty string."
            )

        sources = getattr(cls, "_IDENTITY_SOURCE_FIELDS", None)
        if not isinstance(sources, tuple) or not sources:
            raise TypeError(
                f"{cls.__name__}._IDENTITY_SOURCE_FIELDS must be a non-empty"
                " tuple."
            )
        if len(set(sources)) != len(sources):
            raise TypeError(
                f"{cls.__name__}._IDENTITY_SOURCE_FIELDS contains duplicates."
            )

        for source in sources:
            if (
                not isinstance(source, str)
                or not source
                or any(
                    not segment.isidentifier() for segment in source.split(".")
                )
            ):
                raise TypeError(
                    f"Invalid identity source path {source!r} on"
                    f" {cls.__name__}."
                )
            root = source.split(".", 1)[0]
            if root not in cls.model_fields:
                raise TypeError(
                    f"Identity source {source!r} on {cls.__name__} starts with"
                    f" missing model field {root!r}."
                )
            if root == identity_field:
                raise TypeError(
                    f"Managed identity field {identity_field!r} cannot be one"
                    f" of {cls.__name__}._IDENTITY_SOURCE_FIELDS."
                )

        for source in sources:
            prefix = f"{source}."
            if any(other.startswith(prefix) for other in sources):
                raise TypeError(
                    f"Identity source {source!r} on {cls.__name__} overlaps a "
                    "more specific source path."
                )

        undeclared_normalizers = set(cls._IDENTITY_SOURCE_NORMALIZERS) - set(
            sources
        )
        if undeclared_normalizers:
            raise TypeError(
                f"{cls.__name__} declares normalizers for non-source paths: "
                f"{sorted(undeclared_normalizers)!r}."
            )
        if not all(
            callable(value)
            for value in cls._IDENTITY_SOURCE_NORMALIZERS.values()
        ):
            raise TypeError(
                f"Every {cls.__name__} identity-source normalizer must be"
                " callable."
            )

    @staticmethod
    def _identity_json_value(value: Any) -> Any:
        """Convert a selected source value to deterministic JSON-compatible data.

        Parameters
        ----------
        value : Any
            Source attribute value extracted from the model.

        Returns
        -------
        Any
            JSON-compatible representation with nested Pydantic models dumped
            in JSON mode, UUIDs and Paths converted to strings, Enums unwrapped,
            and lists/tuples converted to lists.

        Raises
        ------
        TypeError
            If ``value`` is an unordered ``set`` or ``frozenset`` without an
            explicit normalizer.
        """
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if isinstance(value, (UUID, Path)):
            return str(value)
        if isinstance(value, Enum):
            return ManagedIdentityModel._identity_json_value(value.value)
        if isinstance(value, dict):
            return {
                key: ManagedIdentityModel._identity_json_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [
                ManagedIdentityModel._identity_json_value(item)
                for item in value
            ]
        if isinstance(value, (set, frozenset)):
            raise TypeError(
                "Unordered identity sources require an explicit normalizer."
            )
        return value

    def _resolve_identity_source(self, source: str) -> Any:
        """Resolve one declared dotted attribute path on this model.

        Parameters
        ----------
        source : str
            Dotted attribute path relative to ``self``.

        Returns
        -------
        Any
            Attribute value resolved along ``source``.

        Raises
        ------
        TypeError
            If any segment along ``source`` cannot be resolved via ``getattr``.
        """
        value: Any = self
        traversed: list[str] = []
        for segment in source.split("."):
            traversed.append(segment)
            try:
                value = getattr(value, segment)
            except AttributeError as error:
                raise TypeError(
                    f"Identity source {source!r} on {type(self).__name__}"
                    f" cannot resolve {'.'.join(traversed)!r}."
                ) from error
        return value

    def _identity_payload(self) -> dict[str, Any]:
        """Build the canonical payload from declared identity-source paths.

        Returns
        -------
        dict[str, Any]
            Nested dictionary containing ``"identity_schema"`` and all
            normalized, JSON-compatible identity-source values.

        Raises
        ------
        TypeError
            If an identity source path cannot be resolved or conflicts with
            another source path.
        """
        payload: dict[str, Any] = {"identity_schema": self._IDENTITY_SCHEMA}
        for source in self._IDENTITY_SOURCE_FIELDS:
            value = self._resolve_identity_source(source)
            normalizer = self._IDENTITY_SOURCE_NORMALIZERS.get(source)
            if normalizer is not None:
                value = normalizer(value)
            value = self._identity_json_value(value)

            # Unpacks segmented payload into nested dict.
            target = payload
            segments = source.split(".")
            for segment in segments[:-1]:
                nested = target.setdefault(segment, {})
                if not isinstance(nested, dict):
                    raise TypeError(
                        f"Identity source {source!r} conflicts with another "
                        f"source on {type(self).__name__}."
                    )
                target = nested
            target[segments[-1]] = value

        return payload

    def _validate_before_identity(self, info: ValidationInfo) -> None:
        """Run subclass-specific model checks before finalizing identity.

        Subclasses may override this ordinary method instead of
        declaring a ``mode="after"`` model validator. They should raise
        ``ValueError`` for invalid model-wide state and must not
        initialize the identity directly.

        Parameters
        ----------
        info : ValidationInfo
            Pydantic validation info carrying optional validation ``context``.

        Raises
        ------
        ValueError
            If subclass-specific model invariants are violated.
        """

    def _compute_identity(self) -> UUID:
        """Compute this model's deterministic UUIDv5 identity.

        Returns
        -------
        uuid.UUID
            Deterministic UUIDv5 computed from ``_IDENTITY_NAMESPACE`` and
            :meth:`_identity_payload`.
        """
        return canonical_uuid(
            self._IDENTITY_NAMESPACE, self._identity_payload()
        )

    def _initialize_or_verify_identity(self) -> Self:
        """Initialize a missing identity or verify a serialized one once.

        Returns
        -------
        Self
            This model instance with its managed identity field populated and
            marked initialized.

        Raises
        ------
        ValueError
            If a pre-populated identity does not match the computed identity.
        """
        identity = getattr(self, self._IDENTITY_FIELD_NAME)
        if self._identity_initialized and identity is not None:
            return self

        expected = self._compute_identity()
        if identity is not None and identity != expected:
            raise ValueError(
                f"{self._IDENTITY_FIELD_NAME} {identity} does not match "
                f"{self._IDENTITY_LABEL} contents; expected {expected}."
            )
        object.__setattr__(self, self._IDENTITY_FIELD_NAME, expected)
        object.__setattr__(self, "_identity_initialized", True)
        return self

    @classmethod
    def _identity_source_roots(cls) -> frozenset[str]:
        """Return top-level fields whose reassignment invalidates identity.

        Returns
        -------
        frozenset[str]
            Top-level field names extracted from ``_IDENTITY_SOURCE_FIELDS``.
        """
        return frozenset(
            source.split(".", 1)[0] for source in cls._IDENTITY_SOURCE_FIELDS
        )

    def __setattr__(self, name: str, value: Any) -> None:
        """Regenerate the stored identity after validated field reassignment.

        Parameters
        ----------
        name : str
            Attribute or field name being assigned.
        value : Any
            New value for the attribute or field.

        Raises
        ------
        AttributeError
            If the caller attempts to assign directly to the system-managed
            identity field after initialization.
        pydantic.ValidationError
            If the new field value fails field or model-wide validation; the
            previous field value and identity are restored on failure.
        """
        initialized = getattr(self, "_identity_initialized", False)
        if initialized and name == self._IDENTITY_FIELD_NAME:
            raise AttributeError(
                f"{self._IDENTITY_FIELD_NAME} is system-managed and cannot be"
                " assigned."
            )
        if not initialized or name not in self._identity_source_roots():
            super().__setattr__(name, value)
            return

        old_value = getattr(self, name)
        old_identity = getattr(self, self._IDENTITY_FIELD_NAME)
        object.__setattr__(self, self._IDENTITY_FIELD_NAME, None)
        try:
            super().__setattr__(name, value)
        except Exception:
            object.__setattr__(self, name, old_value)
            object.__setattr__(self, self._IDENTITY_FIELD_NAME, old_identity)
            raise

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
        context: dict[str, Any] | None = None,
    ) -> Self:
        """Return a validated copy with identity regenerated from its contents.

        Parameters
        ----------
        update : Mapping[str, Any] or None, optional
            Mapping of field names to replacement values for the new copy.
            Frozen fields, including recorded dataset checksums, cannot
            be replaced. Construct a new record from a new split instead.
            Any explicit entry for the managed identity field is ignored so
            identity is always recalculated from the updated contents.
        deep : bool, optional
            If ``True``, deep-copy field values before validating the new
            instance. Defaults to ``False``.
        context : dict[str, Any] or None, optional
            Optional Pydantic validation context passed to
            ``model_validate``.

        Returns
        -------
        Self
            Validated copy of this model with an updated deterministic
            identity.

        Raises
        ------
        pydantic.ValidationError
            If the updated field values violate model validation rules.
        ValueError
            If an update would replace a frozen field.
        """
        data = self.model_dump(
            mode="python",
            exclude={self._IDENTITY_FIELD_NAME},
        )
        if deep:
            data = copy.deepcopy(data)
        if update:
            for name in update:
                field = type(self).model_fields.get(name)
                if field is not None and field.frozen:
                    raise ValueError(f"Cannot replace the recorded {name}.")
            updates = {
                key: copy.deepcopy(value) if deep else value
                for key, value in update.items()
                if key != self._IDENTITY_FIELD_NAME
            }
            data.update(updates)
        cls = type(self)
        result = cls.model_validate(data, context=context)
        return cast(Self, result)

    @model_serializer(mode="wrap")
    def serialize_managed_identity(self, handler: Any) -> dict[str, Any]:
        """Serialize the managed identity as a standard UUID string.

        Parameters
        ----------
        handler : Any
            Pydantic inner model serializer callable.

        Returns
        -------
        dict[str, Any]
            Serialized field mapping with the managed identity converted to its
            canonical string form when present.
        """
        data = handler(self)
        identity = data.get(self._IDENTITY_FIELD_NAME)
        if identity is not None:
            data[self._IDENTITY_FIELD_NAME] = str(identity)
        return data

    @model_validator(mode="before")
    @classmethod
    def load_monty_identity(cls, data: Any) -> Any:
        """Accept the managed UUID in Monty's tagged-dictionary format.

        Parameters
        ----------
        data : Any
            Raw input mapping or object passed to model validation.

        Returns
        -------
        Any
            Input mapping with any Monty-encoded UUID dictionary for the
            managed identity field unwrapped to its string representation.
        """
        if not isinstance(data, dict):
            return data
        value = data.get(cls._IDENTITY_FIELD_NAME)
        if isinstance(value, dict) and value.get("@module") == "uuid":
            data = dict(data)
            data[cls._IDENTITY_FIELD_NAME] = value.get("string", value)
        return data

    @model_validator(mode="after")
    def _finalize_managed_identity(self, info: ValidationInfo) -> Self:
        """Run model-wide checks, then initialize or verify the managed ID.

        Parameters
        ----------
        info : ValidationInfo
            Pydantic validation info forwarded to
            :meth:`_validate_before_identity`.

        Returns
        -------
        Self
            Validated model instance with its managed identity initialized or
            verified.

        Raises
        ------
        ValueError
            If :meth:`_validate_before_identity` or identity verification
            fails.
        """
        self._validate_before_identity(info)
        return self._initialize_or_verify_identity()
