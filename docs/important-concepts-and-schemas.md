# Important concepts and schemas

[Back to the project overview](../README.md) · [Raw data format and grouping](raw-data-format.md) · [Data splitting](data-splitting.md) · [Roadmap](roadmap.md)

TEMPER's implemented workflow turns labeled source structures into reproducible exported datasets, portable MLFF experiment bundles, managed local or remote execution attempts, and local scientific metrics. It deliberately separates **data identity and provenance** from the atomic structures themselves: metadata records describe source files, split records store lightweight frame references, export materializes those references into `extxyz`, and MLFF bundles keep referring to the exported files until an explicit local write. This guide explains the objects at each layer and the relationships between them.

## Workflow at a glance

| Stage | Main representation | Contains | Produces / enables |
| --- | --- | --- | --- |
| Source domain | A directory with `metadata.json` and top-level `.extxyz` files | Labeled ASE-readable frames plus human-authored metadata | One [`InfoEntry`](../src/temper/schemas/info.py) per source file |
| Grouping | [`GroupedDomain`](../src/temper/schemas/group.py) | Domain inventory, grouping strategy, and a mapping from group names to source filenames | One ordered frame pool per group |
| Splitting | [`SplitGroup`](../src/temper/schemas/split.py) | Provenance, one train/validation trajectory, own-group test references, and cross-test assignments | Nested checkpoints for one group and repeat |
| Reconstruction / export | [`FrameReferenceResolver`](../src/temper/splitting/io.py) and exported `.extxyz` files | Reconstructed labeled frames | Fine-tuning [`TrainingUnit`](../src/temper/schemas/train_unit.py) records plus one zero-shot unit per split group |
| MLFF specification / bundling | `MLFFSpec` and `MLFFTrainBundle` | One versioned model bundle paired with exactly one TrainingUnit | A self-contained local folder written through `write_submit_folder()` |
| Execution & analysis | `JobRecord`, `MLFFExperimentManifest`, and `ExperimentMetrics` | Attempt history, prediction manifests, and verified error/timing records | Reproducible local/remote runs and JSONL benchmark metrics |

```text
Domain directory
  ├─ metadata.json + source .extxyz files
  └─ InfoEntry (one per file)
          │
          ▼
GroupedDomain (one per configured grouping strategy)
  └─ groups: group name → source filenames
          │
          ▼
SplitGroup (one group × one repeat)
  ├─ test_set: FrameReference[]
  └─ TrainValSplitTrajectory
       └─ nested train checkpoints → train / validation references
          │
          ▼
reference resolution and extxyz export
          │
          ▼
TrainingUnit records (fine-tuning checkpoints plus zero-shot evaluation)
          │
          ▼
TrainingUnit × MLFFSpec → MLFFTrainBundle
          │
          ▼
local self-contained submit folder → local/remote execution → results.json → metrics.jsonl
```

## 1. Domain source data and `InfoEntry`

A **domain** is a single directory below the data root. It holds top-level `.extxyz` source files and a `metadata.json` file. The domain name is part of every later frame identity. The required layout and metadata contract are described in [Raw data format and grouping](raw-data-format.md).

An [`InfoEntry`](../src/temper/schemas/info.py) is the inventory record for **one source `.extxyz` file**, not for one individual frame. It combines human-authored provenance with facts detected from the file:

- Required authored identity/context fields are `name`, `source`, `domain`, `filename`, and `system_type`.
- Optional descriptive/provenance fields include the description, first-principles software and settings, theory level, structure-generation method, and additional information. Missing optional values emit warnings.
- [`InfoEntry.from_extxyz`](../src/temper/schemas/info.py) derives `domain` and `filename` from the source path, uses the filename stem as the default `name` if none is provided, and inventories systems, frame counts, atom counts, formulas, stress availability, and other properties. Passing user-provided overrides for auto-detected fields raises a `ValueError`.
- For this inventory, a dpdata-like *system* is inferred by the pair of atom count and Hill-formula composition. It is an inventory concept, distinct from both a source file and a later data group.

[`load_info_entries_from_datadir`](../src/temper/schemas/info.py) reads the metadata `info` list, checks that its number of entries equals the number of top-level `.extxyz` files, and uses metadata `filename` values to establish source-file order. It then reconstructs each entry from the corresponding source file. Consequently, `InfoEntry` remains a file-level description backed by the current source tree.

## 2. Grouping: `GroupedDomain` and its constituent representations

Grouping answers: **which source files should be pooled before making a split?** [`partition_domain_into_groups`](../src/temper/grouping/group.py) reads the `groupings` specifications from a domain's metadata and returns one [`GroupedDomain`](../src/temper/schemas/group.py) for each specification. It reuses previously loaded `InfoEntry` objects when processing additional specifications.

A `GroupedDomain` contains these related group-level representations:

| Representation | Level | Meaning |
| --- | --- | --- |
| `info_entries: list[InfoEntry]` | domain / source-file inventory | The full per-file inventory from which groups are formed. |
| `grouping_strategy: str` | grouping definition | The registered strategy used to partition the source filenames. |
| `groups: dict[str, list[str]]` | group | A group name mapped to the `.extxyz` filenames that belong in its split pool. Each filename is validated to be a safe relative `.extxyz` path. |
| `FrameReference` pool | group / frame | The concrete, ordered, reference-only frame identities derived from every file assigned to a group. |
| `add_extra_cross_tests` and `specify_cross_tests` | group-to-group testing policy | Recorded policy inputs for extra tests; the splitter's implemented behavior is described below. |

The registered filename-based strategies are defined in [`GROUPING_STRATEGIES`](../src/temper/grouping/strategies.py): one group per file, explicit groups, all files together, regex/property-based grouping, and NEB generalization grouping. See [Raw data format and grouping](raw-data-format.md) for the metadata syntax and strategy details.

[`GroupedDomain.load_frame_references_in_groups`](../src/temper/schemas/group.py) turns each grouped filename into zero-based frame identities. For each source file in a group, it reads the `InfoEntry` inventory's total frame count and creates one [`FrameReference`](../src/temper/schemas/frame_reference.py) per frame index, returning a dictionary mapping each group name to its ordered list of `FrameReference` objects.

### Cross-test assignments

A `SplitGroup` retains its own group's holdout set separately from extra tested groups. In the current splitter, `specify_cross_tests`, when present, takes precedence over `add_extra_cross_tests` and is used as the explicit mapping after each source group's self-reference is removed and its targets are deduplicated. Without that mapping, `add_extra_cross_tests=True` assigns every group every other group as an extra test group (sorted alphabetically), while `add_extra_cross_tests=False` assigns none. Extra group datasets are added only during export when requested; they are never merged into the split's own `test_set`. See the [implemented cross-test behavior](raw-data-format.md#implemented-cross-test-behavior) for the source-data perspective.

## 3. Splitting: references, trajectories, and repeats

[`split_grouped_domain`](../src/temper/splitting/split.py) performs the split for every group and every configured repeat. [`SplitConfig`](../src/temper/schemas/split.py) supplies the source and output roots, selected domains, repeat count, a reproducible base seed, test ratio, requested training ratios, maximum training size, train/validation method, export options, and [`QuestsAdapterConfig`](../src/temper/schemas/quests_adapter.py). The base seed deterministically derives and persists separate per-repeat seed lists for the two partitioning stages; explicitly loaded lists are reused unchanged.

For each `(group, repeat_id)` pair, the implementation first makes a seeded random train+validation versus test partition. Its own-group test size is `round(pool_size * test_ratio)` using Python's built-in rounding. It computes QUESTS descriptors for the whole group, then selects training frames from the train+validation partition using either `random` or `quests`. The result is one [`SplitGroup`](../src/temper/schemas/split.py), not a separate split object per requested training size.

### `FrameReference`: the persistent frame identity

A [`FrameReference`](../src/temper/schemas/frame_reference.py) contains only:

1. `domain` — a non-empty domain name;
2. `filename` — a safe, relative `.extxyz` path beneath that domain; and
3. `frame_index` — a nonnegative, zero-based index in that source file.

It stores no `ase.Atoms` object and no descriptor. Its `identity` tuple is `(domain, filename, frame_index)`, which schemas use for duplicate and overlap checks. This is the common unit that connects source data, group pools, train/validation selections, and tests.

### `TrainValSplitTrajectory`: one ordered, nested selection

A [`TrainValSplitTrajectory`](../src/temper/schemas/split.py) represents the single train/validation selection trajectory within one `SplitGroup`. Both supported methods use the same structure:

- `requested_train_sizes` is a non-empty, strictly increasing tuple of positive checkpoint sizes.
- `selected_frames` is ordered. At checkpoint `i`, its prefix of length `requested_train_sizes[i]` is the training set.
- `additional_trainval_frames` contains train+validation frames that were not selected up to the largest requested training size.
- Validation at checkpoint `i` is the remaining `selected_frames` suffix followed by `additional_trainval_frames`.

The checkpoints are therefore **nested**: a smaller training set is an ordered prefix of every later one, and all checkpoints share the same test set. [`get_train_set`](../src/temper/schemas/split.py) and [`get_val_set`](../src/temper/schemas/split.py) expose these reference lists. A required non-`None` trajectory seed records the selector's randomized initialization; random selection also uses it at later increments.

The optional [`EntropyProfile`](../src/temper/schemas/entropy.py) records ordered QUESTS entropy points for selection steps. A point can cover multiple selected frames, so profile points do not necessarily coincide one-for-one with requested training checkpoints. Cumulative entropy and information gain may be signed infinite when QUESTS kernel values underflow, allowing a warned selection to continue and be persisted; `NaN` is rejected. Neither quantity is constrained to be nonnegative or monotonic because of the QUESTS quantities represented.

### `SplitGroup`: provenance for a group-repeat result

[`SplitGroup`](../src/temper/schemas/split.py) is the persisted top-level result for one group and one repeat. It includes:

- identity/provenance: `domain`, `grouping_strategy`, `group_name`, and nonnegative `repeat_id`;
- `test_set`: references held out from the current group only;
- `extra_tested_groups`: names of other groups designated for additional testing;
- `required_metric_names`: domain-wide metric registry names propagated to every exported `TrainingUnit`;
- split configuration evidence: `test_ratio` and `trainval_test_split_seed`;
- exactly one `train_val_split_trajectory`; and
- optional `quests_adapter_config`, which preserves descriptor, entropy, device, and reproducibility settings used for QUESTS work. It can be `None` for older or unevaluated persisted schemas.

A repeat is an independent train+validation/test split of the same group, indexed by `repeat_id`. Repeats are orthogonal to checkpoints: each repeat has one trajectory with many nested checkpoints. The schema checks that all train, validation, and test references have the declared domain, do not duplicate one another, and that the test-set size matches the requested ratio calculation.

Every `SplitGroup` stores a system-managed `split_id`. This deterministic UUIDv5 fingerprints the materialized split definition, including its provenance, frame membership, repeat, and QUESTS configuration, but excluding the derived entropy profile. A serialized ID is verified once when loaded and then reused. Validated reassignment of an identity-defining field regenerates it; tuple-backed reference collections prevent undetected `append`-style mutation and can be replaced as whole fields. Cross-test group order is normalized because it is not semantically significant.

## 4. Reference-based persistence and reconstruction

The principal split schemas derive from [`MSONableModel`](../src/temper/schemas/base.py), which combines Pydantic validation with Monty-compatible dictionaries. Identity-bearing aggregate roots use its `ManagedIdentityModel` child, which centralizes stored-ID verification, assignment regeneration, and validated copying. Use the inherited `to_json_file(path)` and `from_json_file(path)` methods to save and load one model. JSON lists of models use `monty.serialization.dumpfn` and `loadfn`. Persisted grouping/split information is compact because it records metadata and references rather than embedding source structures or computed descriptors.

### Developing a `ManagedIdentityModel` subclass

A new persisted aggregate with a managed identity should declare the UUID field as a normal Pydantic field and configure the identity lifecycle through class variables:

```python
class ExampleRecord(ManagedIdentityModel):
    _IDENTITY_FIELD_NAME = "example_id"
    _IDENTITY_SOURCE_FIELDS = (
        "domain",
        "nested_record.method",
    )
    _IDENTITY_NAMESPACE = UUID("...")
    _IDENTITY_SCHEMA = "temper.example-record.v1"
    _IDENTITY_LABEL = "example record"

    domain: str
    nested_record: NestedRecord
    example_id: UUID | None = None
```

`_IDENTITY_SOURCE_FIELDS` accepts simple field names and dotted attribute paths. The base class builds the nested canonical payload, derives which top-level assignments invalidate the ID, verifies a loaded ID, computes a missing ID, and serializes the managed UUID as a string. Give each logical schema its own fixed namespace and increment `_IDENTITY_SCHEMA` only when intentionally changing identity semantics. Declare only the required nested trajectory fields rather than their containing model when derived or presentation-only fields must be excluded.

If a source collection has schema-specific equivalence rules, declare the smallest necessary callable in `_IDENTITY_SOURCE_NORMALIZERS`. For example, `SplitGroup.extra_tested_groups` is sorted and deduplicated because cross-test order is not meaningful. Ordered frame collections are not normalized this way because their order is part of their identity.

There is one required validation convention. Do not add an independent `@model_validator(mode="after")` or `mode="wrap"` validator to a `ManagedIdentityModel` subclass, and do not override `_finalize_managed_identity`. Override `_validate_before_identity()` for cross-field or model-wide checks instead, raising `ValueError` for invalid state. The inherited `_finalize_managed_identity` validator calls that hook first and only then verifies or generates the ID. Field validators and `mode="before"` model validators remain appropriate for parsing and individual-field normalization. The base class rejects incompatible validator declarations when a subclass is created, preventing identity from being finalized before subclass consistency checks have completed.

To use a persisted reference later, [`FrameReferenceResolver`](../src/temper/splitting/io.py) resolves it as `root_path / domain / filename`. It validates the domain and resolved path boundaries, reads a source `.extxyz` file at most once for the resolver's lifetime, checks frame bounds, and verifies that each loaded frame has energy and forces labels. Reconstruction preserves reference order; cached source frames can be shared, so callers should treat them as read-only. The helpers [`load_frames_from_references`](../src/temper/splitting/io.py), [`load_frames_test`](../src/temper/splitting/io.py), and [`load_frames_train_validation`](../src/temper/splitting/io.py) provide the corresponding operations.

This design makes a split reproducible only relative to the source data tree and its path convention. Keep the source files available under the same domain/relative-filename structure when reconstructing a saved split.

## 5. Export and `TrainingUnit`

[`write_all_sets_in_split_group_to_extxyz`](../src/temper/splitting/io.py) materializes every requested training checkpoint from one `SplitGroup`. It writes one training file per checkpoint, optionally writes each non-empty validation file, writes the current group's test file, and can include exported tests from its assigned extra groups. Names are deterministic and writes atomically replace generated artifacts.

Each returned [`TrainingUnit`](../src/temper/schemas/train_unit.py) is a persisted benchmark data unit describing the datasets required for either one fine-tuning-and-evaluation experiment or one zero-shot evaluation experiment:

- Dataset shape is authoritative. A non-`None` `train_set` makes the unit `finetune` and requires positive training frame and atom counts. A `None` `train_set` makes it `zeroshot` and requires zero training counts, no validation file, and zero validation counts.
- `unit_type` is a read-only runtime property derived from that shape. It is not a serialized field and cannot disagree with the persisted dataset references.
- A fine-tuning unit points to one training `.extxyz` file, an optional validation file, and the evaluation files in `test_sets`. A zero-shot unit points only to the evaluation files.
- `test_set_group_names` maps each test filename to the group it evaluates. `required_metric_names` carries the domain-wide selection from the parent `SplitGroup`. `dataset_stress` maps each original dataset filename to its verified stress availability. Call `unit.has_stress(filename)` to read it locally or in a packaged job.
- Frame and atom counters describe train, validation, and aggregate test data. Test totals cover every file in `test_sets`.
- Every unit records the producing `split_id` and a system-managed deterministic `training_unit_id`; referenced files must exist beneath `root_path / domain` and use the `.extxyz` extension.

For a `SplitGroup` with `N` requested training checkpoints, export returns the `N` fine-tuning units in checkpoint order followed by one zero-shot unit. All `N + 1` records share the split's own test file and any configured cross-group test files, including identical aggregate test counts. Zero-shot support creates no empty train/validation placeholders and performs no additional dataset export.

The `training_unit_id` identifies the split and the files used in one
experiment. When a new split is exported, `TrainingUnit` calculates
`dataset_sha256`, a read-only mapping from each filename to the SHA-256
checksum of the entire file. Those values contribute to the ID under
`temper.training-unit.v1`. The file contents, training size and filename
matter. The location of `root_path` is excluded from the ID. Packaged
experiments still need the originals at their recorded locations for analysis.

Local loading, saving and packaging check the recorded checksums. For a
list of units, `load_training_units(path)` checks shared files once per call.
Packaging also checks the bytes it copies. For inspection on a machine
without the originals, `context={"verify_files": False}` preserves the
recorded checksums without reading the data.

Keep exported files unchanged. For a data correction, [start from the
original domain](data-splitting.md#keeping-a-split-for-later-use). For new
model settings, [build a new bundle with the same unit](mlff-bundles.md#model-parameter-overrides).
Use a new specification instead of editing a nested dictionary in place.
`ManagedIdentityModel` cannot observe in-place edits to nested dictionaries
or changes to files between operations.

## 6. Local MLFF specifications and bundles

An [`MLFFSpec`](../src/temper/schemas/mlff_spec.py) persists a plain-string MLFF family, pinned implementation versions, content-addressed local pretrained files, optional native `training_parameters`, flat Calculator `testing_parameters`, and a required `MLFFFileLayout` in `file_layout`, without containing TrainingUnit data. Builders copy their backend-specific filenames into this layout when constructing the specification. The bundle writer then uses the saved names to package inputs and populate `MLFFBundleFiles`, without looking up a builder or runtime adapter. Its version-1 deterministic identity excludes relocatable source paths and packaging filenames while including artifact keys and hashes. Local file references are defined in `temper.schemas.artifact`; per-dataset prediction metadata uses `temper.schemas.MLFFEvaluationManifest`.

An [`MLFFTrainBundle`](../src/temper/schemas/mlff_train_bundle.py) pairs exactly one TrainingUnit with one MLFFSpec. Its `unit_type` is derived from the nested TrainingUnit rather than stored again. Constructing or serializing a bundle does not copy the potentially large exported datasets.

`TrainingUnit` caches stress availability after dataset inspection; the writer records it in the portable bundle. `write_submit_folder()` copies inputs and writes `bundle.json` with relative file mappings, format/runtime versions, and a small launcher. Configs and training scripts are generated during runtime preparation. A different remote TEMPER release emits a warning; schema validation determines whether the record can load. Adapters supply native file contents to the runner and perform backend-dependent preparation and training at runtime; the runner invokes the common ASE evaluator. Runtime preparation restores missing configs while preserving existing files. No Python runtime or schema files are copied. The runtime uses packaged paths, while original dataset/spec identities remain intact. Cross-group test datasets produce separate standardized prediction files.

See [Local MLFF specifications and submit bundles](mlff-bundles.md) for the public construction API, identity rules, pinned integrations, fixed copy behavior, runtime contract, prediction format, and package-specific limitations.

Packaging returns `(submit_directory, packaged_bundle)`. The second value matches
`bundle.json` and leaves the original local bundle unchanged. Its populated
`files` field describes the copied `pretrained_model`, `training_input_files`,
`training_output_files`, `test_input_files`, `test_output_files`, and an optional
temporary `evaluation_model`. Every path is relative to the bundle root, and an
output's recorded location does not mean it already exists. The fine-tuned model
is recorded as `training_output_files["trained_model"]`. DeepMD's temporary
evaluation export is removed after evaluation. Bundle schema version 1 uses
these fields.

## Shared utilities

Shared helpers live in `temper.utils`, grouped by their purpose:

| Module | Responsibility |
| --- | --- |
| `file_paths` | Validate relative filenames and path components, resolve paths inside bundles, and normalize long paths on Windows |
| `file_hashing` | Calculate SHA-256 hashes, cache them within an operation, and verify copied bytes |
| `file_writing` | Write JSON atomically and coordinate writers with file locks |
| `extxyz` | Read and validate extxyz metadata without loading complete datasets |
| `dataset_sizes` | Convert requested training ratios into frame counts |
| `cuda` | Check CUDA availability and obtain a PyTorch device name |
| `defaults` | Read environment-configurable and fixed built-in defaults |

Import helpers directly from the relevant module:

```python
from temper.utils.file_paths import resolve_path_in_bundle
from temper.utils.file_hashing import file_sha256
```

`temper.utils.__init__` does not re-export functions or import optional backends.
The shared helpers do not import schemas, pipelines or job-management modules;
those modules depend on the utilities. CUDA helpers import PyTorch only when
called, so importing utilities does not require a GPU environment.

Job-specific operations, including choosing downloaded outputs, locating a
job's bundle and allocating attempt directories, remain in `job_management`.

## Implemented scope versus roadmap

The implemented Python API and split CLI cover metadata loading, grouping,
repeatable splitting, QUESTS-backed selection, reconstruction, and content-hashed
`extxyz` export. The MLFF API creates model bundles and portable folders;
folder writing does not execute the calculation. [Remote jobs](remote-jobs.md)
provides Slurm/PBS/Bohrium submission, persistent JSON attempt records,
synchronization, explicit retries and verified result retrieval/cleanup.
[Computing metrics](metrics.md) describes the timing and model-error analysis.

## Further reading

- [Project overview](../README.md) — implemented workflow and scope.
- [Raw data format and grouping](raw-data-format.md) — domain layout, `metadata.json`, `InfoEntry`, grouping strategies, and cross-test configuration.
- [Data splitting](data-splitting.md) — public Python workflow, configuration, reconstruction, export, and QUESTS backend details.
- [Local MLFF bundles](mlff-bundles.md) — local MLFF specifications, submit-folder writers, and ASE prediction outputs.
- [Roadmap](roadmap.md) — capabilities that remain planned rather than implemented.
