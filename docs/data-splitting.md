# Data splitting

[Back to the project overview](../README.md) · [Data format and grouping](raw-data-format.md) · [Roadmap](roadmap.md)

TEMPER splits a [`GroupedDomain`](../src/temper/schemas/group.py) into reference-based [`SplitGroup`](../src/temper/schemas/split.py) results. Use the end-to-end CLI for the standard workflow or the Python API for finer control.

## Command-line workflow

Copy or adapt the complete [default configuration example](split_config.example.json)
to `split_config.json`, then run:

```console
temper_bench split
```

The split subcommand accepts no individual split parameters. To use another JSON or
YAML file, provide its path as the sole configuration selector:

```console
temper_bench split --config-file configs/sse_llzo.yaml
```

**Before rerunning the command**, check `output_path`. Repeats within
one run have distinct filenames and can share a folder. A later command
can replace datasets with the same names and overwrite the reproduction
file beside the configuration. To keep both runs, choose another output
path and keep the earlier reproduction file. See [keeping a split for later use](#keeping-a-split-for-later-use).

For NEP-89 fine-tuning, set `write_validation` to `true` and leave at
least one frame for validation at every requested size. With 80 frames
after setting aside the test set, training on 60 leaves 20 for validation.
Using all 80 leaves no validation file, even with this option enabled.


### Logging and live progress

Logging options are global main-command options, not split options. Place them
before the subcommand so the same interface can be reused by future TEMPER
commands:

```console
temper_bench --verbose split --config-file configs/sse_llzo.yaml
temper_bench --log-level WARNING split
temper_bench --progress plain split 2> split.log
```

The available controls are:

| Option | Behavior |
| --- | --- |
| default / `--log-level INFO` | Major command, domain, grouping, splitting, and export phases plus live progress. |
| `-v`, `--verbose` | `DEBUG` diagnostics including paths, seeds, descriptor chunks, selector checkpoints, exports, timings, and failure tracebacks. |
| `-q`, `--quiet` | `WARNING` and `ERROR` records only. |
| `--log-level LEVEL` | Explicit `DEBUG`, `INFO`, `WARNING`, or `ERROR` threshold. |
| `--progress auto` | Default: one reusable status line on a TTY, or plain heartbeat records otherwise. |
| `--progress plain` | Always emit newline-based heartbeats, suitable for notebooks and CI. |
| `--progress off` | Disable status and heartbeat output without suppressing lifecycle logs. |

All diagnostics go to stderr. When stderr is redirected, TEMPER never writes
an animated progress bar or one line per progress update. Instead, an active
long operation emits at most one `Still ...` heartbeat per minute, including
its current count, context, and elapsed time. Frequent inner-loop details remain
available at `DEBUG`.

Python API users retain control of application logging. To receive the same
module records without invoking the CLI, configure Python logging before
calling TEMPER:

```python
import logging

logging.basicConfig(level=logging.INFO)
```

TEMPER warning categories are exported from `temper.logging`. They derive from
`TemperWarning`, with specific categories for data quality, backend fallback,
and performance conditions, so API users may filter them through Python's
standard `warnings` module:

```python
import warnings

from temper.logging import TemperWarning

warnings.filterwarnings("error", category=TemperWarning)
```

When `--config-file` is omitted, the CLI reads the path in
`DEFAULT_SPLIT_CONFIG_FILE`; that environment variable defaults to
`split_config.json`. Relative paths in the configuration are interpreted relative to
the process's current working directory.

With `"domains": null`, the command discovers the direct child directories of
`root_path` that contain `metadata.json`. Discovery is performed explicitly during
command startup, and the resulting domain names are sorted and stored in the resolved
configuration. Set `domains` to a list such as `["sse_llzo"]` to select specific
domain directory names without filesystem discovery. The CLI groups and splits each
selected domain, exports its datasets, and writes:

```text
split_results/
└── sse_llzo/
    ├── grouped_domains.json
    ├── split_groups.json
    ├── training_units.json
    └── *.extxyz
```

Set `write_validation` to `true` to materialize validation files and
`write_extra_tests` to `false` to omit cross-test datasets.

### Reproduction file and exact seed replay

After loading and validating a configuration, `split_cli` resolves automatic domain
discovery and writes the resulting MSON-compatible JSON configuration beside the
input. The filename replaces the input extension with `_reproduce.json`; for example:

- `split_config.json` writes `split_config_reproduce.json`;
- `configs/run.yaml` writes `configs/run_reproduce.json`; and
- replaying `split_config_reproduce.json` writes
  `split_config_reproduce_reproduce.json`.

The input file is therefore never overwritten. The reproduction file contains the
concrete `domains` used by the run as well as the resolved `seed`,
`trainval_test_split_seeds`, and `train_val_split_seeds`. Pass that file back to
`--config-file` to reuse the same domain scope and both per-repeat seed lists exactly:

```console
temper_bench split \
  --config-file split_config_reproduce.json
```

For a fresh run, set the two per-repeat seed lists to `null`. A fixed nonnegative
`seed` deterministically derives them; `seed: null` generates and persists a new base
seed. For an exact replay, provide both lists (as the reproduction file does). Their
lengths must equal `split_repeats`; supplied values are validated and used unchanged,
not regenerated from `seed`.

Likewise, rerunning an original configuration with `"domains": null` discovers the
current domain directories again. Replaying its reproduction file uses the explicit
domain list captured by the earlier run instead.

## Public workflow

```python
from temper.grouping import partition_domain_into_groups
from temper.splitting import (
    split_grouped_domain,
    write_all_sets_in_split_group_to_extxyz,
)
from temper.schemas.quests_adapter import QuestsAdapterConfig
from temper.schemas.split import SplitConfig

# Load one GroupedDomain for each grouping specification in metadata.json.
grouped_domains = partition_domain_into_groups("sse_llzo", root_path="./data")

config = SplitConfig(
    root_path="./data",
    output_path="./split_results",
    split_repeats=3,
    seed=11,
    train_val_split_method="quests",
    quests_adapter_config=QuestsAdapterConfig(device="cpu"),
)

split_groups = split_grouped_domain(grouped_domains[0], config)

# Extra tests are enabled by default for this exporter, so provide all results.
training_units, resolver = write_all_sets_in_split_group_to_extxyz(
    split_groups[0],
    root_path=config.root_path,
    output_path=config.output_path,
    all_split_groups=split_groups,
)

# For N requested training checkpoints, the result contains N fine-tuning
# units followed by one zero-shot unit. Pass create_zeroshot_unit=False to
# return only the fine-tuning records; dataset export is otherwise unchanged.
```

[`partition_domain_into_groups`](../src/temper/grouping/group.py) reads the domain metadata and produces one grouped domain per grouping definition. [`split_grouped_domain`](../src/temper/splitting/split.py) splits **every group** in its input for **every repeat**, returning a flat `list[SplitGroup]`. A [`SplitConfig`](../src/temper/schemas/split.py) selects one train/validation method per call: `random` or `quests`.

## Split configuration and defaults

`SplitConfig` accepts:

- `root_path`: source data root, defaulting to `DEFAULT_DATA_DIR`;
- `output_path`: results root, defaulting to `DEFAULT_SPLIT_RESULTS_DIR`;
- `domains`: domain names to process, or `null` to discover domains from metadata;
- `split_repeats`: number of repeats;
- `seed`: nonnegative base seed from which both per-repeat seed lists are derived;
- `trainval_test_split_seeds` and `train_val_split_seeds`: persisted per-repeat seeds, normally generated rather than supplied directly;
- `test_ratio`: fraction of each group held out for its own test set;
- `requested_train_ratios`: nested training sizes as fractions of the train+validation pool;
- `max_train_size`: cap on the largest requested training set;
- `train_val_split_method`: `random` or `quests`; and
- `quests_adapter_config`: a [`QuestsAdapterConfig`](../src/temper/schemas/quests_adapter.py);
- `write_validation`: whether validation datasets are exported; and
- `write_extra_tests`: whether configured cross-test datasets are exported.

Defaults are defined in [`src/temper/utils/defaults.py`](../src/temper/utils/defaults.py): the default configuration file is `split_config.json`, data root is `./data`, split-results root is `./split_results`, metadata filename is `metadata.json`, test ratio is `0.2`, training ratios are `[0.1, 0.2, 0.4, 0.6, 0.8, 0.9]`, maximum training size is `3000`, and repeat count is `3`. Environment variables with the corresponding default names are read when that module is imported.

The [complete JSON example](split_config.example.json) lists every option with its
built-in default when no environment overrides are set. JSON and YAML use the same
field names and nesting. `numba_threads: null` selects the dynamic default of half the
available CPU count, capped at 8. The reproduction file records the resulting value.
Unknown keys in `SplitConfig` and `quests_adapter_config` are errors. For
example, a misspelling of `train_val_split_method` could otherwise leave
you using the default method, QUESTS, when you intended random sampling.

Constructing `SplitConfig` with a base `seed` deterministically derives two seed lists of length `split_repeats`: one for train+validation/test partitioning and one for train/validation selection. If `seed` is omitted or `None`, a nonnegative base seed is generated and stored in the model so the resulting configuration remains reproducible. Explicit seed lists always take precedence and are preserved exactly.

## What each split does

TEMPER builds the ordered list of structures in each group and computes
QUESTS descriptors once for the group. Both methods use these descriptors
to report how the entropy of the training set changes with its size.

1. For each repeat, set aside `round(pool_size * test_ratio)` randomly
   selected frames for testing. At least one frame must remain on each
   side of this division.
2. Convert `requested_train_ratios` to numbers of frames in the remaining
   pool. If the largest number exceeds `max_train_size`, scale all the
   sizes down in proportion.
3. Draw the first batch at random using the repeat's training seed. For
   `random`, continue drawing at random. For `quests`, rank the remaining
   frames by how much information each would add and select the best
   candidates in each subsequent batch.
4. Use the first requested number of selected frames for each training
   set. For example, the 60-frame set contains all the frames of the
   20-frame set. The remaining frames form the validation set in order.

The default batch size is the largest requested training size divided by
40, rounded down, with a minimum of one. With a cap of 3,000 reached,
QUESTS starts with at most 75 random frames even if the pool contains
120,000 frames. The initial batch shrinks further when necessary so a
two-frame or larger training set includes a ranked choice. A one-frame
set is always random.

For older runs, inspect the first `entropy_profile.points` entry under
`train_val_split_trajectory` in `split_groups.json`. Its `training_size`
gives the initial random count. Any requested size at or below that count
was selected entirely at random. The change in batch sizes can change
which frames are selected even if you reuse an old seed.

Each [`SplitGroup`](../src/temper/schemas/split.py) records its test references,
extra test groups and a `TrainValSplitTrajectory`. At size index `i`,
`get_train_set(i)` returns the first `requested_train_sizes[i]` entries in
`selected_frames`. `get_val_set(i)` returns the rest of `selected_frames`
followed by `additional_trainval_frames`.

## Persistence and reconstruction

[`SplitGroup`](../src/temper/schemas/split.py), [`SplitConfig`](../src/temper/schemas/split.py), and the other persisted schemas derive from [`MSONableModel`](../src/temper/schemas/base.py). Use `model.to_json_file(path)` and `ModelClass.from_json_file(path)` for individual models. Use `monty.serialization.dumpfn` and `loadfn` for lists of records, as below. A split result persists references, not `ase.Atoms` objects or computed descriptors.

```python
from monty.serialization import dumpfn, loadfn

dumpfn(split_groups, "split_groups.json", indent=2)
restored_split_groups = loadfn("split_groups.json")
```

`SplitConfig` serializes both `root_path` and `output_path` as portable strings and
reconstructs them as `Path` values. The CLI also accepts a plain JSON/YAML mapping
without Monty's `@module` and `@class` metadata.

A [`FrameReferenceResolver`](../src/temper/splitting/io.py) resolves each reference as `root_path / domain / filename`, protects against traversal outside that location, reads each source file at most once per resolver lifetime, and validates energy and forces. Treat frames returned through its cache as read-only.

Persisted `SplitGroup` records include a deterministic UUIDv5 `split_id`. It is
derived from the materialized split definition rather than randomly generated.
The ID is stored and verified once when loaded, so ordinary access does not
rehash the frame-reference collections. Validated reassignment of a split field
regenerates it; the derived entropy profile is excluded from identity.

The lower-level reconstruction helpers are [`load_frames_from_references`](../src/temper/splitting/io.py), [`load_frames_test`](../src/temper/splitting/io.py), and [`load_frames_train_validation`](../src/temper/splitting/io.py). They preserve reference order and return both reconstructed frames and the resolver used.

## Export

[`write_all_sets_in_split_group_to_extxyz`](../src/temper/splitting/io.py) reconstructs and writes every requested training checkpoint plus the group's own test set. It returns the fine-tuning [`TrainingUnit`](../src/temper/schemas/train_unit.py) records in checkpoint order, one zero-shot unit by default, and the reusable resolver.

- Exported names are deterministic and include domain, grouping strategy, group, method, role, frame count, and repeat ID.
- Dataset files are written under `output_path / split_group.domain`; writes atomically replace existing generated files.
- `write_validation=False` by default; set it to `True` to write non-empty validation datasets.
- `write_extra_tests=True` by default. In that mode, `all_split_groups` is required so the exporter can find and write the test sets of groups named in `extra_tested_groups`.
- Extra test files are recorded alongside the ordinary test file in each returned `TrainingUnit`; they are not added to `SplitGroup.test_set` itself.
- `create_zeroshot_unit=True` appends one schema record with no training or validation dataset. Setting it to `False` changes only the returned records; it does not alter any dataset write.
- The own-group and configured cross-group test files are exported or resolved once and shared by every fine-tuning checkpoint and the zero-shot unit. Zero-shot support creates no empty files or duplicate test exports.
- Each `TrainingUnit.root_path` is the shared results root, and its file validation resolves datasets beneath `root_path / domain`.
- Dataset shape determines the runtime `unit_type`: a non-`None` `train_set` is `finetune`, while `train_set=None` is `zeroshot`. Zero-shot requires zero train/validation counts and no validation file. The property is derived at runtime and is not serialized.
- Each unit records frame totals in `train_n_frames`, `val_n_frames`, and `test_n_frames`, plus matching `train_n_atoms`, `val_n_atoms`, and `test_n_atoms` totals. Test totals aggregate every file in `test_sets`.
- Each newly exported unit records its parent `split_id` and stores a deterministic UUIDv5 `training_unit_id`. `train_n_frames` is identity-defining, while the other derived counters and `root_path` are excluded from identity.
- The identity schema is `temper.training-unit.v1`. `train_set` and `train_n_frames` distinguish fine-tuning and zero-shot units. Unit construction hashes the exported files before finalizing identity; checksums are included from the start. Shared datasets are hashed once per export operation.

## Keeping a split for later use

Keep every exported training, validation and test `.extxyz` file unchanged
at its recorded path. TEMPER records a SHA-256 checksum of the entire file.
Even a formatting change can cause a mismatch. If a file is missing or has
changed, restore the exact original to use that experiment again. TEMPER
keeps no separate archive of reference labels.

Suppose a new DFT calculation corrects one copper structure's energy. It
might appear in training in one repeat and testing in another. Editing one
export would leave contradictory labels for the same structure.

1. Correct the original copper domain data.
2. Repeat grouping and splitting for the whole copper domain.
3. Create bundles from that split and rerun the domain's training, evaluation
   and metrics. Other domains can keep their existing results.

For a change to a training parameter, [reuse the unchanged split](mlff-bundles.md#model-parameter-overrides).
To calculate another metric, [use the existing predictions](results-loading.md#force-errors-on-held-out-data).

`temper.schemas.load_training_units(path)` verifies shared files once within
that call. `verify_files=False` allows inspection without the originals.
It preserves the recorded checksums and cannot establish whether the files
are unchanged. See [input checks for jobs](remote-jobs.md#keeping-job-inputs-reproducible).

## QUESTS backend

QUESTS and Numba are installed via the `preprocess` extra (`python -m pip install ".[preprocess]"`). QUESTS provides descriptor and entropy calculations for both supported selection paths. [`QuestsAdapterConfig`](../src/temper/schemas/quests_adapter.py) controls descriptor settings, entropy settings, CPU thread count, and backend routing.

For optional GPU-accelerated entropy calculations, install a PyTorch build matching your GPU architecture and driver before installing TEMPER (descriptor calculation always runs on CPU). See [Optional GPU support](../README.md#optional-gpu-support) for the installation order, kernel-launch smoke test, and CUDA/ROCm compatibility guidance.

The `device` option controls routing:

- `cpu` always uses the CPU and does not initialize torch or a GPU runtime;
- `auto` (the default) uses the GPU when `torch.cuda.is_available()` is true
  and otherwise falls back to the CPU; and
- `gpu` requires the GPU route and raises an error instead of falling back when
  torch or a compatible accelerator is unavailable.

`auto` is availability-based routing, not a kernel-compatibility preflight. It
selects the GPU solely when `torch.cuda.is_available()` is true. TEMPER does not
launch a probe kernel during routing and does not fall back to CPU if a later
PyTorch/QUESTS kernel launch fails. In that case, install a PyTorch build that
supports the GPU architecture or set `device` to `cpu`.

Set `gpu_device` to a PyTorch device such as `cuda:0` when a specific device is
required. PyTorch uses this `cuda` spelling for ROCm devices as well. The
resolved configuration is stored as split provenance. For example, this
configuration requires the first GPU device:

```json
{
  "quests_adapter_config": {
    "device": "gpu",
    "gpu_device": "cuda:0"
  }
}
```

### Numerical precision and entropy batching

> [!IMPORTANT]
> QUESTS entropy uses Gaussian kernels followed by logarithms. Finite input
> descriptors can therefore still produce non-finite entropy or differential
> entropy when limited-precision distance calculations are inaccurate or all
> kernel contributions underflow to zero. The defaults
> `descriptor_dtype: "float64"` and `entropy_batch_size: 4000` prioritize
> numerical reliability while retaining reasonably large compute tiles.

When all Gaussian-kernel contributions for a candidate environment underflow
to zero, its differential entropy is `+inf`. This means QUESTS found no
representable similarity to the selected reference environments. TEMPER emits
a `DataQualityWarning`, retains the value, and continues: `+inf` sorts above
finite differential entropy, so a frame containing such an environment is
selected first by maximum-information selection. The warning reports how many
array entries are infinite, including separate `+inf` and `-inf` counts.

Scalar infinite entropy is also retained with a warning. Unlike differential
entropy, ordinary entropy compares every environment with itself and should
therefore remain finite in exact arithmetic. An infinite scalar entropy is a
stronger reason to inspect the dataset and numerical configuration. `NaN`
remains a hard error for both scalar and array results because it has no
meaningful ordering. Entropy profiles allow signed infinity so warned runs can
be persisted; if consecutive cumulative entropies are the same infinity, the
profile preserves that infinity as the gain instead of computing undefined
`inf - inf`.

`descriptor_dtype` controls both the stored descriptors and the dtype used by
the CPU or GPU entropy backend. `float64` substantially reduces cancellation in
pairwise distance calculations and extends the range of representable Gaussian
kernel values. Its trade-offs are approximately twice the descriptor and
distance-matrix memory of `float32`, lower throughput on many consumer GPUs,
and potentially longer runtimes. Select `float32` only after checking that all
entropy results remain finite and sufficiently close to a `float64` reference
for representative data.

`entropy_batch_size` is the maximum side length of the distance-matrix tiles;
it is not a statistical minibatch and does not approximate or subsample the
calculation. Larger tiles can improve BLAS/GPU utilization and reduce dispatch
overhead, but their raw storage grows quadratically. A square float64 tile uses
about 128 MB at a batch size of 4000 and 3.2 GB at 20000, before accounting for
the additional temporary arrays used by the backend. Large batches can also
reduce CPU tile-level parallelism and expose backend-dependent floating-point
rounding. Smaller batches reduce peak memory and are often numerically safer,
at the cost of more loop, kernel-launch, synchronization, or transfer overhead.

In exact arithmetic, changing `entropy_batch_size` would not change the result.
When TEMPER warns about infinity, inspect the dataset for unusually dissimilar
or malformed structures. To distinguish intended dissimilarity from numerical
underflow, retain `float64`, lower the batch size, and compare again. A wider
`entropy_bandwidth` can also prevent kernel underflow, but it changes the KDE
and therefore the scientific meaning and selection ordering; recalibrate it for
the dataset instead of using it only as a numerical workaround.

These are defaults, not migrations. Existing configurations and reproduction
files that explicitly specify `descriptor_dtype` or `entropy_batch_size` retain
their stored values.

## Cross-test assignments

Each split result records `extra_tested_groups`. If the input grouped domain has `specify_cross_tests`, the splitter uses that explicit mapping regardless of `add_extra_cross_tests`, after removing each source group's self-reference and deduplicating its targets. Otherwise, when `add_extra_cross_tests` is `True`, every group is assigned every other group as an extra test group (sorted alphabetically); when it is `False`, no extra cross tests are assigned. Extra group datasets remain separate from `SplitGroup.test_set` and are reconstructed for export through `extra_tested_groups`. See [Data format and grouping](raw-data-format.md#implemented-cross-test-behavior) for the metadata details.
