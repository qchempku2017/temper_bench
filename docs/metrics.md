# Computing MLFF metrics

Run this command on the workstation holding the original split datasets and the
collected bundle root. Keep every original split file unchanged at its recorded
location for as long as you need to calculate metrics.

```shell
temper_bench compute_metrics \
  --bundle-root bundles \
  --output metrics.jsonl \
  --cutoff-angstrom 3.0 \
  --minimum-vacuum-angstrom 6.0
```

Omit `--bundle-root` to use `DEFAULT_BUNDLE_WRITE_ROOT` (normally `./bundles`).
`--output` must end with `.jsonl`. Omit `--cutoff-angstrom` or
`--minimum-vacuum-angstrom` to use their defaults (`3.0` and `6.0` Å; both must
be positive finite numbers).
The command picks one attempt per bundle, in descending numeric attempt order.
Managed attempts must have completed computation and verified collection.
Standalone attempts must have a completed runner manifest. Bundles without a
success contribute no line. A selected attempt with damaged or missing inputs
raises an error and preserves the previous snapshot. Repeating the command
replaces the whole JSONL file. Only current results containing group identities
and all required evaluations are supported. Regenerate split units and bundles
and rerun fine-tuning to produce training predictions for the current format.

Each line is an `ExperimentMetrics` field dictionary (with `None`-valued optional fields omitted). It records the bundle ID, domain,
training group, selected attempt path and SHA-256 digest of its manifest.
Each dataset record identifies its evaluated group, train/test role and original
relative filename. For an error metric, `frames[i]` contains the statistics for
exported frame `i`, and `pooled` contains the dataset statistics.
Build an index once for repeated lookups.

```python
from temper.result_analysis import read_metrics
from temper.schemas.metrics import DatasetErrors

by_bundle = {r.bundle_id: r for r in read_metrics("metrics.jsonl")}
for record in by_bundle.values():
    for row in record.metrics.get("force_errors", ()):
        if isinstance(row, DatasetErrors) and row.dataset_role == "test":
            print(record.training_group, row.source_group_name, row.pooled.values["rmse"])
```

The main analysis helpers are re-exported from `temper.result_analysis`
(`BaseMetric`, `compute_metrics`, `detect_planes`, `iter_bundle_metrics`,
`make_metric`, `read_metrics`, `write_metrics`), and their result schemas
(`ExperimentMetrics`, `DatasetErrors`, `RegionalForceErrors`, `TrainingTiming`,
`EvaluationTiming`, `FramePlanes`, etc.) are available from `temper.schemas`
(defined in `temper.schemas.metrics` and `temper.schemas.planes`).

For a single bundle directory, use
`temper.results_loading.load_latest_successful_result(directory)`. It returns the
loaded `MLFFExperimentResult` or `None` if the bundle has no successful attempt.
Pass the result to `temper.result_analysis.compute_metrics(experiment)`. To iterate
over all bundles under a root directory in Python, use
`temper.result_analysis.iter_bundle_metrics(bundle_root)`. To inspect a specific
failed attempt, use the individual [manifest-loading API](results-loading.md).

## Selecting metrics at split export

Each `info` entry in the domain's metadata.json accepts `required_metric_names`.
Omitting it (or setting it to null) requests the five common metrics below.
The separate words *surface* and *interface* in the domain name or
system types also request the respective force metrics. Matching ignores
case. For example, `Si_Surface` matches and `SiSurface` does not.
An explicit list replaces the inferred selection. An empty list requests
nothing. All units exported from the domain receive the **intersection**
of the selections for every source file, regardless of grouping, repeat, or
checkpoint. The resulting names persist in the training unit, independently
of its scientific dataset identity. `InfoEntry.resolved_metric_names` resolves each file’s selection. `GroupedDomain.required_metric_names`
intersects those selections across the domain. Each `SplitGroup` and `TrainingUnit` stores
that tuple. When constructing either directly, supply `required_metric_names` explicitly.
For example, if a slab file requests surface force errors and a bulk file in
the same domain omits them, neither group's default list includes them.
You can still [compute an additional metric from the predictions](results-loading.md#force-errors-on-held-out-data).


| Registry name | Measurement |
| --- | --- |
| training_time_per_atom | Successful adapter training-call seconds divided by configured epochs times total atoms across training frames. This approximates atom presentations. Zero-shot records an absent value. |
| evaluation_time_per_atom | Evaluation seconds divided by summed frame atom counts separately for each dataset. Includes reading the dataset, computing predictions, and assembling arrays. Excludes input SHA-256 verification, calculator construction, and NPZ writing. |
| energy_errors | Divide each total energy residual by that frame's atom count. Compute MAE and RMSE across frames in eV/atom. A single frame has identical MAE and RMSE. |
| force_errors | Componentwise residuals in eV/angstrom. Report MAE and RMSE over all Cartesian components and separately for x, y, z. |
| stress_errors | Report MAE and RMSE in eV/angstrom³ over xx, yy, zz, yz, xz, xy. A dataset without requested stress has an unavailable measurement. |
| surface_force_errors, interface_force_errors | The same force statistics for atoms near detected planes and for all remaining atoms. |

Forces are averaged over components. Suppose one frame has one atom with
an error of 2 eV/Å along each axis. A second frame has three atoms with
zero error. Across the 12 components the mean absolute error is
`6 / 12 = 0.5` eV/Å and the root mean square error is `√(12 / 12) = 1` eV/Å.
Giving the two frames equal weight would instead give a mean absolute
error of 1 eV/Å.

The final model is evaluated on each test file and the entire exported
training file. MACE can reserve part of that file for validation when
there is no separate validation file. In that case the reported training
error includes those reserved structures. This evaluation takes place
outside the measured training call.

A new analysis subclasses `temper.result_analysis.BaseMetric`, implements
`compute(experiment)`, and registers with `@BaseMetric.register("name")`. If the
metric accepts configuration options (such as detector thresholds), override
`from_options(cls, **options)` to construct an instance from them. Import the
metric's module before looking up the name. Each calculation returns a tuple of
typed dataset or training measurements. Import `make_metric` from
`temper.result_analysis` to instantiate any registered calculation. To write
already calculated `ExperimentMetrics` records, pass their iterable and a
`.jsonl` path to `temper.result_analysis.write_metrics(records, output)`.

## Supported planar geometries

The detector uses each reference frame's positions, cell, periodicity and
chemical species independently. It searches the 13 distinct plane orientations
with Miller indices drawn from −1, 0 and 1 in the supplied cell. This allows
rotated and triclinic cells. Higher-index planes, curved boundaries and complex
multilayers are outside this detector's scope.

For a single slab, each candidate projection is searched for one empty interval
at least `--minimum-vacuum-angstrom` wide (default 6 Å). Periodic projections
include the wraparound gap. For a nonperiodic stacking axis the cell must
include the vacuum padding. The two extreme atomic projections bordering the
gap define the termination planes. Roughness and protruding adsorbates can
therefore affect the reported planes.

For a periodically repeated solid–solid bilayer, the detector estimates all
elemental fractions on a circular grid of 64 points along each candidate
normal. Gaussian weights have a standard deviation of 7% of the repeat length.
The grid follows the strongest elemental first harmonic so translating the
structure translates the boundaries. The two most distinct compositions define
the phases; each boundary is an interpolated midpoint crossing between them.
A candidate must have two crossings, at least 15% coverage for each phase, and
a total variation distance of at least 0.30 between the two compositions.
This permits shared elements. Weak contrast, diffuse mixing, or a single
element grain boundary may preclude a meaningful chemical assignment.

Both searches reject competing orientations within 5% of the best score.
Unresolved geometry for a required metric fails analysis with the filename and
frame index. The classifier includes atoms within `--cutoff-angstrom` (default
3 Å) of either plane, counting overlap once. The `near_plane` and `far_from_plane` fields report the two selections.
An empty selection has count zero, empty values and an explicit reason.
Each regional dataset record stores its cutoff and, for slabs, its vacuum threshold.
Its frame records include the detected normal, plane offsets and atom
counts so classifications can be inspected. The default distances and search
thresholds are benchmark conventions, not material-specific calibration.
