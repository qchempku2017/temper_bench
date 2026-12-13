# TEMPER benchmark

TEMPER provides data preparation, portable experiment bundles, and an installed execution runtime for a benchmark of machine-learned force fields (MLFFs). It reads labeled `extxyz` data, creates reproducible train/validation/test splits, describes versioned MLFF bundles, and submits bundles to SSH-accessible Slurm/PBS clusters or Bohrium with persistent local job history.

## What is implemented

The workflow is available through both the CLI and Python API:

1. Prepare a domain directory containing labeled `extxyz` files and a `metadata.json` file.
2. Call [`partition_domain_into_groups`](src/temper/grouping/group.py) to load the metadata and produce one grouped domain per configured grouping strategy.
3. Call [`split_grouped_domain`](src/temper/splitting/split.py) with a [`SplitConfig`](src/temper/schemas/split.py) to split every group for every configured repeat.
4. Persist individual models with `to_json_file()` and `from_json_file()`, or reconstruct and export datasets with [`FrameReferenceResolver`](src/temper/splitting/io.py) and [`write_all_sets_in_split_group_to_extxyz`](src/temper/splitting/io.py).
5. Build a package-specific [`MLFFSpec`](src/temper/schemas/mlff_spec.py) with one of the six concrete spec builders.
6. Pair each TrainingUnit with its specification using [`MLFFTrainBundle(training_unit=unit, mlff_spec=spec)`](src/temper/schemas/mlff_train_bundle.py) when preparing that unit for submission.
7. Call `bundle.write_submit_folder()` to copy datasets, pretrained models, a versioned `bundle.json`, and a small `run.sh` launcher.
8. Transfer the folder to a host with the same TEMPER version and the selected model backend installed, then run `temper_bench run_pipeline /path/to/bundle.json`. The runtime prepares native training files, fine-tunes when requested, and writes standardized ASE predictions.
9. Read the serialized `MLFFExperimentManifest` from the retrieved calculation's root `results.json` using `MLFFExperimentManifest.from_json_file()`. It stores training status and duration plus references to experiment and test files. Call `experiment = manifest.load_results(base_dir=path.parent)`, where `path` is the location of `results.json`, to obtain a separate `MLFFExperimentResult` with settings, frames, predictions and reference labels. Original test filenames are preserved. **Keep the original split datasets unchanged at their recorded locations for later analysis; TEMPER does not archive reference labels.** Retain split-group records separately. See [Result loading](docs/results-loading.md).

Alternatively, install `.[remote,preprocess]` and let TEMPER submit,
monitor, collect and clean remote attempts:

```console
temper_bench create_bundles --model mace mpa-0-medium
temper_bench job submit --resource-file cluster.yaml
temper_bench job synchronize_remote --keep-watching
temper_bench job list --failed
temper_bench job submit --preview
```

See [Remote jobs](docs/remote-jobs.md) for key-file SSH profiles, per-MLFF conda
environments/images and safe continuation after interrupted submissions.
Run `job submit` again to resume unfinished submissions or retry confirmed
failures. Running and successful calculations are not launched again; uncertain
outcomes are checked and reported instead of triggering another calculation.
If an unresolved attempt cannot be recovered, `job abandon --preview` shows
which attempts can be retired from active management. Abandoning requires
confirmation and does not stop remote jobs; see
[abandoning unresolved attempts](docs/remote-jobs.md#abandoning-an-unresolved-attempt)
before permitting a replacement calculation.

`create_bundles` pairs split training units with the requested catalog models
and writes bundles under the configured bundle root. `job submit` reads all
bundle directories under that same root, checks their history, and packages
inputs into separate attempt directories only when a new attempt is needed.
See [Creating bundles](docs/mlff-bundles.md#creating-bundles-from-split-results)
for domain and training-atom filters, pretrained weight paths, and model overrides.

The end-to-end command reads every option from a JSON or YAML [`SplitConfig`](src/temper/schemas/split.py) (see [split_config.example.json](docs/split_config.example.json)). By default it reads `split_config.json` from the current directory:

Install TEMPER from the repository and invoke its command-line entry point:

```console
python -m pip install ".[remote,preprocess]"
temper_bench split
```

**Keep the exported split files unchanged.** A second split command can
overwrite earlier files. Choose another `output_path` if you need both runs.
To correct a label, update the original domain data and repeat grouping,
splitting, training and evaluation for that domain. To change a training
setting, [create a new bundle from the same split](docs/mlff-bundles.md#model-parameter-overrides).
See [how to retain a split](docs/data-splitting.md#keeping-a-split-for-later-use).


On the workstation that prepares data and submits jobs, `preprocess` installs
QUESTS and Numba for splitting, and `remote` installs the submission dependency.
Add `gpu` (`.[remote,preprocess,gpu]`) for GPU-accelerated entropy calculations;
install a compatible GPU-enabled PyTorch build as described below. Descriptor
calculation still uses the CPU.

Add `bohrium` only when submitting to Bohrium. Follow the
[Bohrium documentation](https://docs.bohrium.com/) for installation, account,
project, and credential setup before selecting that execution resource.

On the remote execution machine, activate the environment containing the
chosen MLFF's training and ASE dependencies, then install only base TEMPER:

```console
python -m pip install .
temper_bench run_pipeline /path/to/bundle.json
```

Install the selected MLFF backend separately in that host's environment. The
bundle records its backend requirements and TEMPER version. A different TEMPER
release emits a warning; unsupported bundle formats still fail validation.
No Python schema or runtime files are uploaded.
See [MLFF bundles](docs/mlff-bundles.md) for the folder contract and preparation-only command.

### Optional GPU support

The `preprocess` extra supports the QUESTS CPU backend and does not install
PyTorch. For GPU execution, the recommended installation order is:

1. Use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/)
   to choose a build compatible with the operating system, GPU, and driver.
   NVIDIA users should check the CUDA version and GPU architecture; AMD users
   need a supported ROCm build.
2. Install that PyTorch build and verify that it can see the accelerator:

   ```console
   python -c "import torch; print(torch.__version__, torch.version.cuda, torch.version.hip, torch.cuda.is_available())"
   ```

   The final value must be `True` for the QUESTS GPU route, but that result is
   necessary rather than sufficient: it confirms device discovery, not that the
   installed build contains kernels for the GPU architecture. Also run
   a small operation to force a kernel launch:

   ```console
   python -c "import torch; x = torch.ones(1, device='cuda'); print((x + 1).cpu())"
   ```

   To diagnose an NVIDIA architecture mismatch, also report the device
   capability and the architectures included in the PyTorch build:

   ```console
   python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())"
   ```

3. Install TEMPER with preprocessing support, without the `gpu` extra:

   ```console
   python -m pip install ".[preprocess]"
   ```

> [!WARNING]
> Ordinary `pip install torch` does not inspect the installed GPU and choose a
> matching build. As documented in the
> [PyTorch 2.13 release notes](https://pytorch.org/blog/pytorch-2-13-release-blog/),
> the default PyPI build on Linux and Windows uses CUDA 13.0. CUDA 13
> [removed Maxwell, Pascal, and Volta support](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#deprecated-architectures);
> those NVIDIA GPUs need a compatible CUDA 12.x build (PyTorch 2.13 provides a
> CUDA 12.6 build). AMD GPUs need a compatible ROCm build rather than the
> default CUDA build. Recheck the selector and compatibility information when
> installing because PyTorch's defaults change between releases.
>
> A V100 is a Volta GPU with compute capability 7.0. With an incompatible
> PyTorch build, `torch.cuda.is_available()` can still return `True`, while the
> first real operation fails with `CUDA error: no kernel image is available for
> execution on the device`. TEMPER's `device="auto"` route intentionally uses
> the availability result only; it neither preflights kernel compatibility nor
> falls back after a kernel-launch failure. Install a compatible PyTorch build,
> or set `quests_adapter_config.device` to `cpu`.

For systems where the current default PyPI PyTorch build is known to be
compatible, the `gpu` extra remains a convenience:

```console
python -m pip install ".[gpu]"
```

The extra cannot select a custom CUDA or ROCm package index. Leave
`quests_adapter_config.device` as `auto` to use a PyTorch GPU when available
and fall back to the CPU otherwise, or set it to `gpu` to require the GPU and
fail if it is unavailable. See [Data splitting](docs/data-splitting.md#quests-backend)
for the complete backend configuration.

The module form is also available as `python -m temper.entrypoints.main split`.

Logging and live-progress controls belong to the main `temper_bench` command and
therefore come before the subcommand. The default `INFO` level reports major
phases and keeps long work visible without printing per-frame details:

```console
temper_bench --verbose split --config-file path/to/custom.yaml
temper_bench --quiet split
temper_bench --log-level WARNING --progress plain split 2> temper.log
```

`--verbose` enables developer diagnostics and tracebacks; `--quiet` shows only
warnings and errors. `--log-level` accepts `DEBUG`, `INFO`, `WARNING`, or
`ERROR`. Progress defaults to one reusable status line on an interactive
terminal and one heartbeat per minute when stderr is redirected. Use
`--progress plain` to force heartbeat lines or `--progress off` to disable live
status while keeping ordinary lifecycle logs.

Use `--config-file path/to/custom.yaml` to select another file, or set the
`DEFAULT_SPLIT_CONFIG_FILE` environment variable. The command writes a resolved
`<config-stem>_reproduce.json` next to the input configuration, including the concrete
domain list and exact generated or supplied seeds needed to replay the split.
Configuration parameters are explained in [data splitting](docs/data-splitting.md).

Each domain receives `grouped_domains.json`, `split_groups.json`, `training_units.json`, and its generated `extxyz` datasets under `split_results/<domain>/`.

Split records store frame references rather than embedded structures or descriptors. A [`FrameReference`](src/temper/schemas/frame_reference.py) identifies one source frame by domain, relative `extxyz` filename, and zero-based frame index. This keeps the split compact and lets it be reconstructed from the original data tree.

## Current scope

Grouping, splitting, QUESTS-backed selection, split persistence, frame reconstruction, `extxyz` export, and the end-to-end split CLI are implemented. Exported `TrainingUnit` records describe either a fine-tuning checkpoint or a zero-shot evaluation. The local MLFF layer supports DPA-4, DPA-4C, MatterSim, MACE, SevenNet, and NEP-89 specifications and writes complete fine-tune-plus-test or zero-shot-test folders using ordinary file copies.

The generated `run.sh` uses each package's native training workflow and a common ASE Calculator test runner. Folder writing does not execute it. Managed jobs support submission, monitoring, retries, verified result collection and cleanup. [Result loading](docs/results-loading.md) preserves test labels and original dataset names, records successful training-call duration, and reads saved predictions. Use `temper_bench compute_metrics --bundle-root bundles --output metrics.jsonl` to analyze the latest successful result from each bundle. See [Computing metrics](docs/metrics.md).

## Documentation

- [Important concepts and schemas](docs/important-concepts-and-schemas.md) — core data structures, workflow stages, and persistence design.
- [Data format and grouping](docs/raw-data-format.md) — required domain layout and metadata, inventory autodetection, grouping strategies, and cross-test behavior.
- [Data splitting](docs/data-splitting.md) — split configuration, result schemas, Python API, QUESTS configuration, reference-based reconstruction, and export.
- [Local MLFF bundles](docs/mlff-bundles.md) — specifications, identities, pinned integrations, bundle writing, and standardized ASE prediction files.
- [Remote jobs](docs/remote-jobs.md) — local and remote submission, monitoring, recovery, retries, result collection, and cleanup.
- [Result loading](docs/results-loading.md) — retained labels and dataset names, training time, portable results, and local data loading.
- [Computing metrics](docs/metrics.md) — error and timing calculations, metric selection, and planar geometry detection.
- [Backend deployment](docs/deployment/README.md) — deployment tools, backend recipes, checkpoint catalog, and validation instructions.
- [Default variables](docs/default_variables.md) — every environment-configurable default and its import-time behavior.
- [Roadmap](docs/roadmap.md) — clearly marked planned capabilities.
