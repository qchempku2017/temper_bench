# TEMPER review for materials scientists

**Revised 13 December 2026 · Working tree compared with `628b8d0`**

**Implementation update.** The review below describes the earlier working
tree. Its code line numbers and measurements refer to that version. The
[split guide](docs/data-splitting.md) now covers the revised QUESTS
selection and the rule for keeping exported files unchanged. See the
[bundle guide](docs/mlff-bundles.md#model-parameter-overrides) for changing
training parameters while reusing the same split.

The two main concerns were that large groups could produce entirely random
QUESTS training sets and that rerunning a split could replace files needed
to interpret an earlier experiment.

I withdrew the recommendation to change remote collection. I had deliberately given the collector another experiment’s files. I found no ordinary submission or download sequence that produced that mix-up.

| If you are about to… | Where to look |
| --- | --- |
| Compare QUESTS with random sampling | [Which structures were actually ranked?](#which-structures-were-actually-ranked) |
| Repeat a split, correct labels or change the requested metrics | [Reusing data and results](#reusing-data-and-results) |
| Run many training sizes, repeats or models | [Where the same work is repeated](#where-the-same-work-is-repeated) |
| Prepare a configuration or teach someone to use TEMPER | [Examples and explanations worth fixing](#examples-and-explanations-worth-fixing) |
| Simplify the Python code | [Changes that would help maintainers](#changes-that-would-help-maintainers) |
| Compare this assessment with the first review | [What I would leave alone](#what-i-would-leave-alone) |

The numbers beside each topic refer to the original 31 findings. Source links show the line numbers. Package paths are relative to `src/temper/`. A *frame* is one atomic structure. A *bundle* records which datasets, model and calculation settings go together.

## Which structures were actually ranked?

### Fix the starting batch before comparing selection methods (1)

QUESTS first picks a few structures at random. It then estimates how much new information each remaining structure would add and takes the most informative ones. This second step is the reason to compare QUESTS with random sampling.

TEMPER bases the first draw on **all available training and validation frames**. Its size is roughly one fortieth of that pool, up to the largest requested training size. Once the training size reaches the 3,000-frame cap, the random draw can keep growing.

With the example configuration, 20% of each group goes into the test set. Each row below describes one group. The table follows the current size calculation.

| Frames before holding out tests | Frames left | Random first draw | Training sizes selected entirely at random |
| ---: | ---: | ---: | --- |
| 100 | 80 | 2 | None. The smallest training set has 8 frames. |
| 20,000 | 16,000 | 400 | 333 |
| 50,000 | 40,000 | 1,000 | 333 and 667 |
| 150,000 | 120,000 | 3,000 | All six sizes, from 333 to 3,000 |

**Why this matters.** Even a comparison at 333 frames can be affected in a moderately large group. Similar errors for the two methods at that size would tell you little about the benefit of QUESTS.

**What I tested.** On 100 artificial copper structures, the CPU implementation ranked candidates 35 times with the usual six sizes. When I asked for just two training frames, both places went to the initial draw. QUESTS and random sampling selected the same two frames in the same order with seed 11. In the earlier test with 120,000 available frames, artificial inputs and a simplified entropy calculation, both methods also chose exactly the same 3,000 frames. The ranking code ran zero times.

**How to check old runs.** Open `split_groups.json`. For each `train_val_split_trajectory` whose `method` is `quests`, read `entropy_profile.points[0].training_size`, if present. Every requested size at or below that number used only random choices. Check these points before repeating expensive calculations. Larger sets contain a mixture of initial and ranked frames.

**Smallest useful change.** Base the default batch size on the largest training set actually requested. For a cap of 3,000, one fortieth gives 75. Keep the first draw smaller than the smallest requested set whenever that set has at least two frames. A one-frame set is the random start. Test the selected indices and count ranking calls on a small example. Measure the additional selection time before settling on the batch size.

*Where* · [`docs/split_config.example.json:9–12`][s1] · [`utils/dataset_sizes.py:82–98`][s2] · [`splitting/selectors.py:182–210`][s3] · [`splitting/selectors.py:266–325`][s4] · [`splitting/selectors.py:437–449`][s5]

## Reusing data and results

### Keeping exported datasets unchanged (4)

**Once TEMPER exports a split, every training, validation and test `.extxyz` file must stay exactly as written.** This includes the reference energies, forces and stresses, the order of the structures and even the formatting. A change to any byte changes the file’s checksum.

**Why even one corrected energy matters.** Suppose a copper structure appears in the training set of repeat 1 and the test set of repeat 2. A new DFT calculation corrects its energy from −12.3 to −12.5 eV. Editing only the training file leaves two different reference energies for the same structure. Editing both files still leaves the old model fitted to the previous energy. The atom counts are identical in all three cases.

**What TEMPER should do.** If a required split file is missing or differs from its recorded checksum, stop the operation and identify the file. Reject loading, computing with or modifying the affected experiment. This includes packaging, submission, training, evaluation and analysis. Leave its saved files, checksums and IDs unchanged. Never accept the edited file by calculating a replacement checksum.

**How to make a correction.**

1. Edit the original domain data, for example `data/copper/structures.extxyz`. Leave the files in the existing split unchanged.
2. Run grouping and splitting again for the whole copper domain. This applies the correction consistently across groups, sizes and repeats.
3. Create new bundles from the new split. Rerun the domain’s training and evaluation experiments and compute the metrics again. Other domains are unaffected.

A completed experiment still describes the original data. Keep its split files unchanged at their recorded locations to analyze it later. If a split file was edited by accident, restoring the exact original bytes makes the old data verifiable again. A missing file cannot be reconstructed from its checksum.

**Why the refresh operations were removed.** In the earlier implementation,
doubling a two-atom training file and accepting its new checksum retained the
old atom count and doubled the reported time per atom. Repeating the split
from the corrected domain data recalculates the counts and applies the
correction consistently to all repeats.

**Where the rule applies.** Reading a job’s status or inspecting settings alone can remain available. A remote runner can check the execution copies it received. It cannot see a later edit on the scientist’s computer. Local analysis must verify the original split files. Within each command, check each distinct required file once while it remains unchanged. The proposal concerns files on disk. It does not require continuously watching them.

*Current behavior and proposed changes* · [`AGENTS.md:74–84`][s85] · [`schemas/train_unit.py:494–522`][s20] · [`schemas/train_unit.py:216–257`][s11] · [`entrypoints/job.py:476–493`][s13] · [`docs/remote-jobs.md:371–383`][s15] · [`result_analysis/performance.py:46–75`][s14] · [`job_management/input_utils.py:125–148`][s86] · [`results_loading/result_loading.py:184–189`][s87]

### Explain what rerunning the split command replaces (6)

The repeats produced by `split_repeats` already have distinct filenames. They can share one directory. A second invocation of the command can reuse the same filenames for a different selection.

I ran the split command’s Python entry point twice on the same 100 copper structures with one repeat and `seed` left empty. TEMPER chose a new seed each time. All six training files and the test file kept their names and changed contents. The second run also replaced `run_reproduce.json`.

**Suggested wording beside the split command**

> Rerunning the split command in an existing output directory can replace datasets used by earlier experiments. If you still need those experiments, choose a different `output_path` for the new split and keep the earlier files at their recorded locations.

This guidance leaves the folder layout to the scientist. No automatic directory creation per repeat is needed.

*Where* · [`docs/split_config.example.json:2–8`][s6] · [`schemas/split.py:327–346`][s7] · [`entrypoints/split.py:107–122`][s8] · [`entrypoints/split.py:156–163`][s9] · [`splitting/io.py:775–783`][s12] · [`docs/data-splitting.md:241–262`][s10]

### Changing the metric list leaves an existing bundle unchanged (8)

I started with the five default measurements. Then I kept seed 11, changed the source metadata to request only `force_errors` and repeated the split and bundle creation. The exported dataset bytes were identical. The new training records requested one metric. **All seven existing bundles kept the old five.** The standard analysis command follows the saved bundle.

This is a reasonable consequence of reusing a calculation. Changing the question you ask about the predictions should not require training another model. The gap is that the guide does not tell you how to ask that new question.

**Recommendation.** Explain what “skipped existing IDs” means next to `create_bundles`. Show the [single-metric example](#examples-and-explanations-worth-fixing) for a fresh analysis. Keep the saved settings and the experiment ID unchanged. I found no need for a new settings format or a check on every submission.

*Where* · [`entrypoints/create_bundles.py:421–446`][s16] · [`result_analysis/compute.py:131–141`][s17] · [`result_analysis/compute.py:53–94`][s18]

## Where the same work is repeated

### Stop rereading a shared test file for every training size (15)

The copper split produced six records for fine-tuning and one for evaluating the original pretrained model. All seven referred to the same 20-frame test file. I counted how often TEMPER read that file to determine whether it contained stress labels.

| Operation | Complete stress inspections of the same test file |
| --- | ---: |
| Export the split | 7 |
| Create seven new bundles for one model | 14 |
| Repeat bundle creation with all seven already present | 7 |

The code already remembers some checksums during a command. Reading each frame’s header and passing over its atom rows is separate work. On a second, 13.7 MB local file with 1,000 frames of 128 atoms, one stress inspection took a median **158 ms**. Computing its SHA-256 checksum took **14 ms**. These are medians of five reads on this machine. A single read is cheap. The cost accumulates when many training sizes share large test files.

**First performance change.** Keep the stress result alongside the checksum for an unchanged file during one export or bundle-creation command. Reuse the verified record when writing it. Begin afresh on the next command and keep the checksum of the bytes copied for execution. Count stress reads in the existing file-read tests. A test that counts only hashes misses most of this work.

*Where* · [`schemas/train_unit.py:321–336`][s19] · [`schemas/train_unit.py:494–522`][s20] · [`splitting/io.py:895–945`][s21] · [`entrypoints/create_bundles.py:384–387`][s22] · [`schemas/base.py:119–122`][s23] · [`tests/test_training_unit_hashes.py:113–141`][s24]

### Skip the validation frames when no validation file will be written (18)

In the same split, 80 structures remained after holding out 20 for testing. At the smallest training size, TEMPER looked up 8 training structures and 72 validation structures. It then discarded the 72 because `write_validation` was false. Across the six sizes it looked up 480 training and validation references. Half were unused validation references. The program keeps structures in memory. Each lookup still has to locate the file and check its path.

**Change.** Resolve the ordered training frames once. Take the first 8 for the smallest set, the first 16 for the next, and so on. Look up the remaining frames only if writing validation. Where two groups share a test file during the same export, use the existing record of written files for both groups.

*Where* · [`splitting/io.py:451–459`][s25] · [`splitting/io.py:775–802`][s26] · [`splitting/io.py:815–890`][s27]

### Read the job history once when submitting a large batch (16)

In a simulated batch of five new jobs, the manager read the entire history six times. The successive reads found 0, 0, 1, 2, 3 and 4 saved jobs. This hardly matters for five jobs. Consider ten groups, three repeats, seven training or evaluation choices and five models. That makes 1,050 jobs. Starting from an empty folder, the same pattern would read **550,725 previous job records** if all were submitted. This estimate counts file reads. I did not measure the submission time of a cluster campaign.

**Change for large campaigns.** While the existing folder lock is held, read the history once, group the records by bundle ID and update the affected group as each submission proceeds. Keep the existing rules for retries and unfinished jobs. A separate database would add unnecessary work.

*Where* · [`job_management/manager.py:579–617`][s28] · [`job_management/manager.py:1155–1164`][s29] · [`job_management/store.py:98–107`][s30]

## Examples and explanations worth fixing

### Show how to answer one scientific question from saved predictions (26, 28, 29)

**What was the force error on each held-out dataset?** This is a useful first example for the results guide. Set `bundle_directory` to the folder that contains the numbered attempts, such as `attempt_001`. Both the predictions and the original split datasets must be available.

```python
from temper.result_analysis import make_metric
from temper.results_loading import load_latest_successful_attempt
from temper.schemas.metrics import DatasetErrors

selected = load_latest_successful_attempt(bundle_directory)
if selected is not None:
    attempt_dir, manifest_sha256, experiment = selected
    for row in make_metric("force_errors").compute(experiment):
        if isinstance(row, DatasetErrors) and row.dataset_role == "test":
            print(row.source_filename, row.pooled.values["rmse"], row.unit)
```

I ran this example on the repository’s small saved result. It printed `test_own.extxyz` and `test_cross.extxyz`, each with a root mean square error of 1.0 eV/Å. It omitted the training measurement. This also shows how to request just one metric for an existing experiment.

**Correct the guide.** The second returned value is a checksum string. The third contains the loaded experiment. The guide currently gives the wrong order. It also shows a `require_finite` option on `load_latest_successful_result`. That option belongs to `manifest.load_results`. In the bundle-building example, show how to select `training_unit` from the list returned by `load_training_units` using group, repeat and size.

**Explain the averaging.** Suppose one frame contains one atom with a force error of 2 eV/Å in each of the three directions. A second frame contains three atoms with zero error. TEMPER averages over all 12 components. The mean absolute error is `6 / 12 = 0.5` eV/Å. The root mean square error is `√(12 / 12) = 1` eV/Å. Averaging the two frames’ mean absolute errors would give 1 eV/Å. This distinction matters when comparing slabs of different thicknesses.

Two other short explanations would help readers interpret real results.

- `Si_Surface` can trigger surface metrics automatically. `SiSurface` does not, because the code looks for a separate word. The domain keeps only the metrics requested by every source file. A bulk file can therefore remove the surface metric even for a separately grouped slab.
- “Training error” covers the whole exported training file. MACE can reserve some of it for validation when no separate validation file is supplied. Some structures in that measurement may therefore have been excluded from fitting.

*Where* · [`docs/results-loading.md:204–213`][s31] · [`results_loading/attempts.py:114–126`][s32] · [`schemas/mlff_experiment_result.py:282–298`][s33] · [`docs/mlff-bundles.md:139–154`][s34] · [`docs/metrics.md:60–86`][s35] · [`schemas/info.py:169–187`][s36] · [`docs/mlff-bundles.md:680–683`][s37]

### Explain the choices people make before starting a calculation (10, 11, 27)

**Why did my requested random split use QUESTS?** In a JSON configuration, I typed `train_val_split_methd`, missing the “o”. TEMPER ignored it and selected the default, QUESTS. A misspelled `descriptor_k` also left the default of 32. Report unknown keys when reading the two fixed sets of split and QUESTS options. Leave free-form source descriptions and model settings alone.

[`schemas/split.py:108–147`][s38] · [`schemas/quests_adapter.py:98–112`][s39]

**Why does NEP-89 stop after I have prepared a job?** Fine-tuning requires a validation file. The example split omits it. In the split guide, tell NEP-89 users to set `write_validation` to `true` and leave at least one frame for validation. Check this requirement when the user pairs NEP-89 with training data, while there is still time to fix the split before submission. Other models and zero-shot calculations can keep their defaults.

[`docs/split_config.example.json:24–25`][s40] · [`mlff/pipeline/training_adapters/nep89.py:286–293`][s41]

**Why do I need a seed for QUESTS?** Explain that the split seed controls the initial draw. QUESTS ranks subsequent candidates. The current adapter docstring gives the impression that selection needs no seed. Also explain that random sampling computes descriptors to report entropy.

[`schemas/quests_adapter.py:15–23`][s42] · [`schemas/split.py:391–395`][s43] · [`splitting/split.py:237–249`][s44]

**What must I supply when constructing a bundle?** Replace `**data : object` in concrete class parameter lists with the named inputs readers see in PyCharm. For example, “Supply `training_unit` and `mlff_spec`. A new bundle has `files=None`. Call `write_submit_folder` to copy the inputs and record their locations before running the calculation.” Preserve the existing explanation of where original datasets must remain.

[`schemas/mlff_train_bundle.py:222–264`][s45] · [`schemas/train_unit.py:65–131`][s46]

The current `SplitConfig` docstring says “Whether to materialize validation datasets.” This proposed NumPy-style entry tells the reader what happens to the other frames.

```text
write_validation : bool, default False
    Write the remaining frames in the training and validation pool
    to a validation file for each training size. For example, if the
    pool has 80 frames and you train on 60, this file contains 20.
    With False, the split still records which frames remain.
    An empty validation set produces no file.
```

## Changes that would help maintainers

The first two changes remove code that people have to keep in sync. The others can wait until the next edit to those features.

**Running evaluation (3, 21).** The runner checks whether a test has replaced `run_evaluation` and changes the arguments it passes. The normal runner already supplies the matching bundle. My earlier mismatch required deliberately passing another bundle in Python. Use one call in production and tests. The documented call with the manifest and bundle directory already works. Update the test functions to match whichever signature is kept. Read the typed group and repeat fields directly in progress messages so PyCharm can follow renames.

[`mlff/pipeline/runner.py:440–445`][s47] · [`tests/test_results_loading.py:406–415`][s48] · [`entrypoints/split.py:249–257`][s49]

**Model settings (24).** MACE’s final-epoch settings appear in the builder and again in the training adapter. MatterSim lists the same six reserved options twice. A maintainer changing one rule has to find both copies. Define each model’s fixed choices once. Leave paths and settings that depend on the presence of stress labels with the code that prepares the run.

[`mlff/spec_builders/mace.py:105–118`][s50] · [`mlff/pipeline/training_adapters/mace.py:42–74`][s51] · [`mlff/spec_builders/mattersim.py:59–70`][s52] · [`mlff/pipeline/training_adapters/mattersim.py:22–31`][s53]

**Packaging (23).** The copying code for `bundle.write_submit_folder` sits behind three functions with the same name. Each stop repeats much of the same explanation. Keep the convenient bundle method and the writer. Remove the forwarding function if supported callers can move to those two. Keep optional model packages unloaded until needed.

[`schemas/mlff_train_bundle.py:323–373`][s54] · [`mlff/bundle_writers/__init__.py:9–73`][s55] · [`mlff/bundle_writers/base.py:46–50`][s56]

**Finding field references (22).** The job manager turns typed objects into dictionaries to find paths. Dotted strings used for IDs are also easy to miss during a rename. Use direct attribute access when resolving paths. Leave the ID calculation stable. Rewriting it for navigation alone would introduce a much larger risk to saved experiments.

[`job_management/manager.py:195–212`][s57] · [`schemas/split.py:643–665`][s58]

**Metric types (25).** A result may describe timing or prediction errors. PyCharm cannot infer the row type solely from a dictionary key. Show the `DatasetErrors` check in the example above. Call `make_metric` to see the named distance arguments. Keep the existing flexibility for adding new metrics.

[`schemas/metrics.py:315–318`][s59] · [`result_analysis/compute.py:53–76`][s60]

**Finding test data (30).** To find `FakeCalculator`, a reader follows imports through two other test modules. Put shared examples in `tests/conftest.py` and the simulated calculator and scheduler in test-only modules. Name tests after the behavior under study.

[`tests/test_results_loading.py:674`][s61] · [`tests/test_mlff_installed_runtime.py:22`][s62] · [`tests/test_mlff_runtime.py:25`][s63]

## What I would leave alone

### Remote collection (2, 14)

**No new collection checks recommended.** Two bundles can both have an `attempt_001`. They are in different bundle folders. Each submission also receives its own random token. For Slurm and PBS over SSH, the token determines the remote folder, and cleanup checks that folder’s ownership. Bohrium retrieves the archive through the saved job ID.

In the original test I made a simulated scheduler hand back a second bundle’s complete files. In a separate test I edited the recorded energy unit and updated the transfer checksum. Both interventions bypassed how the program normally produces or chooses the files. The tests established what the verifier accepts after that intervention. They provided no evidence of a real job mix-up or of the runner writing those incorrect units. I overstated their urgency. Leave the existing transfer checks and scientific checks during result loading in place.

*Where* · [`job_management/manager.py:1194–1219`][s64] · [`job_management/input_utils.py:61–80`][s65] · [`job_management/dispatcher.py:354–357`][s66] · [`job_management/dispatcher.py:1423–1431`][s67] · [`job_management/dispatcher.py:1635–1656`][s68] · [`mlff/pipeline/runner.py:116–132`][s69]

### Other cases that do not warrant immediate changes

**Overlapping training and test files or missing cross-tests (5, 7).** Someone builds a training record by hand with the same file in both roles, or gives the exporter an incomplete set of groups. The splitter already checks for overlapping frames. The command and documented example pass all groups. Keep the normal path simple. Explain the complete-list requirement for people exporting subsets in Python.

[`schemas/split.py:768–773`][s70] · [`entrypoints/split.py:259–268`][s71] · [`docs/data-splitting.md:154–162`][s72]

**Older saved files (9).** The field `test_manifests` became `evaluation_manifests` while the saved format still says version 1. Before sharing runs across releases, distinguish incompatible files and say which need regeneration. Updating file checksums cannot recreate missing predictions. I would skip automatic conversion.

[`schemas/mlff_experiment_result.py:209–218`][s73] · [`docs/results-loading.md:243–248`][s74]

**Error while saving progress (12).** A full disk or a failed write can hide the original error. The earlier test deliberately failed a write. When next editing evaluation, separate calculation errors from save errors so the user sees the original reason. Skip automatic retries and recovery files.

[`mlff/pipeline/evaluate_mlff.py:305–317`][s75]

**Editing a constructed record (13).** An invalid assignment can raise an exception and still leave the object changed. Editing a nested frame directly can leave an old ID. These matter to Python callers who modify and reuse the same object. Document the supported way to create a changed record. Revisit assignment if it is intended as a normal editing method. Avoid recomputing IDs whenever a field is read.

[`schemas/base.py:557–569`][s76] · [`schemas/base.py:603–621`][s77]

**Repeated prediction checksums (17).** Very large downloads may make repeated hashing noticeable. The earlier check counted reads without measuring their share of transfer time. Keep independent verification before later cleanup. Combine checks within one pass only if collection proves slow.

[`job_management/manager.py:267–269`][s78] · [`job_management/download_utils.py:157–163`][s79]

**Memory used by descriptors and force errors (19, 20).** A large domain can keep several groups’ arrays alive together. The force calculation also splits an array into frames and joins the pieces again. I have no measured peak memory for a representative workload. If memory becomes a limit, measure it first. Then consider processing one group at a time or computing pooled errors on the original array.

[`splitting/split.py:187–249`][s80] · [`result_analysis/errors.py:150–175`][s81]

**Installation scripts (31).** The installation test checks the numerical arrays only for held-out copper structures. It also looks for a `failed` state on submission and cleanup, although those fields never have that value. Correct those comparisons when editing the scripts. The existing result loader can inspect both training and test predictions from the same run. No extra training run is needed.

[`skills/install-temper-mlff/scripts/validate_roundtrip.py:165–193`][s82] · [`skills/install-temper-mlff/scripts/validate_roundtrip.py:209–215`][s83] · [`job_management/schemas/records.py:154–165`][s84]

## Evidence and limits

- **This revision.** I ran the split and bundle-creation entry points on temporary files with the project’s Python 3.14.7 environment. I used 100 artificial four-atom copper structures, one group, one repeat and CPU QUESTS. I counted calls while allowing the actual calculations and file reads to run. Bundle creation used a placeholder model file. No training was performed. I also exercised a misspelled JSON setting, both refresh cases and the force-error example.
- **Earlier review.** The full local suite recorded 751 passes, 6 skips and 4,642 warnings, mostly ASE/NumPy deprecations. The skips involved TorchNEP, Bohrium, Windows symbolic links and a Bash-dependent test. The earlier whitespace check flagged extra trailing blank lines in 17 files. I did not rerun the whole suite for this report revision.
- **Limits.** I did not submit a real job, test a remote host or train on a GPU. Local timings illustrate the cost of repeated work on one machine. The recommendations about PyCharm follow from the code’s types and imports. Only this report was revised.

[s1]: docs/split_config.example.json#L9-L12
[s2]: src/temper/utils/dataset_sizes.py#L82-L98
[s3]: src/temper/splitting/selectors.py#L182-L210
[s4]: src/temper/splitting/selectors.py#L266-L325
[s5]: src/temper/splitting/selectors.py#L437-L449
[s6]: docs/split_config.example.json#L2-L8
[s7]: src/temper/schemas/split.py#L327-L346
[s8]: src/temper/entrypoints/split.py#L107-L122
[s9]: src/temper/entrypoints/split.py#L156-L163
[s10]: docs/data-splitting.md#L241-L262
[s11]: src/temper/schemas/train_unit.py#L216-L257
[s12]: src/temper/splitting/io.py#L775-L783
[s13]: src/temper/entrypoints/job.py#L476-L493
[s14]: src/temper/result_analysis/performance.py#L46-L75
[s15]: docs/remote-jobs.md#L371-L383
[s16]: src/temper/entrypoints/create_bundles.py#L421-L446
[s17]: src/temper/result_analysis/compute.py#L131-L141
[s18]: src/temper/result_analysis/compute.py#L53-L94
[s19]: src/temper/schemas/train_unit.py#L321-L336
[s20]: src/temper/schemas/train_unit.py#L494-L522
[s21]: src/temper/splitting/io.py#L895-L945
[s22]: src/temper/entrypoints/create_bundles.py#L384-L387
[s23]: src/temper/schemas/base.py#L119-L122
[s24]: tests/test_training_unit_hashes.py#L113-L141
[s25]: src/temper/splitting/io.py#L451-L459
[s26]: src/temper/splitting/io.py#L775-L802
[s27]: src/temper/splitting/io.py#L815-L890
[s28]: src/temper/job_management/manager.py#L579-L617
[s29]: src/temper/job_management/manager.py#L1155-L1164
[s30]: src/temper/job_management/store.py#L98-L107
[s31]: docs/results-loading.md#L204-L213
[s32]: src/temper/results_loading/attempts.py#L114-L126
[s33]: src/temper/schemas/mlff_experiment_result.py#L282-L298
[s34]: docs/mlff-bundles.md#L139-L154
[s35]: docs/metrics.md#L60-L86
[s36]: src/temper/schemas/info.py#L169-L187
[s37]: docs/mlff-bundles.md#L680-L683
[s38]: src/temper/schemas/split.py#L108-L147
[s39]: src/temper/schemas/quests_adapter.py#L98-L112
[s40]: docs/split_config.example.json#L24-L25
[s41]: src/temper/mlff/pipeline/training_adapters/nep89.py#L286-L293
[s42]: src/temper/schemas/quests_adapter.py#L15-L23
[s43]: src/temper/schemas/split.py#L391-L395
[s44]: src/temper/splitting/split.py#L237-L249
[s45]: src/temper/schemas/mlff_train_bundle.py#L222-L264
[s46]: src/temper/schemas/train_unit.py#L65-L131
[s47]: src/temper/mlff/pipeline/runner.py#L440-L445
[s48]: tests/test_results_loading.py#L406-L415
[s49]: src/temper/entrypoints/split.py#L249-L257
[s50]: src/temper/mlff/spec_builders/mace.py#L105-L118
[s51]: src/temper/mlff/pipeline/training_adapters/mace.py#L42-L74
[s52]: src/temper/mlff/spec_builders/mattersim.py#L59-L70
[s53]: src/temper/mlff/pipeline/training_adapters/mattersim.py#L22-L31
[s54]: src/temper/schemas/mlff_train_bundle.py#L323-L373
[s55]: src/temper/mlff/bundle_writers/__init__.py#L9-L73
[s56]: src/temper/mlff/bundle_writers/base.py#L46-L50
[s57]: src/temper/job_management/manager.py#L195-L212
[s58]: src/temper/schemas/split.py#L643-L665
[s59]: src/temper/schemas/metrics.py#L315-L318
[s60]: src/temper/result_analysis/compute.py#L53-L76
[s61]: tests/test_results_loading.py#L674
[s62]: tests/test_mlff_installed_runtime.py#L22
[s63]: tests/test_mlff_runtime.py#L25
[s64]: src/temper/job_management/manager.py#L1194-L1219
[s65]: src/temper/job_management/input_utils.py#L61-L80
[s66]: src/temper/job_management/dispatcher.py#L354-L357
[s67]: src/temper/job_management/dispatcher.py#L1423-L1431
[s68]: src/temper/job_management/dispatcher.py#L1635-L1656
[s69]: src/temper/mlff/pipeline/runner.py#L116-L132
[s70]: src/temper/schemas/split.py#L768-L773
[s71]: src/temper/entrypoints/split.py#L259-L268
[s72]: docs/data-splitting.md#L154-L162
[s73]: src/temper/schemas/mlff_experiment_result.py#L209-L218
[s74]: docs/results-loading.md#L243-L248
[s75]: src/temper/mlff/pipeline/evaluate_mlff.py#L305-L317
[s76]: src/temper/schemas/base.py#L557-L569
[s77]: src/temper/schemas/base.py#L603-L621
[s78]: src/temper/job_management/manager.py#L267-L269
[s79]: src/temper/job_management/download_utils.py#L157-L163
[s80]: src/temper/splitting/split.py#L187-L249
[s81]: src/temper/result_analysis/errors.py#L150-L175
[s82]: skills/install-temper-mlff/scripts/validate_roundtrip.py#L165-L193
[s83]: skills/install-temper-mlff/scripts/validate_roundtrip.py#L209-L215
[s84]: src/temper/job_management/schemas/records.py#L154-L165
[s85]: AGENTS.md#L74-L84
[s86]: src/temper/job_management/input_utils.py#L125-L148
[s87]: src/temper/results_loading/result_loading.py#L184-L189
