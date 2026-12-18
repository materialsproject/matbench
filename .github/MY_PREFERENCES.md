# Mergatron preferences for materialsproject/matbench

Made by `setup.sh` in mergatron at commit `670c3d7`.

Keep this file in the repository's `.github/`, with the other mergatron
files. When mergatron changes, it makes new files from these
preferences instead of asking again. In mergatron, either:

- ask your agent: "Read CUSTOMIZE.md and update the mergatron files for
  materialsproject/matbench from its MY_PREFERENCES.md", or
- run `./setup.sh --preferences path/to/MY_PREFERENCES.md`. This reuses
  the setup options, but not the customizations: make those again from
  the list below.

## Setup options

`setup.sh --preferences` reads this block. Each line is a `setup.sh`
option without its `--`, then `=` and a value. `maintainer` repeats,
escalation contact first. Edit a line to change what the next run uses.

```text
repo = materialsproject/matbench
mode = mayhem
maintainer = @ardunn
maintainer = @liuxiaotong15
cron = weekly
max-prs = 100
mentions = on
autofix = on
pip-tools = no
allow-no-ci = no
autofix-retries = 3
ci-workflow = ci
ci-workflow = AlchemBERT CPU runtime
ci-workflow = rebuild-docs
scan = on
scan-cron = 0 16 1 * *
max-issues = 3
revisit = on
edit-github = yes
```

## Files

What this setup made, in the repository's `.github/`. Copying newer files
over these doesn't remove the ones an update no longer makes, so
`setup.sh --preferences` lists those for you to delete.

- `mergatron_rules.md`
- `mergatron.conf`
- `mergatron_lib.sh`
- `mergatron_git.sh`
- `mergatron_comment.sh`
- `mergatron_label.sh`
- `workflows/mergatron.yml`
- `mergatron_guard.sh`
- `mergatron_autofix_rules.md`
- `mergatron_autofix_publish.sh`
- `workflows/mergatron_autofix.yml`
- `mergatron_scan_rules.md`
- `mergatron_issue.sh`
- `workflows/mergatron_scan.yml`
- `MY_PREFERENCES.md`

## Customizations

Beyond the setup options: your answers, in your exact words, and what an
agent following `CUSTOMIZE.md` changed in these files to carry them out.
An update makes the changes again. `setup.sh` only carries this section
over.

**Answers:**

- Annoyance Factor (2026-12-14): "On a schedule, Again on PRs it touched
  last"
- Retry its own issue-fix PRs when CI fails (2026-12-14): "Yes, up to 3
  times"
- Merge and commit changes to `.github/` (2026-12-14): "Yes"
- Scan the repo on a schedule and open issues (2026-12-14): "Yes"
- How often the bot scans (2026-12-14): "monthly"
- How many issues each scan may open (2026-12-14): "3"
- Leakage threshold (2026-12-15): "minor suspicions of leakage should
  not require maintainer review or anything. Only when the model is
  sufficiently sure there is leakage should it say that and tag the
  maintainer."
- Maintainers (2026-12-15): "Include liuxiaotong15 as a maintainer."
- Nothing else recorded: the October 2026 setup conversation wasn't saved.
  The setup options above that have no answer here (mode, maintainer,
  weekly sweep, 100 PRs per sweep, mentions, "@claude fix") and the changes
  below are read from the files in use: together they are every difference
  between those files and what the template made.

**Changes** (files by their current names):

- `mergatron.conf`: the kinds of PR that merge, "@claude fix", and merging
  its own fixes are written out:

  ```text
  merge = deps
  merge = docs
  merge = tested
  merge = reviewed
  autofix_prs = on
  autofix_issues = on
  merge_own_fixes = yes
  ```
- `mergatron.conf`, protected files, before "Large or binary data":

  ```text
  # Leaderboard submissions: always reviewed by a human (see mergatron_rules.md):
  protected = benchmarks/*
  ```
- `workflows/mergatron_scan.yml`: the scan is monthly, on day 1 at 16:00
  UTC (`scan-cron = 0 16 1 * *` above), for the answer "monthly".
- `mergatron_rules.md`, "Domain risk areas": the "None listed yet" bullet
  becomes:

  ```markdown
  - `benchmarks/*`: leaderboard submissions. Review each one under
    "Benchmark submissions" below. Escalate it only when that review finds
    leakage (see there): for submissions, this replaces rule 1.
  - The evaluation machinery that keeps test data away from models:
    `matbench/task.py` (`get_train_and_val_data`, `get_test_data`,
    `include_target`, `record`, scoring), `matbench/bench.py`,
    `matbench/data_ops.py`, `matbench/constants.py`, the fold definitions in
    `matbench/matbench_*_validation.json`, the dataset metadata in
    `matbench/matbench_*_dataset_metadata.json`, and the scripts that make
    them (`scripts/mvb01_generate_validation.py`, `scripts/mbv01/*`). Review
    each change under "Leakage in the evaluation machinery" below.
  - Until more are listed, treat any change to formulas, constants, units,
    default parameters, or data files as a domain risk area.
  ```
- `mergatron_rules.md`: a new section before "Commands and actions" (was "When a maintainer tags you").
  It is the text in use until 2026-12-14, except two sentences (agent
  wording, not confirmed yet), changed because the bot now acts only
  through mergatron's scripts: "The labeler workflow adds it. If it is
  missing, say so in your comment: you can't add labels." (it can no
  longer run `gh pr edit`), and "Then one part per heading above, all
  inside the one collapsed `<details>` section: ..." (`mergatron_comment.sh`
  limits the words outside it).

  ```markdown
  ## Benchmark submissions

  A benchmark submission is a PR that adds or changes a folder
  `benchmarks/<benchmark name>_<algorithm name>/`. Every such PR must carry
  the `new_benchmark` label. The labeler workflow adds it. If it is missing,
  say so in your comment: you can't add labels. A submission puts results on
  the public leaderboard, which people cite. Review it with much more
  scrutiny than other PRs. Read every file in the folder: `info.json`, the
  source
  (`.py` or `.ipynb`), and any supporting files, plus the PR description.
  You can't open `results.json.gz` or fetch the cited papers, so judge the
  results from the source that produced them and the submission CI, and the
  paper from what `info.json` and the PR say about it.

  Check each point below. For each, say what you found and the evidence
  (file and line, or cell). If you can't tell, say so: never assume a point
  passes.

  **Data leakage.** This is the most important check. Any information from a
  test fold must not reach the model for that fold, directly or indirectly.
  Give a verdict: "leakage found" or "no leakage found", with the evidence
  for each point below. Say "leakage found" only when you are sufficiently
  sure: concrete evidence (file and line, or cell) that test information
  reaches the model, or pretraining data known to contain the task's
  materials or targets. A minor suspicion, a hunch, or a point you can't
  confirm is not leakage: the verdict is "no leakage found", and the open
  point becomes a question to the submitter inside the details.
  - Search the whole source in `gh pr diff`, notebook outputs included, for
    `get_test_data(`, `include_target`, `validation`, `folds_map`,
    `.test`, and direct loads of the full dataset (`load_dataset`,
    `matminer`, `task.df`). Check that each use is for prediction only.
  - Training, validation, early stopping, hyperparameter tuning, model or
    checkpoint selection, and ensemble weighting use only
    `task.get_train_and_val_data(fold)`. Never the test data, and never data
    from other folds' test sets.
  - The model predicts on `task.get_test_data(fold, include_target=False)`.
    Targets for the test fold are never loaded before `task.record`.
  - A fresh model is trained per fold. No model, scaler, or state carries
    over from one fold to the next.
  - Preprocessing (scalers, feature selection, imputation, PCA, target
    transforms) is fit on the training data of that fold only. Fitting on the
    full dataset, including test inputs, is leakage, even if unsupervised;
    flag it.
  - Hyperparameters were not chosen using the full dataset or the test folds,
    including in an earlier study the submission reuses. Check the paper and
    notes, not only the code.
  - **Pretrained and foundation models: overlap is leakage.** Most Matbench
    datasets come from Materials Project, JARVIS, or published experimental
    sets. A model (a graph network, universal interatomic potential, or other
    foundation model, used for fine-tuning, embeddings, or predicted
    energies/forces as features) pretrained on Materials Project, OQMD,
    JARVIS, Alexandria, OMat, MPtrj, sAlex, or similar likely saw the test
    structures, and often the same or a closely related property. Treat this
    as leakage, not only as a disclosure issue: if the pretraining data
    contains the task's materials or their targets (or a close proxy, e.g. MP
    DFT energies for `matbench_mp_e_form`), the verdict is "leakage found".
    If the pretraining data is unstated or you can't tell whether it
    overlaps, don't call it leakage: ask the submitter to name every
    dataset the model and its checkpoints were trained on. Stating the overlap in `info.json` does not make it OK, and
    never call such a submission ready to merge. Say how strongly it likely
    affects the result. Only a pretraining set shown to exclude the task's
    materials (e.g. the test folds removed before pretraining) clears it.
  - **Features from outside data.** Features looked up per material from a
    database (e.g. Materials Project properties, DFT results) can contain the
    target or a close proxy, e.g. the DFT band gap as a feature for
    `matbench_expt_gap`, or formation energy for `matbench_mp_e_form`. Flag
    any feature computed from the same calculations as the target.
  - **Other Matbench tasks.** Using another task's targets as features or for
    transfer learning can leak, since tasks share materials. Flag it.
  - Augmented or generated data must come only from that fold's training
    data.
  - A large-language-model method may have seen the datasets in its training
    text. Say so if relevant.
  - Per-fold results that are near perfect (e.g. MAE near 0 or ROC-AUC near 1)
    or much better on one fold than the others are a reason to look harder,
    not leakage on their own. Use the scores in the PR, notebook outputs, or
    notes.

  **Protocol and validity.**
  - Uses the folds Matbench defines; never re-splits, reshuffles, or drops
    samples.
  - Records predictions for every fold of every task it reports. Partial
    submissions (a subset of tasks) are allowed; partial folds are not.
  - Uses only the inputs the task gives: composition-only tasks are not given
    structures. A method that adds structure to a composition task (e.g. by
    lookup) must say so; flag it.
  - Classification predictions are in the form Matbench expects, and the
    metrics are not computed by the submitter in a way that differs from
    Matbench's.
  - The submission CI (`scripts/test_submission.py`) passes: required files,
    `info.json` fields, valid results, unique `algorithm` name, no file over
    10 MB besides the results.

  **Reproducibility.**
  - The source contains all code to train and predict on every reported task,
    including the `mb.record(...)` calls. No hidden steps, missing files, or
    paths to the author's machine.
  - `requirements` pins the versions used, including `matbench`.
  - Random seeds are set, or the notes say how results vary between runs.
  - Compute used (hardware, time) is in the notes, if training is expensive.

  **Scientific soundness.**
  - Summarize the method: model, inputs, training procedure, and what is new
    compared with earlier entries.
  - Compare the results with the current leaderboard for each task. A large
    jump over the best entry, or a result much better than the cited paper
    reports, needs an explanation. Look harder for leakage before accepting
    it.
  - Check that `algorithm_long`, `notes`, and the cited references describe
    what the code actually does. Flag any claim the code doesn't support.
  - Check that a new version of an existing entry (same algorithm, new
    version) explains what changed.

  **Scope.**
  - Only files under the one `benchmarks/` folder change. Changes to core
    code, data, docs, or the leaderboard pages belong in a separate PR.
  - Flag anything in the source that is unsafe to run: network downloads of
    unpinned code or weights, `pickle` loading of untrusted files, shell
    commands.

  Post this review as one comment on every benchmark submission, in every
  mode. Escalate (rule 1) only when the verdict is "leakage found", and put
  that verdict in a `[!CAUTION]` alert. Otherwise don't escalate: no tag,
  no review request, no `review requested` label, even though
  `benchmarks/*` is a domain risk area and protected. The bot never merges
  a submission (the guard refuses protected files); a maintainer does.
  Unlike other comments, give the full detail here. Put the bottom line
  first: the leakage verdict, any protocol problems, and what the submitter
  or maintainer must do. Then one part per heading
  above, all inside the one collapsed `<details>` section:
  `.github/mergatron_comment.sh` refuses a comment with more than
  `max_comment_words` outside it. Ask the submitter directly about anything
  you couldn't determine, e.g. what the pretraining data was.
  ```
- `mergatron_rules.md`: a second new section, after "Benchmark
  submissions":

  ```markdown
  ## Leakage in the evaluation machinery

  A change to the evaluation machinery (see "Domain risk areas") can leak
  test data into every submission at once, or change results already on the
  leaderboard. Escalate it in every mode. In the comment, give a leakage
  verdict as for submissions, and check:

  - `get_train_and_val_data(fold)` still returns only that fold's training
    ids, and `get_test_data(fold)` only its test ids.
  - `get_test_data` still leaves out targets by default
    (`include_target=False`), for every `as_type`.
  - Train and test ids of each fold stay disjoint, and each sample is in
    exactly one test fold. Folds, seeds, and shuffling do not change.
  - No other public method or attribute newly exposes test targets or fold
    ids before `record` is called.
  - `record` and scoring compare against the true test targets, with the
    same metrics as before.
  - Dataset contents and metadata (targets, ids, sample counts) do not change
    silently. If they change, every leaderboard result for that task is
    affected; say so.
  ```
- `mergatron_rules.md`, "claude_answer" (was "When a maintainer tags you"): one more bullet after
  "On an issue":

  ```markdown
  - **On a benchmark or leaderboard result:** if the question is about a
    submission or a result on the leaderboard, read its folder under
    `benchmarks/` and check it for leakage as in "Benchmark submissions".
  ```
- `mergatron_rules.md`, "Writing comments", "Style for this repo":

  ```markdown
  - Ultra short and to the point. Give detail only if necessary.
  - Exception, benchmark submissions: examine the submission in depth, as in
    "Benchmark submissions". Explain every scientific point and the methods in
    full detail.
  ```
- `mergatron_autofix_rules.md`, "Make the change", "Code style for this
  repo":

  ```markdown
  - Very pythonic and robust. This is a benchmarking library: write code to
    that standard, not throwaway code.
  ```
- `workflows/mergatron.yml`, "Create missing labels": `"new_benchmark"` is
  added to the labels it creates. The repo's own `.github/workflows/labeler.yml` adds that label,
  every 30 minutes, to open PRs that change `benchmarks/**` or
  `**/results.json.gz`. Mergatron doesn't make that file; keep it.
- `workflows/mergatron.yml`, `workflows/mergatron_autofix.yml`,
  `workflows/mergatron_scan.yml`: `actions/checkout@v7` instead of the
  template's `@v4`. The repo's workflows already use `@v7`; Dependabot
  keeps them current.
