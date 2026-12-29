# Repository workflow

- Use `main` as the integration branch for validated changes. Make edits and commits on a work branch, then merge the tested result into `main`.
- Before editing, inspect the current branch and working tree. If currently on `main`, create a branch at the current HEAD while preserving all existing changes. Never discard changes to obtain a clean tree.
- Use `feature/<topic>` for features, `fix/<topic>` for fixes, and `experiment/<topic>` for changes to training or evaluation code. Use `work/<topic>` temporarily when existing changes mix several tasks.
- Do not merge a mixed temporary branch into `main` as one completed feature. Separate changes by purpose and validate the affected behavior before integration.
- Uncommitted files are not stored in a branch commit. Preserve them with a commit or a verified local backup before switching to a different revision or reorganizing work.
- Keep run-specific settings and results in their experiment folders; a new run using the same code does not require a new branch. Record the source commit and configuration when preparing new runs.
- Preserve unique old branch commits with a tag or backup before removing their branch names. A branch name alone is not evidence that its changes were merged.
- Read [the Git workflow](01_Project/docs/GIT_WORKFLOW.md) for the transition state and merge procedure.

# Running experiments and local data

- Keep active training and result reporting running during Git organization. Do not modify their frozen code, recipe, environment, datasets, or checkpoints as part of branch cleanup.
- Model weights, recordings, datasets, virtual environments, and run artifacts are excluded from Git. Do not force-add them during source organization.
- Do not access the D: drive.

# Current dataset selection

- For new dataset preparation or current-use inventories, read `02_Datasets/학습준비/current-selection.json` and its versioned selection policy. Preserve frozen experiment inputs and historical metrics.
- Apply the policy's full `excluded_speakers` list and the annotation-tag exclusions to train, dev, test, and monitor before converting labels. The 2026-12-23 v2 decision covers 20 registered speakers, including the previously excluded 3세 청취번호 04 (`AIHUB_108:68790655baf23fc1a8d05121`), 3세 학습 85d27c03, 5세 테스트 5297c461, and 17 speakers with piano background audio.
- Preserve raw recordings, labels and the original speaker splits. The age-four 07 speaker is part of the confirmed exclusions. The age-four 17 examples remain review observations. See [the dataset decision](01_Project/docs/DATASET_STATUS_2026-12-23.md) for counts and provenance.

# IPA training reports

- Include the previous best (lowest) PER from earlier completed evaluations in the same experiment and validation split, excluding the current evaluation, plus the current-minus-previous-best difference in percentage points. Mark a new best when the unrounded PER is lower. Match manifest hash, metric and utterance count; do not use the trainer's significant-improvement threshold or its current best value as historical data. Say no prior result exists for a split's first evaluation.
- For `hubert-huge-ipa-20261214`, include the existing final Huge jamo-to-IPA model's PER and the current-minus-baseline difference in future reports. The user's term "large" refers to this existing Huge model.
- Read the baseline from `04_Models_and_Experiments/hubert-huge-ipa-20261214/main/reporting/baselines/monitor.json` for intermediate monitor reports. Compare only completed results with the same manifest hash, IPA metric, and utterance count. Never compare a monitor PER against full-dev or test PER.
- The baseline uses the same frozen IPA conversion and age-equal metric; its CPU FP32 evaluation is independent of training. Until it completes, say the comparable baseline is being calculated and do not substitute an old CER or a score from the 129 local recordings.
- `01_Project/python/tools/child_ipa_finetune/comparison_watch.py` extends the existing reporter without editing frozen training code. Report acknowledgment remains compatible with the frozen `code/ipa_watch.py --config ... --ack ...` command.
