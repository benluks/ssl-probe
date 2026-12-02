# ssl-probe

Tools for probing speech representations for frame-level acoustic and paralinguistic attributes.

The project uses [Quick Convert](https://github.com/benluks/quick-convert) for datasets, speech representations, and training infrastructure while keeping probing targets, frame alignment, statistics, and experiment workflows local to this package.

## Setup

The project uses Python 3.11+ and uv:

```bash
uv sync --group dev
```

Quick Convert is resolved from its GitHub repository by default. This source is part of the
package metadata, so installing the built wheel resolves the same dependency. For local
development against a Quick Convert checkout, install that checkout editable in the environment
after syncing.

## CLI

The installed command is `ssl-probe`:

```bash
ssl-probe --help
ssl-probe train --help
ssl-probe correlate --help
ssl-probe precompute opensmile --help
ssl-probe precompute knnvc --help
ssl-probe precompute speaker-stats --help
```

### Train a probe

```bash
ssl-probe train \
  --root /path/to/LibriSpeech \
  --train-split train-clean-100 \
  --val-split dev-clean \
  --encoder wavlm \
  --encoder-kwargs '{"layer": 6}' \
  --target logf0 \
  --target-normalization standardize \
  --smile-root features/opensmile/librispeech
```

The openSMILE feature store defaults to `features/opensmile/<dataset>`. Pass
`--smile-root` when the features live elsewhere. Run names describe the target, dataset,
encoder, probe nonlinearity, and context size without assuming a conversion system. Use
`--experiment-label` to distinguish an explicit data or experiment variant:

```bash
ssl-probe train \
  --root /path/to/converted/LibriSpeech \
  --smile-root features/opensmile/knnvc-original-librispeech \
  --experiment-label knnvc-original \
  --encoder w2vbert \
  --target logf0
```

The probe itself is a plain PyTorch module. Quick Convert's Lightning training adapter and pipeline infrastructure are used only for training orchestration.

For datasets that need a custom train/validation partition, pass a pair of Quick Convert flat
manifests instead of `--root` and named splits. The manifests must contain `utt_id`, `path`, and
`split` columns. For CLAC, Quick Convert can build a flat manifest and split speakers disjointly:

```bash
export QUICK_CONVERT_CLAC_ROOT=/path/to/CLAC-Dataset

quick-convert build_flat_manifest_clac
python -m quick_convert.cli.split_manifest \
  --input outputs/clac/manifest.csv \
  --train-output outputs/clac/speaker_split/train.csv \
  --valid-output outputs/clac/speaker_split/val.csv \
  --strategy group-disjoint \
  --group-col spkid \
  --valid-fraction 0.1 \
  --seed 115

ssl-probe train \
  --dataset clac \
  --train-manifest outputs/clac/speaker_split/train.csv \
  --val-manifest outputs/clac/speaker_split/val.csv \
  --smile-root features/opensmile/clac \
  --encoder wavlm \
  --encoder-kwargs '{"layer": 6}' \
  --target logf0 \
  --target-normalization standardize \
  --context-size 3 \
  --hidden-dim 512 \
  --frame-batch-size 1024 \
  --max-steps 10000 \
  --val-check-interval 2000 \
  --spk-id-template '{path.stem}'
```

CLAC manifest IDs already have the form `elicitation/speaker`, so manifest-backed training uses
the common openSMILE root directly rather than appending one named split. Omit
`--target-normalization standardize` for classification targets such as the bin targets.

The target registry covers all 25 eGeMAPSv02 low-level descriptor columns. Derived pitch and
formant targets such as `smn_logf0`, `voiced`, `semitone`, and `f1_bin` remain available in
addition to the continuous source targets. For regression, `--target-normalization standardize`
computes mean and standard deviation from valid transformed training frames, trains against
z-scored values, and reports metrics on the unstandardized transformed scale. The fitted moments
are written to `target_standardization.json` in the run directory. Pearson correlation and
concordance correlation are reported alongside MAE, MSE, RMSE, and R².

The representation encoder is not tied to WavLM. Quick Convert owns the built-in aliases
`dac`, `emotion2vec`, `pros2vec`, `s3tokenizer`, `w2vbert`, and `wavlm`. Any Quick Convert
`ContentEncoder` subclass can also be selected by dotted class path:

```bash
ssl-probe train \
  --root /path/to/LibriSpeech \
  --encoder quick_convert.components.encoders.content.W2VBertContentEncoder \
  --encoder-kwargs '{"layer": 12}' \
  --target logf0
```

The encoder must expose its required `sample_rate` and `frame_hz`. Probe targets are sampled
at encoder-frame times using the encoder and openSMILE timebases; they are not stretched
proportionally to the encoder sequence length. Existing openSMILE outputs without frame-rate
metadata are treated as the standard 100 Hz low-level-descriptor stream.

For encoders that return multiple layer vectors per frame, either select a layer through the
encoder's own constructor arguments or train Quick Convert's weighted-sum fusion jointly with the
probe:

```bash
ssl-probe train \
  --root /path/to/LibriSpeech \
  --encoder s3tokenizer \
  --encoder-kwargs '{"representation": "encoder", "layer": -1}' \
  --layer-fusion weighted-sum \
  --target logf0
```

The layer count is inferred for Quick Convert's WavLM, W2V-BERT, and S3Tokenizer encoders. For an
arbitrary dotted-path encoder whose model metadata does not expose the count, pass
`--num-layers`. Fusion stays inside the plain `Probe` module, so its softmax-normalized layer
weights are learned with the probe rather than frozen during feature extraction.

During training, the normalized weights are logged as per-layer scalar histories and as a bar
chart through Quick Convert's media-logger abstraction. The default logging interval is 1,000
optimizer steps and can be changed with `--layer-log-interval`. At the end of training,
`layer_weights.json` is written to the prepared run directory with both the learned logits and
normalized weights. The weights also remain part of the probe checkpoint.

### Precompute openSMILE features

```bash
ssl-probe precompute opensmile \
  --root /path/to/LibriSpeech \
  --dataset librispeech \
  --splits train-clean-100 dev-clean
```

### CLAC KNN-VC resynthesis correlations

CLAC uses split-qualified utterance IDs such as `picnic/1234`. To resynthesize
WavLM layer 6 with the KNN-VC HiFiGAN checkpoint trained on original features,
then compare frame-level openSMILE features:

```bash
export QUICK_CONVERT_CLAC_ROOT=/path/to/clac
SPLITS=(picnic rainbow max_phonation smr)

ssl-probe precompute knnvc \
  --root "$QUICK_CONVERT_CLAC_ROOT" \
  --dataset clac \
  --splits "${SPLITS[@]}" \
  --hifigan-ckpt original \
  --out-root converted \
  --out-folder knnvc_l6_original

ssl-probe precompute opensmile \
  --root "$QUICK_CONVERT_CLAC_ROOT" \
  --dataset clac \
  --splits "${SPLITS[@]}" \
  --out-folder clac

ssl-probe precompute opensmile \
  --root converted/knnvc_l6_original/clac \
  --splits "${SPLITS[@]}" \
  --out-folder knnvc_l6_original_clac

for split in "${SPLITS[@]}"; do
  ssl-probe correlate "$split" \
    --feature-root features/opensmile \
    --original clac \
    --converted knnvc_l6_original_clac
done
```

The converted-audio extraction intentionally omits `--dataset clac`: KNN-VC
writes FLAC files, while the original CLAC dataset configuration selects WAV
inputs. The generic loader preserves the same split-relative output layout.

## Development

Formatting, linting, tests, and a wheel smoke test run in GitHub Actions. The corresponding local checks are:

```bash
uv run ruff format src/ssl_probe tests
uv run ruff check --select B,E4,E7,E9,F,I,UP src/ssl_probe tests
uv run pytest
```

### Model-backed smoke tests

Real-model tests are excluded from the fast suite because they install optional dependencies and
download checkpoints. To verify S3Tokenizer's real 12-layer output and trainable fusion path:

```bash
uv sync --group dev --group model-test
SSL_PROBE_RUN_MODEL_TESTS=1 uv run --no-sync pytest -m model tests/model
```

The S3Tokenizer ONNX checkpoint is downloaded to `~/.cache/s3tokenizer`. The same test can be
run on GitHub by manually dispatching the **CI** workflow; its `model-smoke` job caches that
checkpoint between runs.

The package uses a `src/` layout; importable code lives under `src/ssl_probe/`.


### Sweep the acoustic encoders

The same 28 LibriSpeech targets can be run for a selected encoder with
`SWEEP_ENCODER`. With this variable set, IDs 0–27 select targets for that
encoder. Without it, the original 56-task W2V-BERT/S3Tokenizer sweep is unchanged.
SPEAR and emotion2vec use transformer block states with a learned weighted sum.
PASE+ uses its pretrained projected CNN skip stages plus the final aggregate
frontend output, aligned by the upstream crop/mean operation. No new projection
parameters are trained. This is a multistage CNN fusion rather than a transformer
layer sum. All three presets use weighted-sum fusion. Emotion2vec/PASE+ output
labels have a `-wsum` suffix to keep earlier final-only completion markers separate. `ENCODER_KWARGS` is JSON
passed directly to the Quick Convert constructor (it replaces the preset).
Use a distinct `ENCODER_LABEL` when comparing checkpoint variants so their
completion markers and outputs do not overlap.

Install the Quick Convert version containing the new adapters first (PR #43
in benluks/quick-convert; until merged, use its feature/acoustic-content-encoders
branch). In the ssl-probe environment, install the corresponding optional extra,
for example:

```bash
uv pip install --python .venv/bin/python 'quick-convert[spear] @ git+https://github.com/benluks/quick-convert.git@feature/acoustic-content-encoders'
```

Use `[emotion2vec]` or `[pase]` for those backends. The published PASE+ config
also requires upstream torchqrnn/CuPy compatible with your CUDA installation;
the extra does not install those legacy dependencies. Obtain `PASE+.cfg` and
`FE_e199.ckpt` from the official santi-pdp/pase release. Keep the config unchanged
so it matches the trained architecture. VoiceFM and CARE are omitted.

Preview commands before running:

```bash
SWEEP_ENCODER=spear DRY_RUN=1 scripts/run_librispeech_weighted_sum_sweep.sh 0
```

Run SPEAR (automatically downloads its model and remote Python implementation):

```bash
SWEEP_ENCODER=spear INFERENCE_FRAME_BUDGET=300 \
  scripts/run_librispeech_weighted_sum_sweep.sh
```

The budget counts encoder frames and controls audio extraction separately from
`FRAME_BATCH_SIZE`, which controls probe training. All-layer SPEAR extraction
can use substantial GPU memory. Lowering the budget reduces batching, but a
single long utterance may exceed it. Start with one target at `MAX_STEPS=100`
and `VAL_CHECK_INTERVAL=50` before running the full sweep. Set a separate
`OUT_ROOT` for that smoke run so its completion marker does not skip the
full training job.

```bash
SWEEP_ENCODER=emotion2vec scripts/run_librispeech_weighted_sum_sweep.sh

SWEEP_ENCODER=paseplus \
ENCODER_KWARGS='{"config_path":"/absolute/path/PASE+.cfg","checkpoint_path":"/absolute/path/FE_e199.ckpt","layer":null}' \
  scripts/run_librispeech_weighted_sum_sweep.sh
```

Existing `LIBRISPEECH_ROOT`, `SMILE_ROOT`, optimizer, seed, output, and restart
controls still apply. Targets are aligned using the selected encoder's frame
rate; the OpenSMILE feature store can be reused. Check W&B's `layer_fusion` when
comparing earlier final-representation runs against weighted-sum runs.
If overriding `ENCODER_KWARGS`, include `"layer":null` for these all-layer presets.

### Jitter period-count experiments

Extract separate eGeMAPSv02 stores with a different minimum period count:

```bash
ssl-probe precompute opensmile \
  --root /cfs/collections/librispeech/LibriSpeech \
  --dataset librispeech --splits train-clean-100 dev-clean \
  --jitter-min-periods 4 --out-folder librispeech_jitter_p4

SMILE_ROOT="$PWD/features/opensmile/librispeech_jitter_p4" \
OUT_ROOT="$PWD/outputs/sweeps/jitter_p4" \
  scripts/run_librispeech_weighted_sum_task.sh 11
```

Use 3 instead of 4 (and `p3` in both paths) for the three-period experiment.
Task 11 probes W2V-BERT jitter; task 39 probes S3Tokenizer jitter. The default
remains two periods. This is a minimum cycle count, not a fixed-duration window;
the pitch window (60 ms), hop (10 ms), and smoothing remain unchanged. Shimmer
uses the same component and is affected too. Low-pitched frames can hit the
pitch-window limit, so compare valid-frame coverage alongside probe scores.

Extraction metadata records the period count. Conflicting settings in an
existing store are rejected; fallback extraction uses the recorded setting.
Legacy metadata without a period count is interpreted as the default of two.

### Fine-tune an encoder for one target

Use utterance batches for both the frozen baseline and fine-tuned comparison.
The encoder runs inside the training step, followed by the same frame alignment,
valid-target mask, context windows, probe and metrics as ordinary frame probing.

```bash
uv run ssl-probe train \
    --root /cfs/collections/librispeech/LibriSpeech \
    --encoder wavlm --encoder-kwargs '{"layer":6}' \
    --target jitter --context-size 3 --hidden-dim 512 \
    --train-split train-clean-100 --val-split dev-clean \
    --batch-mode utterances --inference-frame-budget 300 \
    --lr 1e-3 --max-steps 10000 --warmup 0.05
```

Run the same command with `--train-encoder --encoder-lr 1e-5` for fine-tuning.
Run names distinguish `online-frozen` from `finetuned`. Choose the same encoder
layer/fusion, target store, normalization and splits for both runs. Weighted-sum
fusion works with this path too; configure the encoder to return all layers.

In utterance mode, one optimizer step uses all valid context centers from one
padded audio batch. `--frame-batch-size` controls only the original frame mode;
`--inference-frame-budget` controls audio batching (default 300 in utterance mode).
A single longer utterance may exceed that budget; it is not a truncation limit.
Steps therefore are not directly comparable with older shuffled-frame runs.
Batches without valid targets skip optimization. Validation uses the updated
encoder without gradients. Frozen encoders remain in evaluation mode; fine-tuned
encoders follow training mode. Backends must support autograd; WavLM is the first
pretrained backend verified with the Quick-Convert smoke check.

Fine-tuned encoder weights are included in Lightning checkpoints alongside the
probe and optimizer/scheduler state; frozen encoder weights are omitted and must
be reconstructed from the run's recorded encoder configuration. Target
standardization remains optional (`--target-normalization standardize`), uses
training targets only, and leaves reported metrics on the original transformed
scale. Encoder and probe gradient norms are logged separately.

### Evaluate an existing regression checkpoint

Evaluation freezes the probe and encoder, restores fine-tuned encoder and learned
layer-fusion weights when present, and uses the training context and normalization.
It does not load training data or update parameters. Only load trusted checkpoints.

```bash
ssl-probe evaluate \
  --checkpoint 'outputs/jitter/original_librispeech_wavlm_l6_gelu_c3/ssl-probe/2g19j9lh/checkpoints/epoch=1-step=10000.ckpt' \
  --config /path/to/saved-run-config.yaml \
  --root "$QUICK_CONVERT_CLAC_ROOT" \
  --dataset clac --split max_phonation \
  --smile-root features/opensmile/clac \
  --device cuda \
  --out-dir outputs/evaluations/2g19j9lh/max_phonation
```

`--config` can be omitted when a complete `config.json`, `config.yaml`, or
`hparams.yaml` is found near the checkpoint. Older checkpoints require the original
training arguments, for example a W&B config export in JSON/YAML. Required keys are
`encoder`, `target`, and `context_size`; also preserve `encoder_kwargs`, `hidden_dim`,
`nonlinearity`, `layer_fusion`, `num_layers`, `train_encoder`, and
`target_normalization` if used. Standardized runs require the saved
`target_standardization` (mean/std/count), either in the configuration or a nearby
`target_standardization.json`; evaluation never estimates it from evaluation data.
Missing or mismatched model weights cause an error.

CLAC feature IDs include the elicitation directory, so `--smile-root` is the
**dataset-level** directory, not `features/opensmile/clac/max_phonation`.
Precompute targets first with `ssl-probe precompute opensmile --root
"$QUICK_CONVERT_CLAC_ROOT" --dataset clac --splits max_phonation --out-folder clac`.
Use the same openSMILE extraction settings as training (including jitter periods).

Outputs: `metrics.json`, `predictions.csv`, and `scatter.png` with an identity line.
Scores are on the target's transformed scale, with training standardization undone.
Metrics include pooled frames, per-speaker scores, and equally weighted speaker
means. Undefined R²/correlation values are JSON null. The constant baseline uses
the evaluation-set mean and is a descriptive oracle baseline. Empty utterances
are listed; an entirely empty evaluation fails. Non-finite predictions fail.
CLAC speaker grouping defaults to the file stem; override `--spk-id-template` if
your filenames use a different convention. `--manifest` can replace `--root`;
its rows must already select the desired evaluation recordings.

Audio is encoded one utterance at a time to avoid padding-dependent predictions;
`--frame-batch-size` controls probe inference batches and `--device` defaults to CPU.

### Diagnose frozen frame/online parity

Before another full training run, run a bounded diagnostic on the cluster:

```bash
uv run --no-sync ssl-probe diagnose-frozen \
  --root /tmp/u036742/librispeech/LibriSpeech \
  --smile-root features/opensmile/librispeech \
  --device cuda --utterances 16 --updates 5 \
  --out-dir outputs/diagnostics/frozen-parity
```

Defaults match the original WavLM layer-6 jitter probe: context 3, hidden width
512, GELU, no target standardization, LR 1e-3, weight decay 1e-4, 10k-step cosine
schedule and 5% warmup. Use `--target-standardization '{"mean":...,"std":...,"count":...}'`
only when reproducing a standardized experiment; statistics are never estimated
from the diagnostic subset. `--schedule-steps` and `--warmup` set the common
schedule in the two controlled arms.

Add `--check-encoder-rng` to test whether constructing a second encoder, as the
historical training command did for validation, changes probe initialization.
This loads one extra model and restores RNG state afterward. The
`encoder_initialization` report describes the installed encoder implementation;
it cannot establish behavior of an unavailable historical Quick-Convert revision.

The command selects a reproducible bounded audio subset, scans duration headers
only for those selected files, and compares:

- offline inference-mode extraction against online no-grad extraction using the
  same audio batches, including frame IDs, contexts and transformed targets;
- extraction under frame-mode's larger audio budget (10240) against online's
  smaller budget (300), to expose padding/batching-dependent features;
- actual frame and frozen-online training-module steps with identical initialization,
  audio-derived frame batches, optimizer and schedule: predictions, losses,
  gradients, parameter updates, LR and encoder freeze/eval state;
- native batching statistics on the selected subset (shuffled fixed-size frame
  batches versus whole utterance batches).

`report.json` contains detailed results and the selected utterance IDs. The
command creates no W&B run and saves no model. A mismatch exits nonzero *after*
writing the report. A pass establishes controlled implementation parity only;
it does not establish equal full-run convergence or historical-code parity.
The native frame statistics use a globally shuffled selected pool, rather than
reproducing the historical streaming shuffle order. Full-run frame exposure and
batch weighting must still be matched separately. The real pretrained encoder
and audio/features must be available where the command runs.

### Precompute from a private dataset configuration

For indexed or segmented datasets, pass a trusted Hydra YAML containing a
`dataset` node. Interpolations can refer to other nodes in the same file;
only the dataset node is instantiated. Dataset configuration code is executed,
so use configurations you trust. Keep private configurations outside version control.

```bash
ssl-probe precompute opensmile \
  --dataset-config /path/to/private_dataset.yaml \
  --out-folder indexed_speech \
  --limit 10
```

Remove `--limit` for the full extraction. Existing Parquet files are skipped.
The configured sample IDs and splits determine the output layout; unsplit
datasets write directly under `features/opensmile/indexed_speech`.
The extraction settings must match those used for the comparison feature store.

### Resume extraction and inspect failed samples

Cached feature paths are checked from sample metadata before audio is loaded.
To process the remaining samples even if individual recordings cannot be decoded:

```bash
ssl-probe precompute opensmile \
  --dataset-config /path/to/dataset.yaml --out-folder indexed_speech \
  --on-error skip
```

The default `--on-error raise` still stops at the first extraction failure.
Both modes append failure details to `<out-root>/<out-folder>/_errors.jsonl`,
including run ID, time, dataset index, utterance ID, source path, split, start/end,
processing stage and traceback. Failed samples produce no Parquet file and are
retried on the next invocation. The log is history: an old entry can refer to a
sample that succeeded in a later run.

`_extraction_summary.json` describes the latest invocation: selected, cached,
written and failed counts, plus `complete`, `completed_with_errors` or
`interrupted` status. With skip mode, the entire selected index is traversed;
if any samples failed the command exits nonzero **after** processing the rest.
Review the missing samples before using the feature store for training or
comparing distributions. Skipping a decode error does not correct its cause.

Storage errors still stop extraction. New Parquet files are written atomically
so interrupted writes do not become cache hits. Existing files from older runs
are assumed valid; their contents and annotation provenance are not revalidated.

### Compare saved acoustic target distributions

`feature-stats` reads saved Parquet columns only; it never extracts audio or
encoder features. By default it audits all 25 resource-free regression targets.
Use `--targets jitter shimmer hnr logf0` for a smaller first comparison.

```bash
ssl-probe feature-stats \
  --feature-root features/opensmile/indexed_speech \
  --dataset-config /path/to/dataset.yaml \
  --out outputs/feature_stats/indexed_speech.json

ssl-probe feature-stats \
  --feature-root features/opensmile/librispeech \
  --splits train-clean-100 \
  --speaker-regex '(?:^|/)([0-9]+)-[0-9]+-[0-9]+$' \
  --out outputs/feature_stats/librispeech_train100.json
```

The YAML supplies metadata rows and a `spkid` resource by default (override with
`--speaker-resource`). Linked participant identities are taken from that resource,
not inferred from recording names. The configured sample IDs select feature files;
missing IDs are reported and extra files outside the selected dataset are ignored.
Use the same bounded/partitioned dataset config as extraction. Instantiation uses
`load=[]`, but any configured index audit, such as ffprobe boundary checks, still
runs. No waveforms are loaded. With a feature store alone, `--speaker-regex` must
capture exactly one speaker ID from each split-relative feature ID; unmatched IDs
fail. Omit both grouping options for pooled statistics only.

The report includes zero and nonfinite rates, mask-valid coverage, mean, population
standard deviation, minimum/maximum, median, IQR and tail percentiles. It reports
**raw values on valid frames** separately from transformed probe targets, using
`FrameTarget.apply` and float32 values exactly as the probe's source-target reader.
For example, jitter is positive then log1p-transformed, shimmer is positive, and
HNR is finite and nonzero (negative HNR is retained). Statistics use the source
feature timebase, before subsampling/alignment to an SSL encoder's frame rate.
They do not introduce an independent voicing/reliability mask.

Only selected registered source columns are read: timestamps cannot conceal an
all-NaN acoustic file. Read/schema errors, empty files and files with all selected
features nonfinite are listed. Read errors produce a report and nonzero exit.
A file with no target-valid frames contributes coverage counts but no distribution
values. Missing data are never replaced by zero.

Counts, moments and per-speaker summaries use **all valid frames**. Percentiles
use a bounded, uniform frame sample of at most 100,000 values per target, controlled
by `--quantile-samples` and `--seed`; reports label whether quantiles are exact.
Sampling retains the smallest independent random priorities across the scan.
Use `--limit 20` for a smoke run; the first files are not a representative subset.

Within/between-speaker population variance is reported with both frame and equal
speaker weighting. With frame weights, within + between equals pooled variance.
Equal speaker moments weight each speaker equally; pooled percentiles still weight
frames equally. Per-speaker moments are included for further inspection. These
summaries describe the observed speakers and recordings, not unbiased estimates
of population effects or proof of disease-related variation.

Run the same targets/options on each store and compare the JSON reports. Check
`extraction_metadata` first, particularly jitter period count, frame rate and
feature set/level; metadata absent from legacy stores cannot establish parity.
Conflicting settings within one store are rejected. Wider spread can also reflect
recording conditions; predictability on unseen speakers requires a later probe.

### Train the frozen jitter reference on an indexed dataset

The best completed weighted-layer frozen jitter reference by logged final
validation CCC is SPEAR, context 7: run
[19p0z4sr](https://wandb.ai/benluks-inesc-inesc-id/ssl-probe/runs/19p0z4sr)
(CCC 0.5372, R² 0.3712). This is distinct from encoder-fine-tuning results.

Prepare an explicit participant-disjoint split from a trusted dataset YAML and
existing feature store:

```bash
uv run ssl-probe prepare-split \
  --dataset-config /path/to/dataset.yaml \
  --smile-root features/opensmile/indexed_speech \
  --target jitter --group-resource spkid \
  --folds 20 --fold 0 --seed 115 \
  --out-dir outputs/partitions/indexed_jitter
```

This instantiates metadata only (configured boundary audits may still invoke
ffprobe). It reads saved targets, excludes missing feature files and samples
with no target-valid frames, then assigns complete resolved identities to folds
using Quick Convert's grouped fold assignment. The default first fold is held
out, approximately 5% of retained segments; it is not stratified by condition,
sex or age, and does not guarantee equal speaker counts or hours. Read/schema
errors fail explicitly. Both nonempty manifests preserve exact segment bounds
and feature-store-relative IDs. `split_audit.json` records exclusions, source
config hash, identities, assignments, leakage check, hours and valid source-frame
counts. Review it before training. It does not test decoding or guarantee a
context window exists for every valid source frame.

Train with the reference architecture and optimization settings:

```bash
bash scripts/run_jitter_reference.sh \
  indexed_speech outputs/partitions/indexed_jitter \
  features/opensmile/indexed_speech
```

The encoder stays frozen. The script trains a fresh weighted layer sum and a
512-unit GELU probe, context 7, frame batch 256, inference budget 2560, LR 0.001,
weight decay 0.0001, 5% warmup, seed 115, 10,000 updates and validation every
2,000 steps. Jitter uses the existing positive mask and log1p transform. Target
standardization is fitted on **this training partition**, never copied from the
reference or estimated on held-out data. W&B logging uses project `ssl-probe`;
set `WANDB_ENTITY` to the desired entity. The existing SPEAR adapter obtains its
pretrained checkpoint and required remote model implementation as usual.

Use `DRY_RUN=1` to print the command. `MAX_STEPS`, `VAL_CHECK_INTERVAL` and
`INFERENCE_FRAME_BUDGET` can be overridden for a bounded smoke run; use a
separate fourth positional output directory so smoke outputs remain distinct.
These overrides change the reference conditions and are logged as actual args.
The configured manifest and feature roots must be available on the training
machine. Bounded segment budgets use clip duration without probing the entire
parent recording. No full-dataset SSL encoding cache is required.

Compare validation CCC, R² and train/validation trajectories at matched optimizer
updates against the reference. Dataset/speaker partitions differ, so higher
scores alone do not establish that individual clinical attributes are better
preserved or that the encoder improved.

### Balance target distributions across participant-disjoint folds

For CLAC sustained vowels, use the tracked metadata recipe and existing targets:

```bash
# Defaults to /cfs/collections; set once if your collections live elsewhere.
export QUICK_CONVERT_DATA_ROOT=/cfs/collections
uv run ssl-probe prepare-split \
  --dataset-config configs/datasets/clac_max_phonation.yaml \
  --smile-root features/opensmile/clac \
  --target jitter --balance quantiles \
  --folds 20 --fold 0 --seed 115 \
  --out-dir outputs/partitions/clac_max_phonation_jitter_balanced
```

The recipe resolves CLAC as `$QUICK_CONVERT_DATA_ROOT/clac/CLAC-Dataset`.
On the cluster, the default collection root is `/cfs/collections`, so no export
is needed. `QUICK_CONVERT_CLAC_ROOT` can override the full CLAC path for a
nonstandard layout. These environment variables can be set once in your shell
startup file; the recipe derives the dataset path on each run.

The default remains `--balance segments`. Quantile mode reads saved target
columns twice without decoding audio. A seeded uniform frame sample estimates
shared percentile boundaries (default: 0, 10, 25, 50, 75, 90, 95, 99, 100), then a
second pass counts every valid frame in the resulting bins. Tied boundaries
collapse; equal values stay together. `--quantile-samples` controls the sampling
budget. Keep the feature store unchanged while preparing splits; a fingerprint
check rejects changed target values between passes.

Quick Convert assigns whole participants using their additive bin histograms,
valid-frame totals and participant counts. Each active bin shares the histogram
component's weight equally; frame and participant totals each receive one
component's weight. The heuristic improves or matches the segment-balanced
initialization's weighted relative-load objective. It cannot guarantee identical
distributions or improve every separate metric.

`split_audit.json` includes all fold assignments, exact bin counts and CDFs at
those shared boundaries, the original segment-balanced comparison, and bins
with fewer contributing participants than folds. That last check is a necessary
feasibility check, not proof that balance is achievable. Sampled boundaries do
not make these CDF comparisons a full Kolmogorov–Smirnov test. Inspect the audit,
then freeze the manifests before comparing models. This is target-informed
stratification; target normalization still fits only the training partition.
The CLAC recipe groups recordings by the dataset's participant filename stem.
Verify that convention against any locally renamed recordings before training.

After reviewing the audit, the same reference training script accepts the new
partition directory. No target extraction or SSL encoding rerun is needed to
prepare these folds.
