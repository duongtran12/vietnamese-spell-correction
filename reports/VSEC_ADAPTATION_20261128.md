# Adaptation to real Vietnamese typing errors

## Purpose and data

The expanded-2000 detector was trained on synthetic Wikipedia errors. To
measure its behavior on human errors, we used the [official VSEC dataset](https://github.com/VSEC2021/VSEC),
which contains 9,341 annotated sentences. The downloaded `VSEC.jsonl` had
SHA-256 `7034f103f7be6a9dddbae12222442926da74b1e3ab4634fcde85dc5e548afbc9`.
The source dataset is not committed here.

`scripts.prepare_vsec` converts only syllable annotations that align exactly
with the project's tokenizer and have a single unambiguous correction.
It retained 8,451 sentences and skipped 890. A deterministic hash of the
source sentence groups duplicates into train (6,819), validation (810), and
sealed test (822). Only train and validation were used in this experiment.
VSEC is mostly error-bearing sentences; Wikipedia validation also checks
false corrections on clean tokens.

## Detector adaptation

The original BiLSTM was initialized from the expanded-2000 checkpoint, then
trained on 6,819 VSEC training sentences plus an equal-size fixed sample of
Wikipedia training sentences. This is **fine-tuning of a checkpoint originally
trained from scratch**, not training a new model from random weights. Learning
rate was 0.0002, seed 42, and VSEC validation selected epoch 4. The fixed
Wikipedia vocabulary and trigram model were retained. Threshold 0.90 was
selected after comparing detector precision/recall on both validation sets.

| Full validation detector ERROR-F1 | Original | Adapted, threshold 0.90 |
| --- | ---: | ---: |
| VSEC (810 sentences) | 40.84% | 47.74% |
| Wikipedia expanded-2000 (4,779 sentences) | 54.13% | 57.92% |

At threshold 0.50, the adapted detector performed poorly (34.63% VSEC and
33.57% Wikipedia F1). Calibration is essential; using this checkpoint with
the old inference config is incorrect.

## End-to-end correction confirmation

The end-to-end comparison used the **same 200 randomly selected validation
sentences per corpus** for each model (`seed=73`). The candidate generator,
trigram, and ranker were unchanged. These are subset results, not full
validation or final test scores.

| 200-sentence sample | Original correction F1 | Adapted correction F1 | Original false-correction rate | Adapted false-correction rate |
| --- | ---: | ---: | ---: | ---: |
| VSEC | 31.19% | 33.74% | 0.435% | 0.342% |
| Wikipedia | 64.29% | 65.47% | 0.305% | 0.305% |

The machine-readable comparison is in
`vsec-adapted-end-to-end-validation-sample.json`. The gain is modest and does
not imply arbitrary user sentences will be corrected reliably. For example,
`Hộm nay trời đép quá` still becomes `Hôm nay trời đép quá`: `đẹp` is offered
but ranked below the unchanged `đép`. This is now a ranker limitation, not a
failure to detect `đép` (adapted detector confidence 0.968).

## Reproduction and remaining work

Download `Dataset/VSEC.jsonl` from the official source into
`data/raw/VSEC.jsonl`, then run `python -m scripts.prepare_vsec`. After
reproducing the expanded-2000 Wikipedia artifacts, run
`python -m scripts.finetune_detector_vsec` with paths to the original checkpoint,
Wikipedia train/validation, VSEC train/validation, and separate output paths.
`configs/inference_vsec_adapted.yaml` contains the calibrated inference
threshold. The app selects the adapted checkpoint when it is present locally,
otherwise the original checkpoint.

Next, train or calibrate the *candidate ranker* on VSEC train only, with a
guard against changing correct words. Confirm on both validation corpora and
the separate sealed test only after the design is frozen.
