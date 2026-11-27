# Multi-error training and correction experiments

## Why this experiment was run

In the demo, `Hộm nay trời đép quá` became `Hôm nay trời đép quá`. The
candidate generator did offer `đẹp`, but the ranker preferred the unchanged
`đép`: its score was -25.225 versus -25.779 for `đẹp`. The unchanged token
received a 0.75 keep bonus. This single example motivates investigation; it
does not establish the expected effect on other sentences.

## Data and method

The existing expanded-2000 experiment contains 53,953 deduplicated clean
sentences from 2,000 Vietnamese Wikipedia articles. Its split is by document.
The new `configs/data_multi_error.yaml` generates one or two synthetic errors
per selected training sentence (`seed: 42`, 60% sentence error probability),
instead of always one. This produced 39,180 error tokens across 26,163 noisy
training sentences. The original expanded-2000 validation split, with 2,898
error tokens, was used for the direct detector comparison. The test split
remained sealed.

A fresh BiLSTM detector was trained with the existing architecture and training
settings. Its checkpoint is local and is not the demo default. Training stopped
after 16 epochs and selected epoch 12. The complete history is in
`viwiki-20261101-multi-error-detector-training.json`.

| Detector on original validation | ERROR F1 |
| --- | ---: |
| Existing expanded-2000 detector | 54.13% |
| New multi-error detector | 51.25% |

The new detector is 2.88 percentage points worse on this comparison. It was
not promoted to the demo, and no end-to-end correction score is claimed for it.

## Exploratory correction checks

The following checks used the existing expanded-2000 detector and a fixed,
seeded 160-sentence subset of the original validation split. They are
exploratory, not full-validation or test results. F1 denotes correction F1.

| Ranker setting | Correction F1 | False correction rate | Sentence accuracy |
| --- | ---: | ---: | ---: |
| Current: keep bonus 0.75, diacritic margin 0.5 | 60.61% | 0.321% | 65.0% |
| Global keep bonus 0, diacritic margin 0.5 | 59.65% | 0.371% | 65.0% |
| Global keep bonus 0, diacritic margin 0 | 59.43% | 0.420% | 65.0% |
| Global keep bonus 0.25, diacritic margin 0 | 59.65% | 0.346% | 65.0% |
| Extra unigram frequency weight 0.1 | 60.12% | 0.395% | 65.0% |
| Extra unigram frequency weight 0.25 | 57.92% | 0.568% | 64.4% |
| OOV diacritic keep bonus 0 | 59.17% | 0.346% | 64.4% |
| OOV diacritic keep bonus -0.6 | 60.00% | 0.346% | 65.0% |

None exceeded the current configuration on this sample. The ranker experiments
were reverted. The existing demo remains at 61.21% correction F1 and 65.24%
sentence accuracy on the **full expanded-2000 validation split**; these values
must not be compared directly with subset results above.

## Decision and next work

Keep the current checkpoint and ranker as the default. The data generator now
supports mixed one/two-error training for further experiments. Collect a
separate, manually labeled set of real Vietnamese typing errors, including
correct sentences and diacritic mistakes. Analyze candidate recall and ranker
choices by error type, then tune a bounded change on validation and compare
both correction F1 and false correction rate before replacing the default.
Do not select settings using the sealed test split or only the demo sentence.
