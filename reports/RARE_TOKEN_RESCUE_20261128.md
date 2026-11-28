# Rare-token contextual recheck

## Failure investigated

The default demo input `Hộm nay tôi đi hộc xử lý ngôn ngử tự nhiên.` was
corrected to `Hôm nay tôi đi hộc xử lý ngôn ngữ tự nhiên.` The VSEC-adapted
detector assigned `hộc` only 0.3107 error probability, below its 0.90
threshold. Yet the existing candidate generator offered `học` (training
frequency 1,855) and the trigram ranker preferred `học` by 3.396 score points
over `hộc` (training frequency 6). The error was a missed detector gate.

## Change

The optional recheck examines alphabetic tokens below the main detector
threshold when detector confidence is at least 0.25 and training frequency is
at most 10. It applies a replacement only when the top candidate has training
frequency at least 20 and beats the runner-up by at least 3.3 ranker points.
If those conditions fail, the token is kept without displaying an extra
decision. The original baseline inference config leaves this feature off;
`configs/inference_vsec_adapted.yaml` enables it. This is a general rule for
rare tokens, not a literal replacement of `hộc`.

With the adapted checkpoint, the default demo input now becomes
`Hôm nay tôi đi học xử lý ngôn ngữ tự nhiên.`

## Validation

The same 200-sentence subsets from each validation corpus (`seed=73`) were
used before and after the recheck. This is a **subset comparison**, not a
full-validation result or a final test result. The sealed test sets were not
read. Machine-readable metrics are in
`rare-token-rescue-validation-sample.json`.

| Validation subset | Adapted before | Adapted with recheck |
| --- | ---: | ---: |
| VSEC correction F1 | 33.74% | 37.98% |
| VSEC sentence accuracy | 21.5% | 24.0% |
| VSEC false-correction rate | 0.342% | 0.373% |
| Wikipedia correction F1 | 65.47% | 65.20% |
| Wikipedia sentence accuracy | 67.5% | 67.0% |
| Wikipedia false-correction rate | 0.305% | 0.367% |

An exploratory 100-sentence sample (`seed=42`) compared margins 2.0, 3.0,
and 3.3. Margin 2.0 increased false corrections more substantially. Margin
3.3 was selected for the 200-sentence confirmation and still corrects the
default demo. The recheck improves real-error F1 but has a small Wikipedia
regression and a higher false-correction rate on both subsets. Its use is a
documented choice to prioritize real typing errors, not a universal gain.

## Previous and next improvements

Already implemented: larger clean Wikipedia corpus, BiLSTM detector trained
from scratch, real VSEC adaptation, candidate generation and trigram ranking,
validation-based calibration, and this rare-token recheck. Still open: a
character-aware detector for unseen tokens and a learned contextual ranker
trained on VSEC train rather than hand-selected scoring weights. Those should
be compared on both full validation sets and realistic clean user sentences
before replacing the current system. The demo still cannot guarantee any
arbitrary sentence will be corrected correctly.
