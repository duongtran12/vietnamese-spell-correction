# VSEC candidate and detector-threshold improvement

All model selection below uses validation only. VSEC train supplies training
examples for the optional ranker and character experiment. The test splits
remain sealed.

## Bottleneck diagnosis

On all 810 VSEC validation sentences (938 annotated errors), the previous
pipeline corrected 264 errors and left 493 error positions without a displayed
decision. The correct target was already in the Wiki train dictionary for
928 errors, yet the five-candidate pool contained it for only 540. The
20-candidate pool raised coverage to 661. Of these, 307 were at positions
reached by the detector at threshold 0.9.

The analysis is reproducible with `scripts.diagnose_vsec`; machine-readable
counts and representative examples are in `vsec-pipeline-diagnosis.json` and
`vsec-pool20-diagnosis.json`.

## Validation comparison

| Trigram | Candidates | Threshold | VSEC F1 (810) | Correct VSEC changes | VSEC false correction | Wiki F1 (200) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wiki + VSEC train | 5 | 0.9 | 39.76% | 264 | 0.19% | 64.91% |
| Wiki + VSEC train | 20 | 0.9 | 42.19% | 278 | 0.18% | 67.27% |
| Wiki + VSEC train | 20 | 0.8 | **44.74%** | **306** | 0.25% | **67.54%** |
| Wiki + VSEC train | 20 | 0.7 | 48.92% | 352 | 0.32% | 65.82% |

The Wikipedia numbers use the same 200-sentence validation sample with seed
73. This is an exploratory model-selection comparison, not a final test
result. The 0.8 threshold was chosen for the demo because it improves both
VSEC and Wikipedia correction F1 against the previous default. The 0.7
threshold remains available as an experiment for prioritizing VSEC recall.

On the same 50 VSEC validation sentences, warm per-sentence median latency
was 736 ms with 5 candidates and 733 ms with 20; the means were 890 ms and
900 ms. Thus the larger pool had little measured latency cost in this sample.
Model loading is excluded. See `vsec-candidate-pool-latency.json`.

## Other train-only experiments

The optional pairwise ranker was trained on 1,500 VSEC train error positions
and 750 clean positions; 1,820/2,250 sampled positions had a target in the
candidate pool. At threshold 0.9 on the fixed 200-sentence samples, its VSEC
F1 was 44.58% versus 44.38% without it, while Wikipedia F1 was 66.99%
versus 67.27%. This small mixed result does not justify replacing the
hand-weighted ranker in the demo. It can be reproduced with
`scripts.train_vsec_ranker` and `--learned-ranker` on
`scripts.evaluate_end_to_end`.

A character n-gram classifier was trained only on VSEC train tokens. On VSEC
validation, combining it with the BiLSTM for tokens unknown to the BiLSTM
vocabulary changed raw detector F1 at threshold 0.8 from 47.60% to 47.65%.
It was not integrated into the demo. See `vsec-char-detector-validation.json`.

## Reproduce the selected end-to-end validation

```bash
python -m scripts.evaluate_end_to_end \
  --detector artifacts/viwiki-vsec-adapted-detector.pt \
  --vocabulary data/processed/viwiki-20261101-expanded-2000/vocabulary.json \
  --trigram artifacts/viwiki-vsec-mixed-trigram.json \
  --data data/processed/vsec/validation.jsonl \
  --inference-config configs/inference_vsec_adapted.yaml \
  --output reports/vsec-pool20-t08-full-validation.json
```

The current system still keeps `đép` unchanged in the example “Hộm nay trời
đép quá”. Expanded candidates do not guarantee correct ranking or detection
for arbitrary sentences. Data collection and architecture changes should
be judged against this frozen validation baseline before use.
