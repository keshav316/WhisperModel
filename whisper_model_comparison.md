# Which Whisper model is best?

Fine-tuned Whisper-tiny LoRA models against the starting model (`collabora/whisper-tiny-hindi`) and `openai/whisper-large-v3-turbo`.

## Verdict

**`v6-ultra-pro` is the best choice for a small model.** On 200 test clips it has the lowest WER (53.50%) and the shortest run time. `large-v3-turbo` has the lowest CER (43.98%). The two are approximately equal on this test set: your model leads WER by 2.38 points and trails CER by 4.39 points, with about one twentieth of the parameters. It is not ahead on every measure: the simple average of WER and CER is 50.94 for your model and 49.93 for turbo.

## Data used

| Purpose | Dataset | Size |
| --- | --- | --- |
| Training (`v6-ultra-pro-v2` run) | `agarwalayushi/hinglish`, random sample | 10,000 rows, 8 epochs |
| Full test set | `Hindi-English_test` | 3,136 clips, about 311 min |
| This comparison | Random sample of `Hindi-English_test` (seed 0) | 200 clips, 2,355 words |

The `v2` run continued from `v6-ultra-pro`. LoRA settings: `r=32`, `alpha=64`.

## Results (same 200 clips for every model)

| Model | WER % | CER % | Words right % | Wrong | Missed | Extra | Time s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v6-ultra-pro` (yours) | 53.50 | 48.37 | 56.31 | 718 | 311 | 231 | 109.9 |
| `large-v3-turbo` | 55.88 | 43.98 | 53.89 | 818 | 268 | 230 | 161.1 |
| `v6-ultra-pro-v2` | 69.38 | 61.89 | 52.99 | 888 | 219 | 527 | 115.6 |
| `base collabora tiny` | 79.15 | 69.65 | 49.34 | 1000 | 193 | 671 | 158.6 |

> **Note:** `Words right` = reference words matched correctly. It ignores extra words, so read it together with WER.

```mermaid
xychart-beta
    title "Error rate on 200 test clips (lower is better)"
    x-axis ["v6-ultra-pro (yours)", "large-v3-turbo", "v6-ultra-pro-v2", "base collabora tiny"]
    y-axis "Error Rate (%)" 0 --> 90
    bar [53.50, 55.88, 69.38, 79.15]
    bar [48.37, 43.98, 61.89, 69.65]
```

*(First bar: WER %, second bar: CER %)*

## Why `v6-ultra-pro` comes out on top among the tiny models

- **Against the starting model:** WER fell from 79.15% to 53.50% (25.65 points, 32% fewer word errors) and CER from 69.65% to 48.37% (21.28 points). Most of the gain is in extra words (671 down to 231) and wrong words (1,000 down to 718). Missed words went up (193 to 311).
- **Against `v2`:** `v2` has 527 extra words against 231. That accounts for 296 of its 374 additional errors. Further training therefore made this model worse. Overfitting to the new sample is a likely cause, but it is not confirmed because the run had no validation split.
- **Against `large-v3-turbo`:** your model has 100 fewer wrong words, 43 more missed words and about the same extra words (231 and 230). Turbo's lower CER suggests that when it gets a word wrong, its spelling is closer to the reference.

## Size and speed

| Metric | `v6-ultra-pro` (yours) | `large-v3-turbo` | `v6-ultra-pro-v2` | `base collabora tiny` |
| --- | ---: | ---: | ---: | ---: |
| Transcription time (200 clips) | 109.9 s | 161.1 s | 115.6 s | 158.6 s |
| Model parameters (approx.) | ~39 M | ~809 M | ~39 M | ~39 M |

`large-v3-turbo` has roughly 21 times as many parameters (about 809 M against 39 M). On this GPU run your model took 109.9 s against 161.1 s, about 1.5 times faster. The speed gain is much smaller than the size difference; times depend on hardware and decoding settings.

## Earlier versions

| Model | WER % | CER % | Scored on |
| --- | ---: | ---: | --- |
| `v6-ultra-pro` | 53.60 | 45.37 | full test set, 3,136 clips |
| `v4-ultra` | 74.01 | 65.01 | first 300 clips |
| `v6` | 75.00 | 63.15 | first 300 clips |
| `v5` | 78.95 | 64.94 | first 300 clips |
| `v4` | 86.58 | 68.27 | first 300 clips |

> **Note:** From the earlier report. These runs used different clips and decoding settings, so do not compare them directly with the 200-clip table.

## Limits of this result

- 200 clips is a small sample. The 2.38 point WER gap is 56 words and could change on the full set; significance was not tested.
- This shows results on this test set only. It does not show that the tiny model matches turbo on phone calls or other audio. `SampleAudio` was not scored because it has no reference text.
- Some references write English words in Roman script while outputs may use Devanagari, which can raise error rates.

**Next step:** run `v6-ultra-pro` and `large-v3-turbo` on all 3,136 clips with `N_TEST = None`.
