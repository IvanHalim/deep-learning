# A one-pixel shift without lost ink

On **238 of 270** test digits, moving one column right and back recovered every pixel. The plain CNN misread many of these digits while they were shifted. With seed 7, **110** correct decisions became errors and **one** error became correct. A stroke falling off the image cannot explain any of those 110 failures.

## Same 238 digits in every row

Entries are percentages, with sample SD across training seeds 7, 19 and 41. The original and cropped-in-place images are identical in this subset. Error confidence is the average top probability on mistakes in the shifted view. NLL uses all 238 shifted images and is measured in nats.

| Model | Original % | Shifted % | Shifted NLL | Error confidence % |
|---|---:|---:|---:|---:|
| MLP | 99.02 ± 0.24 | 43.00 ± 1.28 | 2.85 ± 0.25 | 74.13 ± 1.29 |
| MLP + shifts | 96.36 ± 0.49 | 88.38 ± 1.35 | 0.34 ± 0.03 | 57.17 ± 2.96 |
| CNN | 99.30 ± 0.49 | 57.42 ± 5.95 | 1.66 ± 0.51 | 74.70 ± 1.00 |
| CNN + shifts | 98.46 ± 1.06 | 95.52 ± 1.59 | 0.13 ± 0.02 | 60.93 ± 4.31 |

The MLP gained more from augmentation, while the augmented CNN retained the highest shifted accuracy here. The clean scores also matter. Augmentation changed clean accuracy by −2.66 points for the MLP and −0.84 for the CNN.

| Seed | MLP gain | CNN gain | CNN − MLP, plain | CNN − MLP, augmented | CNN gain − MLP gain |
|---|---:|---:|---:|---:|---:|
| 7 | 45.80 | 39.92 | 12.18 | 6.30 | −5.88 |
| 19 | 46.64 | 31.93 | 21.01 | 6.30 | −14.71 |
| 41 | 43.70 | 42.44 | 10.08 | 8.82 | −1.26 |
| Mean ± SD | 45.38 ± 1.51 | 38.10 ± 5.48 | 14.43 ± 5.80 | 7.14 ± 1.46 | −7.28 ± 6.83 |

Differences are in percentage points on shifted images, computed within seed before rounding. See [each seed’s scores](metrics.csv) and [paired contrasts](contrasts.csv) for every displacement, view and subset.

## What changes at the edge?

![Mean accuracy by training condition, displacement, view and sample count](comparison.png)

On **all 270** images the plain CNN scored 99.26% on both the original and the right-one crop, then 56.91% on the right-one shift. Removing the top two rows had a larger cost. Accuracy fell to 65.31% with that strip erased in place and 12.72% with the remaining strokes moved up two pixels.

The augmented CNN scored 94.81% after moving all 270 digits one pixel right and 66.42% after moving them two. Only 15 images survived the second displacement without clipping, including six ones. Every vertical shift removed some intensity from every image. Use the counts beside the plot before comparing groups.

## Reproduction check

This [full run](../../reproduce.md#reproduce-the-translation-study) used macOS arm64, Python 3.12.16, PyTorch 2.10.0 on one CPU thread, NumPy 2.3.5 and scikit-learn 1.8.0. The MLP has 6,010 trainable parameters and the CNN 6,090. Entries below are epochs trained / checkpoint restored by clean validation loss.

| Seed | MLP | MLP + shifts | CNN | CNN + shifts |
|---|---:|---:|---:|---:|
| 7 | 24 / 24 | 24 / 22 | 24 / 23 | 24 / 22 |
| 19 | 23 / 17 | 24 / 24 | 24 / 24 | 24 / 19 |
| 41 | 24 / 24 | 24 / 24 | 24 / 24 | 24 / 21 |

The earlier exploratory comparison estimated 99.3% → 57.6% for the plain CNN and 98.6% → 95.0% with shifts. Checking the rightmost column directly recovered the same 238 IDs as the round trip. The plain CNN got 128, 153 and 129 shifted digits correct in seed order. The augmented CNN got 223, 229 and 230. Reloading the checkpoints and constructing the displacement independently reproduced these counts.

On this machine, all nine models shared with the original vision recipe matched its retrained weights exactly. Against the [older Linux reference](../results.json), the selected epochs still matched, but CNN validation losses differed slightly from the first epoch. For example, the augmented CNN at seed 19 got 259 of 270 shifted images right here and 256 on Linux. This is consistent with numerical variation across CPU builds. The earlier exploratory predictions are unavailable for a direct comparison, so the exact source of that difference remains uncertain.

The test split was previously examined. These are three fits per condition on one sample split. The [methods](../../methods.md#translation-robustness-opt-in) explain how to separate cropping from position and why the comparison cannot identify a single responsible layer.
