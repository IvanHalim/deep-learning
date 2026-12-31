# Experiment design

The CLI fits each neural model on training data and restores its lowest validation loss. It then evaluates the designated held-out examples. The notebooks use validation for demonstrations, including example selection and hyperparameter comparisons. The full [reference run](reference/README.md) used seeds 7, 19 and 41. No pretrained weights are required.

## 1 · Does a spatial model handle translation?

The digits come from scikit-learn’s bundled `load_digits` dataset, a copy of the test portion of E. Alpaydın and C. Kaynak’s [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) dataset. The lab makes its own stratified sample split of those 1,797 images. This differs from the original UCI evaluation protocol.

| Partition | Images | Role |
|---|---:|---|
| Training | 1,257 | Fit parameters and feature extractors |
| Validation | 270 | Choose checkpoints and explore hypotheses |
| Test | 270 | Report the fixed experiments |

Each 8 × 8 input becomes one float32 channel by dividing by 16. The two stratified splits use seeds 31415 and 31416. All models receive the same images in each partition. A sample split can include images from the same writer on both sides, so these results cannot establish performance on unseen writers.

**Architecture control.** The linear baseline has 650 parameters. The 80-unit MLP has 6,010 and the CNN has 6,090. The CNN uses two 3 × 3 convolution, ReLU and max-pooling stages with 16 and 32 channels. The interventions compare the original image with the identical example translated one pixel to the right. Zero padding prevents wraparound. Cropping at the edge can remove part of a stroke.

**Augmentation control.** An example stays unchanged with probability 1/2. Each cardinal one-pixel shift has probability 1/8. The two CNNs share initialization and minibatch order for each seed. Checkpoint selection uses clean validation cross-entropy. The rightward shift is one of the trained transformations. Success here does not establish robustness to novel types of corruption.

**Distillation control.** The clean CNN supplies soft targets to a 16-unit student. A second student with identical initialization trains only on hard labels. The mixture assigns weight 0.7 to the temperature-scaled KL term and 0.3 to hard-label cross-entropy. Temperature is 3. Training uses AdamW for at most 24 epochs, learning rate 0.004, batches of 64, weight decay 0.001 and patience 6. A different teacher, augmentation policy or temperature may change the result.

### Translation robustness (opt-in)

The [v0.2 study](reference/robustness/README.md) crosses the same 80-unit MLP and two-stage CNN with centered or randomly shifted training. The lab has previously examined this split, including a preliminary look at one-pixel right shifts without clipping. We retain the existing training recipe and use the test partition for reporting only. The walkthroughs use validation examples for every exploratory comparison.

**Pair the runs.** Each seed (7, 19 or 41) initializes each architecture twice, once per training condition. Both copies start with identical parameters. All four runs use the vision settings above. A dedicated generator seeded identically in each run controls minibatch permutations. After model construction, the training loop resets the CPU random stream used by augmentation. Neither network draws randomness during its forward pass (MLP dropout is zero), and validation preserves the training stream. Thus both augmented runs see identical shift choices for each shared batch. Training stops independently after six epochs without improvement or at epoch 24. Each model restores the first minimum of **clean validation cross-entropy**.

**Match three views.** Let $T_d$ move an image by $d=(d_y,d_x)$ with zeros outside the grid. Positive offsets move down and right. For each digit, move one or two pixels up, down, left and right. Only one-pixel shifts occur in augmented training. The shifted image is $T_d x$ and the crop in place is $c=T_{-d}T_d x$. At source location $p$,

$$
c(p) = x(p)\,\mathbf{1}\{p+d\text{ lies on the grid}\}.
$$

We check this identity by separately zeroing the outgoing strip. Lost ink is $\sum_p [x(p)-c(p)]$ in units of fully lit pixels. Membership in the zero-loss subset requires exact equality of every pixel in $c$ and $x$. Original versus cropped measures the effect of removing the outgoing strip at fixed positions. Cropped versus shifted moves the same remaining strokes. On zero-loss images the first comparison is an identity, so a new error after translation cannot require stroke loss.

Each offset defines its own subset. A blank right column favors digits that leave room on that side. Two blank columns impose a stronger shape and position filter. Comparing the two subsets directly can confound displacement with digit composition. Compare offsets on all the same IDs or intersect the intact IDs first, as in [notebook 10](../notebooks/10_translation_robustness.ipynb). A subgroup of 15 images changes by 6.67 percentage points with one extra error. Empty groups retain a count of zero and have undefined rates.

**Score paired predictions.** Fix a seed, condition, displacement, subset and view. Let $n$ be the number of distinct images there, $e$ the number of errors, and $p_i$ the softmax distribution for image $i$.

| Quantity | Calculation |
|---|---|
| Accuracy | $(n-e)/n$ |
| Negative log likelihood (NLL) | Mean of $-\log p_i(y_i)$ over all $n$ true labels, using double-precision log-softmax in natural units |
| Confidence on errors | Mean of $\max_j p_i(j)$ over the $e$ mistakes. Undefined if $e=0$. Each model can make different mistakes. |
| Correct → wrong and wrong → correct | Counts $L$ and $G$ out of the $n$ pairs from original to the chosen view. Changing between wrong labels counts in neither. |
| Accuracy change | $100(G-L)/n$ percentage points from the original on those IDs |

For each view, compute the augmentation gain (augmented minus plain) within each architecture. Compute the CNN minus MLP gap for each training condition. The interaction is CNN gain minus MLP gain, equivalently the augmented gap minus the plain gap. All differences use percentage points, paired **within seed**. Then take the mean and sample SD (divisor $k-1$) of the $k$ defined seed values. Error confidence reports its own $k$. An SD requires at least two values. Counts remain counts for an empty set. A blank CSV field or a dash in a report means undefined.

There are three training runs per condition. The views and seeds reuse the same images. We do no resampling. Any image bootstrap should draw source IDs and carry all views, models and seeds belonging to each sampled ID together.

**Read the trace.** Equivariance means that a map follows a shift, $F(T_d x)=T_d F(x)$ at stride one. Decision invariance means the winning class stays fixed, $g(T_d x)=g(x)$. On a finite grid, padding and discarded responses can break equivariance even when all input pixels survive. A feature cell after the first or second pool spans a step of two or four input pixels. Compare aligned maps only for integer feature displacements, separately over the full grid and the overlapping cells.

In [notebook 11](../notebooks/11_inside_the_cnn.ipynb) a final linear layer reads the flattened $32\times2\times2$ tensor. A channel can carry different weights at its four locations. The notebook separates a logit-margin change into contributions from channel totals and location-specific weights. Both use the actual pooled features, so neither diagnoses the operation that altered them. A follow-up could freeze the feature extractor and train fresh linear heads on the full map and on spatial channel means, then compare flips on shared clean successes while also reporting clean accuracy.

## 2 · Can a network bind a key to its value?

The memory generator samples unique keys and distinct values from two vocabularies of size eight. A record concatenates two one-hot vectors. The query includes only the key and a blank value. Its position among the original pairs is sampled uniformly. The label is the value paired with that key.

A sorted signature of all pairs excludes repeated dictionaries even if their order or query changes. The training, validation and test sets contain 6,144, 1,024 and 1,024 rows of four pairs each, sampled without replacement at the map level. Another 1,024 validation and 1,024 test rows contain eight pairs. Both generators use seed 27182. No eight-pair row is used in training or checkpoint selection.

| Condition | Information available to the classifier |
|---|---|
| Vanilla RNN, LSTM, GRU | A final hidden output after reading the pairs and then the query |
| Query-first GRU | The same cell and targets, with the query moved before the pairs |
| Lookup attention | A learned query reads a weighted mixture of the memory rows |
| Transformer | A one-block, four-head encoder with residuals and pre-normalization reads the final query output |

The recurrent width is 64. Both attention models use width 32. Parameter counts differ. The goal is to compare how each model solves this task under the same update budget. Optimization uses AdamW, learning rate 0.008, weight decay 0.001, batch size 128 and gradient norm clipping at 1. All 20 epochs run, and validation selects the checkpoint. Some recurrent models improve after an initial plateau.

**Controls.** Uniform guessing over all values scores 12.5% in expectation. Guessing among the four presented values scores 25% without recovering the correct association. The attention intervention replaces learned weights by uniform weights at inference with all projections fixed. The lag metrics count intervening pairs before a final query. They are omitted for the query-first model because the query order changes the meaning of lag.

**Limit.** The eight-pair test changes both length and the set of possible values present. Every value is present with eight pairs. Perfect lookup here relies on distinct keys, a small vocabulary and order independence. The result cannot rank architectures on natural language or establish performance on unseen symbols.

## 3 · What does a compact representation retain?

All unsupervised neural objectives consume training images without accessing digit labels. The validation objective uses the same unsupervised loss as training, with a fixed random draw for each epoch. Random validation draws are isolated from training. AdamW uses learning rate 0.003, weight decay 0.001, batches of 64, at most 30 epochs and patience 6.

| Method | Features used for the linear classifier | Training signal |
|---|---:|---|
| Pixels | 64 | None |
| PCA | 16 | Directions of greatest training variance |
| Random | 16 | Untrained copy of the encoder architecture |
| Autoencoder | 16 | Reconstruct a clean input |
| Denoising autoencoder | 16 | Recover a clean image from additive Gaussian noise with standard deviation 0.35 |
| Contrastive encoder | 16 | Identify corresponding views in a batch, with a 32-dimensional projection head and temperature 0.2 |
| Variational autoencoder | 2 | Soft-target binary cross-entropy summed over pixels plus Gaussian KL with coefficient 1 |

Contrastive views add Gaussian noise with standard deviation 0.14, clip to [0, 1] and mask pixels independently with probability 0.1. The loss includes both directions. Self-pairs are excluded. Two different examples of the same digit can be negatives.

The **linear probe** standardizes features and fits logistic regression with C = 1 on just five training labels per class. Each seed selects the same 50 examples for all methods. PCA uses only training images. The neural encoders are frozen for the probe, and the VAE uses the posterior mean. The label budget applies to the readout. It does not count the labels used to stratify the split or construct a balanced subset.

**Reconstruction metrics** use per-pixel mean squared error. The denoising evaluation adds the same Gaussian noise with standard deviation 0.35 and seed 810 to every method’s input, then clips intensities. Each decoder’s output is compared with the clean image. The PCA inverse is clipped too. The pixels row gives the uncorrected input error. A blank metric has no corresponding experiment.

## Reading the uncertainty

The mean and sample standard deviation describe only the selected training seeds on one split. They are not confidence intervals for future populations. In the features study the seed changes both training and the linear probe’s selected examples. To separate these effects, train once and sweep the label-selection seed, then freeze one labeled subset and retrain the encoder. Numerical differences across CPU libraries and PyTorch versions can change a selected epoch.

For a new study, record a primary metric and comparison before inspecting test results. If an observed test failure motivates a new training rule, evaluate the revised claim on new examples.
