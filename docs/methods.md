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
