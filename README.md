# Flower Classification with Transfer Learning and Data Augmentation

Classifying five kinds of flowers from only 2,569 training photos, by adapting a **MobileNetV2** network pretrained on
ImageNet. Training has two stages: first the new classifier alone, then the last layers of the network.

*Advanced Deep Learning, Assignment 1. Everything is in one notebook:
[`flower_transfer_learning.ipynb`](flower_transfer_learning.ipynb).*

**Results** on 550 unseen test photos:

| Experiment | Test accuracy | Test loss |
|---|---|---|
| **Mild augmentation + two-stage training** | **93.45%** | **0.1908** |
| Aggressive augmentation, same training | 70.91% | 0.7421 |

**Highlights:**

- **Small-data transfer learning.** Only 6,405 parameters are trained in stage 1.
- **Careful fine-tuning.** Unfreezing the last layers with a small learning rate raises validation accuracy from
  88.57% to 92.20%.
- **An augmentation experiment that failed, and why.** The aggressive pipeline loses 22.5 points, mostly because of a
  pixel-range mistake that is easy to make. See [Improving the model](#6-improving-the-model).

---

## Contents

1. [How to run](#1-how-to-run)
2. [Concepts](#2-concepts)
3. [Architecture](#3-architecture)
4. [Training setup](#4-training-setup)
5. [Results](#5-results)
6. [Improving the model](#6-improving-the-model)
7. [Discussion](#7-discussion)
8. [References](#8-references)

---

## 1. How to run

### Google Colab (recommended)

1. Open the notebook in Colab:
   [**Open in Colab**](https://colab.research.google.com/github/amyas-lab/transfer-learning-flowers-mobilenetv2/blob/main/flower_transfer_learning.ipynb).
2. Choose **Runtime → Change runtime type → GPU**.
3. Choose **Runtime → Run all**. The dataset and the ImageNet weights download automatically.

On the Colab GPU used here, an epoch took about 7–12 s after the first one of each stage. The notebook trains two
models for 25 epochs each.

### Local

```bash
git clone https://github.com/amyas-lab/transfer-learning-flowers-mobilenetv2.git
cd transfer-learning-flowers-mobilenetv2

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook flower_transfer_learning.ipynb
```

It also runs on a CPU, but much more slowly. No random seed is set, so expect slightly different numbers on each run.

## 2. Concepts

| Term | Meaning |
|---|---|
| **Transfer learning** | Reusing a network trained on a large dataset (ImageNet) for a new, smaller task. |
| **Backbone** | The pretrained part, which turns a photo into features. |
| **Head** | The new final layer, which turns features into the five flower classes. |
| **Feature extraction** | Training the head while the backbone is frozen (its weights do not change). |
| **Fine-tuning** | Unfreezing part of the backbone and continuing with a small learning rate. |
| **Data augmentation** | Randomly flipping, rotating, zooming or shifting training photos so that the model sees more variety. |
| **Catastrophic forgetting** | Losing useful pretrained knowledge because updates are too large. |

**The intuition.** Someone who already knows how to look at pictures needs far fewer examples to learn five flowers
than someone learning to see from scratch.

**Why MobileNetV2?** With so few photos, a large network can memorize them. ResNet-50 has about 25.6 M parameters and
VGG16 about 138 M; the MobileNetV2 backbone has 2.26 M. It saves parameters with *depthwise separable convolutions*
(filtering each channel separately, then mixing channels) and *inverted residual blocks* (expand, filter, compress).

## 3. Architecture

```mermaid
flowchart TD
    A[Photo, 224 × 224 × 3, scaled to −1…1] --> B[Random flip, rotation, zoom, shift<br/>training only]
    B --> C[MobileNetV2 backbone<br/>2,257,984 parameters]
    C --> D[Global average pooling<br/>1,280 features]
    D --> E[Dropout 0.2]
    E --> F[Dense 5, softmax<br/>6,405 parameters]
```

- **A small head.** There are no extra dense layers, which limits overfitting. Its size is easy to check:
  1,280 × 5 weights + 5 biases = 6,405.
- **Batch normalization stays in inference mode** (`training=False`), which preserves the ImageNet statistics.

## 4. Training setup

**Data:** [`tf_flowers`](https://www.tensorflow.org/datasets/catalog/tf_flowers), 3,670 photos of dandelions, daisies,
tulips, sunflowers and roses, split into 2,569 train / 551 validation / 550 test.

| | Stage 1: feature extraction | Stage 2: fine-tuning |
|---|---|---|
| What is trained | Head only | Head + backbone from layer 140 of 154 |
| Epochs | 1–10 | 11–25 |
| Optimizer | Adam, learning rate 1e-3 | Adam, learning rate 5e-5 |
| Learning-rate reduction | × 0.2 after 2 epochs without progress | × 0.3 after 2 epochs without progress |
| Early stopping patience | 4 | 6 |

The batch size is 32 and the loss is sparse categorical cross-entropy. Both callbacks watch validation loss.

**Mild augmentation (the main model):**

| Transformation | Setting | Meaning |
|---|---|---|
| Horizontal flip | on | mirror image |
| Rotation | 0.15 | up to ±54°, because Keras measures it as a fraction of a full turn |
| Zoom | 0.1 | up to ±10% |
| Shift | 0.1 | up to ±10% of the height and width |

## 5. Results

| Metric | End of stage 1 (epoch 10) | Start of stage 2 (epoch 11) | End of stage 2 (epoch 25) |
|---|---|---|---|
| Training loss | 0.3074 | 0.4130 | 0.1115 |
| Training accuracy | 88.95% | 85.75% | 95.83% |
| Validation loss | 0.3642 | 0.3510 | **0.2625** |
| Validation accuracy | 88.57% | 89.29% | **92.20%** |

![Accuracy and loss across both training stages](assets/training_curves.png)

**Reading the curves:**

- **Stage 1 reaches a ceiling.** From epoch 5, validation loss stays around 0.36–0.38. The head alone cannot learn
  flower-specific details.
- **A short shock at the start of stage 2.** Training loss jumps from 0.31 to 0.41 when layers are unfrozen, then
  recovers within one epoch.
- **The smaller learning rate helps.** After the reduction to 1.5e-5 at epoch 20, validation loss reaches its minimum
  at the last epoch.
- **No severe overfitting.** Training accuracy is about 3.6 points above validation accuracy, and validation loss does
  not turn upwards.
- **Test accuracy (93.45%) is slightly above validation (92.20%).** With about 550 photos in each set, a difference of
  this size can come from chance.

## 6. Improving the model

### What worked: the second stage

Fine-tuning the end of the backbone cut validation loss by 27.9% and added 3.63 points of validation accuracy. Three
choices protected the pretrained weights: only the last layers were unfrozen, the learning rate was 20 times smaller,
and batch normalization stayed in inference mode.

### What did not work: aggressive augmentation

The second experiment used stronger transformations and also changed the colours:

| | Mild | Aggressive |
|---|---|---|
| Rotation | 0.15 | 0.25 |
| Zoom | 0.1 | 0.2 |
| Shift | 0.1 | 0.15 |
| Contrast, brightness | none | 0.2, 0.15 |
| Training accuracy, epoch 10 | 88.95% | 35.11% |
| Training accuracy, epoch 25 | 95.83% | 38.38% |
| **Test accuracy** | **93.45%** | **70.91%** |

The model could not even fit its own training photos. This is severe **under**fitting.

**The likely main cause is a pixel-range mismatch.** The photos are scaled to −1…1 before augmentation, but Keras'
`RandomBrightness` and `RandomContrast` assume 0…255 by default. A brightness factor of 0.15 then adds up to
±0.15 × 255 ≈ ±38 to pixels that should stay within ±1. A check of these two layers on random inputs (Keras 3.16)
showed that about **half of the images became completely black** and most of the rest far too bright. Test photos are
not augmented, which explains why test accuracy (71%) is much higher than training accuracy (38%).

So this experiment does **not** show that strong augmentation is harmful in itself. A fair comparison needs the correct
range:

```python
tf.keras.layers.RandomContrast(0.2, value_range=(-1, 1)),
tf.keras.layers.RandomBrightness(factor=0.15, value_range=(-1, 1)),
```

With this setting, the same check produced no black images. The model has not been retrained with it yet.

**The lesson:** look at a few augmented photos before training, and treat very low *training* accuracy as a sign to
inspect the input pipeline.

### Next steps

| Limitation | Possible improvement |
|---|---|
| The aggressive experiment has the wrong pixel range | Rerun it with `value_range=(-1, 1)` |
| 224 × 224 loses fine texture such as stamens and petal edges | Train at 299 or 384, or use high-resolution crops |
| Only the last layers adapt to flowers | Unfreeze more blocks gradually, with smaller learning rates for earlier layers |
| The model may rely on backgrounds (grass, vases) | Attention blocks, or cropping to the flower |
| One prediction per photo | Test-time augmentation: average predictions over flips and crops |

## 7. Discussion

These are condensed from Part II of the notebook. Where a check changed a conclusion, this README has the corrected
version.

**How were the augmentations chosen?**
Flowers are recognized by petal shape, symmetry and colour, so augmentation should vary the viewpoint without changing
those cues. Flips, rotations, zooms and shifts imitate different camera positions. When augmented photos move too far
from real ones, updates from different batches conflict and training stalls. The aggressive run is an extreme case,
because its inputs were corrupted.

**Why two stages?**
The new head starts with random weights, and its first errors are large. Training it alone first prevents those errors
from damaging the backbone. Fine-tuning then adapts only the late, more specific features; edges and simple textures
learned from ImageNet stay as they are.

**What was difficult?**
Stage 1 underfitted because only 6,405 parameters could learn. Stage 2 began with a temporary loss of accuracy. With so
few photos, overfitting was a constant risk, handled with dropout, augmentation, early stopping and learning-rate
reduction.

## 8. References

- Sandler et al. (2018), [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
- [TensorFlow tutorial: Transfer learning and fine-tuning](https://www.tensorflow.org/tutorials/images/transfer_learning)
- [`RandomBrightness` in the Keras documentation](https://keras.io/api/layers/preprocessing_layers/image_augmentation/random_brightness/)
