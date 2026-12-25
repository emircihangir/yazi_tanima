# Model documentation

This file documents the three handwriting recognition models defined in [`models.py`](models.py). Each one reads the text in an image of a single word. Shapes and parameter counts were taken from the models built with the default arguments in TensorFlow 2.18.1.

## Overview

| | CRNN | Gated CNN | CNN-Transformer |
|---|---|---|---|
| Builder function | `build_crnn` | `build_gated_cnn` | `build_cnn_transformer` |
| Keras model name | `crnn` | `gated_cnn` | `cnn_transformer` |
| Visual feature extractor | 8-layer CNN | 5-layer CNN | 13-layer residual CNN |
| Sequence model | 2 bidirectional LSTM layers | 6 gated convolution blocks | 4 Transformer encoder blocks |
| Context for each time step | Whole sequence | 29 time steps | Whole sequence |
| **Total parameters** | **1,983,214** | **2,106,990** | **3,859,886** |
| Trainable parameters | 1,981,294 | 2,105,998 | 3,855,982 |
| Non-trainable parameters | 1,920 | 992 | 3,904 |
| Size of the weights (float32) | 7.57 MiB | 8.04 MiB | 14.72 MiB |
| Learning rate in `model_training.ipynb` | 1e-3 | 1e-3 | 3e-4 |

CNN layer counts cover the 3×3 and 5×5 convolutions; the 1×1 shortcut convolutions of the residual CNN are not included. The non-trainable parameters are the moving means and variances of the batch normalization layers.

### Where the parameters are

| Part | CRNN | Gated CNN | CNN-Transformer |
|---|---:|---:|---:|
| CNN | 1,174,560 | 389,856 | 1,905,056 |
| Projection to the sequence dimension | 131,200 | 147,648 | 147,648 |
| Positional embedding | – | – | 12,288 |
| Sequence model | 657,408 | 1,554,048 | 1,779,456 |
| Final layer normalization | – | 384 | 384 |
| Output layer (`logits`) | 20,046 | 15,054 | 15,054 |
| **Total** | **1,983,214** | **2,106,990** | **3,859,886** |

## Shared design

### Input and output

| | Shape | Description |
|---|---|---|
| Input | `(batch, 64, 256, 1)` | Grayscale image (height, width, channel) with values in [0, 1] |
| Output | `(batch, 64, 78)` | Logits for each time step, without softmax |

- **Time steps:** Each model reduces the width from 256 to 64, so one output step corresponds to a 4-pixel-wide slice of the image. Steps run from left to right.
- **Classes:** 77 characters plus the CTC blank symbol. The blank is class 0 and the characters start at 1.
- **Loss:** All models are trained with CTC loss, which does not need the position of each letter in the image.

### Common building blocks

| Block | Layers |
|---|---|
| Conv-BN-ReLU (`_conv_bn_relu`) | `Conv2D` (same padding, no bias) → `BatchNormalization` → ReLU |
| To sequence (`_to_sequence`) | `Permute` → `Reshape`: `(height, width, channels)` becomes `(width, height × channels)` |
| Output layer (`_ctc_logits`) | `Dense(78)`, always computed in float32 to keep the CTC loss numerically stable |

### How parameters are counted

| Layer | Formula |
|---|---|
| `Conv2D` without bias | kernel height × kernel width × input channels × filters |
| `Conv1D` with bias | (kernel size × input channels + 1) × filters |
| `BatchNormalization` | 4 × channels, half of them non-trainable |
| `LayerNormalization` | 2 × channels |
| `Dense` | (input size + 1) × units |
| `Bidirectional(LSTM)` | 2 × 4 × units × (input size + units + 1) |
| `MultiHeadAttention` (model dimension *d*, here heads × key size = *d*) | 4 × (*d* + 1) × *d* |

Activation, pooling, dropout, reshape, add and multiply layers have no parameters.

In the layer tables below, output shapes omit the batch dimension. Image shapes are (height, width, channels) and sequence shapes are (time steps, features).

## 1. CRNN

The CNN extracts visual features and two bidirectional LSTM layers model the context between letters in both directions.

```text
image → 4 × [Conv-BN-ReLU × 2 → MaxPool] → to sequence → Dense → 2 × BiLSTM → logits
```

| # | Layer | Configuration | Output shape | Parameters |
|---:|---|---|---|---:|
| 0 | Input | | (64, 256, 1) | 0 |
| 1 | Conv-BN-ReLU | 3×3, 32 filters | (64, 256, 32) | 416 |
| 2 | Conv-BN-ReLU | 3×3, 32 filters | (64, 256, 32) | 9,344 |
| 3 | MaxPooling2D | 2×2 | (32, 128, 32) | 0 |
| 4 | Conv-BN-ReLU | 3×3, 64 filters | (32, 128, 64) | 18,688 |
| 5 | Conv-BN-ReLU | 3×3, 64 filters | (32, 128, 64) | 37,120 |
| 6 | MaxPooling2D | 2×2 | (16, 64, 64) | 0 |
| 7 | Conv-BN-ReLU | 3×3, 128 filters | (16, 64, 128) | 74,240 |
| 8 | Conv-BN-ReLU | 3×3, 128 filters | (16, 64, 128) | 147,968 |
| 9 | MaxPooling2D | 2×1 | (8, 64, 128) | 0 |
| 10 | Conv-BN-ReLU | 3×3, 256 filters | (8, 64, 256) | 295,936 |
| 11 | Conv-BN-ReLU | 3×3, 256 filters | (8, 64, 256) | 590,848 |
| 12 | MaxPooling2D | 2×1 | (4, 64, 256) | 0 |
| 13 | To sequence | 4 × 256 features per step | (64, 1024) | 0 |
| 14 | Dense | 128 units, ReLU | (64, 128) | 131,200 |
| 15 | Dropout | 0.25 | (64, 128) | 0 |
| 16 | Bidirectional LSTM | 128 units per direction | (64, 256) | 263,168 |
| 17 | Dropout | 0.25 | (64, 256) | 0 |
| 18 | Bidirectional LSTM | 128 units per direction | (64, 256) | 394,240 |
| 19 | Dropout | 0.25 | (64, 256) | 0 |
| 20 | Dense (`logits`) | 78 units | (64, 78) | 20,046 |
| | **Total** | | | **1,983,214** |

**Design notes**

- The last two pooling layers halve only the height. The width stays at 64, which leaves enough time steps for CTC.
- The second LSTM layer has more parameters than the first because its input has 256 features (both directions of the first layer) instead of 128.

## 2. Gated CNN

This model has no recurrent layers. Dilated 1D convolutions build the context, and a sigmoid gate decides which features pass through each block.

```text
image → Conv-BN-ReLU → 4 × [Conv-BN-ReLU → MaxPool] → to sequence → Dense
      → 6 × gated convolution block → LayerNorm → logits
```

| # | Layer | Configuration | Output shape | Parameters |
|---:|---|---|---|---:|
| 0 | Input | | (64, 256, 1) | 0 |
| 1 | Conv-BN-ReLU | 5×5, 32 filters | (64, 256, 32) | 928 |
| 2 | Conv-BN-ReLU | 3×3, 48 filters | (64, 256, 48) | 14,016 |
| 3 | MaxPooling2D | 2×2 | (32, 128, 48) | 0 |
| 4 | Conv-BN-ReLU | 3×3, 96 filters | (32, 128, 96) | 41,856 |
| 5 | MaxPooling2D | 2×2 | (16, 64, 96) | 0 |
| 6 | Conv-BN-ReLU | 3×3, 128 filters | (16, 64, 128) | 111,104 |
| 7 | MaxPooling2D | 2×1 | (8, 64, 128) | 0 |
| 8 | Conv-BN-ReLU | 3×3, 192 filters | (8, 64, 192) | 221,952 |
| 9 | MaxPooling2D | 2×1 | (4, 64, 192) | 0 |
| 10 | To sequence | 4 × 192 features per step | (64, 768) | 0 |
| 11 | Dense | 192 units, linear | (64, 192) | 147,648 |
| 12 | Dropout | 0.2 | (64, 192) | 0 |
| 13 | Gated convolution block | dilation 1 | (64, 192) | 259,008 |
| 14 | Gated convolution block | dilation 2 | (64, 192) | 259,008 |
| 15 | Gated convolution block | dilation 4 | (64, 192) | 259,008 |
| 16 | Gated convolution block | dilation 1 | (64, 192) | 259,008 |
| 17 | Gated convolution block | dilation 2 | (64, 192) | 259,008 |
| 18 | Gated convolution block | dilation 4 | (64, 192) | 259,008 |
| 19 | LayerNormalization | epsilon 1e-6 | (64, 192) | 384 |
| 20 | Dense (`logits`) | 78 units | (64, 78) | 15,054 |
| | **Total** | | | **2,106,990** |

### Inside a gated convolution block

The feature and gate convolutions both read the normalized input. Their outputs are multiplied element by element.

| Step | Layer | Configuration | Parameters |
|---:|---|---|---:|
| 1 | LayerNormalization | epsilon 1e-6 | 384 |
| 2a | Conv1D (features) | kernel 3, 192 filters, dilated, linear | 110,784 |
| 2b | Conv1D (gate) | kernel 3, 192 filters, dilated, sigmoid | 110,784 |
| 3 | Multiply | features × gate | 0 |
| 4 | Dense | 192 units, linear | 37,056 |
| 5 | Dropout | 0.2 | 0 |
| 6 | Add | block input (residual connection) | 0 |
| | **Block total** | | **259,008** |

**Design notes**

- Each block with dilation *r* widens the context by 2*r* time steps. The six blocks together cover 1 + 2 × (1 + 2 + 4 + 1 + 2 + 4) = 29 time steps, or about 116 pixels, not counting the additional context from the CNN.
- Dilation increases the context without adding parameters, so all six blocks are the same size.

## 3. CNN-Transformer

A residual CNN extracts the features and a Transformer encoder relates every position in the word to every other position.

```text
image → Conv-BN-ReLU → 3 × [residual block × 2] → to sequence → Dense
      → positional embedding → 4 × Transformer block → LayerNorm → logits
```

| # | Layer | Configuration | Output shape | Parameters |
|---:|---|---|---|---:|
| 0 | Input | | (64, 256, 1) | 0 |
| 1 | Conv-BN-ReLU | 5×5, 32 filters, stride 2×2 | (32, 128, 32) | 928 |
| 2 | Residual block | 64 filters, stride 2×2, 1×1 shortcut | (16, 64, 64) | 58,112 |
| 3 | Residual block | 64 filters | (16, 64, 64) | 74,240 |
| 4 | Residual block | 128 filters, stride 2×1, 1×1 shortcut | (8, 64, 128) | 230,912 |
| 5 | Residual block | 128 filters | (8, 64, 128) | 295,936 |
| 6 | Residual block | 192 filters, stride 2×1, 1×1 shortcut | (4, 64, 192) | 579,840 |
| 7 | Residual block | 192 filters | (4, 64, 192) | 665,088 |
| 8 | To sequence | 4 × 192 features per step | (64, 768) | 0 |
| 9 | Dense | 192 units, linear | (64, 192) | 147,648 |
| 10 | PositionalEmbedding | learned, one vector per time step | (64, 192) | 12,288 |
| 11 | Dropout | 0.1 | (64, 192) | 0 |
| 12 | Transformer block | 4 heads, feed-forward size 768 | (64, 192) | 444,864 |
| 13 | Transformer block | 4 heads, feed-forward size 768 | (64, 192) | 444,864 |
| 14 | Transformer block | 4 heads, feed-forward size 768 | (64, 192) | 444,864 |
| 15 | Transformer block | 4 heads, feed-forward size 768 | (64, 192) | 444,864 |
| 16 | LayerNormalization | epsilon 1e-6 | (64, 192) | 384 |
| 17 | Dense (`logits`) | 78 units | (64, 78) | 15,054 |
| | **Total** | | | **3,859,886** |

### Inside a residual block

The main path is Conv-BN-ReLU (3×3) → `Conv2D` (3×3, no bias) → `BatchNormalization`. The shortcut is added to its output, followed by a final ReLU. When the block changes the image size or the number of channels, the shortcut goes through a 1×1 convolution and batch normalization so that the shapes match. Otherwise it is the unchanged input.

| Block | Main path | Shortcut | Total |
|---|---:|---:|---:|
| 64 filters, first | 55,808 | 2,304 | 58,112 |
| 64 filters, second | 74,240 | 0 | 74,240 |
| 128 filters, first | 222,208 | 8,704 | 230,912 |
| 128 filters, second | 295,936 | 0 | 295,936 |
| 192 filters, first | 554,496 | 25,344 | 579,840 |
| 192 filters, second | 665,088 | 0 | 665,088 |

### Inside a Transformer block

Layer normalization comes before each sublayer (pre-norm).

| Step | Layer | Configuration | Parameters |
|---:|---|---|---:|
| 1 | LayerNormalization | epsilon 1e-6 | 384 |
| 2 | MultiHeadAttention | self-attention, 4 heads, key size 48, attention dropout 0.1 | 148,224 |
| 3 | Dropout | 0.1 | 0 |
| 4 | Add | block input (residual connection) | 0 |
| 5 | LayerNormalization | epsilon 1e-6 | 384 |
| 6 | Dense | 768 units, GELU | 148,224 |
| 7 | Dropout | 0.1 | 0 |
| 8 | Dense | 192 units, linear | 147,648 |
| 9 | Dropout | 0.1 | 0 |
| 10 | Add | output of step 4 (residual connection) | 0 |
| | **Block total** | | **444,864** |

**Design notes**

- The CNN reduces the image size with strided convolutions instead of pooling layers.
- Self-attention has no built-in notion of order, so the positional embedding tells the model where each time step is. It is initialized from a normal distribution with standard deviation 0.02.
- The positional embedding has a fixed length of 64 time steps. A model built for one image width cannot be used with another.

## Reproducing the numbers

```python
from models import build_cnn_transformer, build_crnn, build_gated_cnn

for build_model in (build_crnn, build_gated_cnn, build_cnn_transformer):
    build_model().summary()
```

`summary()` lists every Keras layer separately. The tables above combine each convolution with its batch normalization and activation.
