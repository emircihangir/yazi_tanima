"""Three TensorFlow models that read text from word images (OCR).

    build_crnn             : CNN + bidirectional LSTM
    build_gated_cnn        : fully convolutional gated network
    build_cnn_transformer  : residual CNN + Transformer encoder

All three models share the same input and output, so the same CTC training code works for each:

    Input  : (batch, 64, 256, 1), grayscale image in the range [0, 1]
    Output : (batch, 64, num_classes), logits without softmax

The 64 output time steps are 4-pixel-wide slices of the image, from left to right.
Class 0 is the CTC blank symbol; characters must start at 1.
"""

import tensorflow as tf
from tensorflow.keras import layers

INPUT_SHAPE = (64, 256, 1)  # height, width, channels

# 77 distinct characters in the training labels (including the in-word space) + CTC blank.
NUM_CLASSES = 77 + 1


def _conv_bn_relu(x, filters, kernel_size=3, strides=1):
    # No bias in the convolution because BatchNormalization has its own bias term.
    x = layers.Conv2D(
        filters, kernel_size, strides=strides, padding="same", use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)


def _residual_block(x, filters, strides=(1, 1)):
    shortcut = x
    if strides != (1, 1) or x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=strides, use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)

    x = _conv_bn_relu(x, filters, strides=strides)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, shortcut])
    return layers.Activation("relu")(x)


def _to_sequence(x):
    """(batch, height, width, channels) -> (batch, width, height * channels)."""
    _, height, width, channels = x.shape
    x = layers.Permute((2, 1, 3))(x)
    return layers.Reshape((width, height * channels))(x)


def _ctc_logits(x, num_classes):
    # float32 keeps the CTC loss numerically stable even with mixed precision.
    return layers.Dense(num_classes, dtype="float32", name="logits")(x)


def build_crnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES):
    """The CNN extracts visual features; the BiLSTM models context between letters."""
    inputs = layers.Input(shape=input_shape, name="image")

    # The width is halved only twice, which leaves enough time steps.
    x = inputs
    for filters, pool_size in (
        (32, (2, 2)),
        (64, (2, 2)),
        (128, (2, 1)),
        (256, (2, 1)),
    ):
        x = _conv_bn_relu(x, filters)
        x = _conv_bn_relu(x, filters)
        x = layers.MaxPooling2D(pool_size)(x)

    x = _to_sequence(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)

    for _ in range(2):
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
        x = layers.Dropout(0.25)(x)

    return tf.keras.Model(inputs, _ctc_logits(x, num_classes), name="crnn")


def _gated_conv_block(x, filters, dilation_rate, dropout):
    """Residual block in which a sigmoid gate selects the features that pass through."""
    shortcut = x
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    features = layers.Conv1D(
        filters, 3, padding="same", dilation_rate=dilation_rate
    )(x)
    gate = layers.Conv1D(
        filters, 3, padding="same", dilation_rate=dilation_rate, activation="sigmoid"
    )(x)
    x = layers.Multiply()([features, gate])
    x = layers.Dense(filters)(x)
    x = layers.Dropout(dropout)(x)
    return layers.Add()([x, shortcut])


def build_gated_cnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES):
    """Has no recurrent layers; builds context with dilated convolutions."""
    inputs = layers.Input(shape=input_shape, name="image")

    x = _conv_bn_relu(inputs, 32, kernel_size=5)
    for filters, pool_size in (
        (48, (2, 2)),
        (96, (2, 2)),
        (128, (2, 1)),
        (192, (2, 1)),
    ):
        x = _conv_bn_relu(x, filters)
        x = layers.MaxPooling2D(pool_size)(x)

    x = _to_sequence(x)
    x = layers.Dense(192)(x)
    x = layers.Dropout(0.2)(x)

    # Together the six blocks cover 29 time steps, or about 116 pixels.
    for dilation_rate in (1, 2, 4, 1, 2, 4):
        x = _gated_conv_block(x, 192, dilation_rate, dropout=0.2)

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return tf.keras.Model(inputs, _ctc_logits(x, num_classes), name="gated_cnn")


@tf.keras.utils.register_keras_serializable(package="handwriting_recognition")
class PositionalEmbedding(layers.Layer):
    """Adds a learned position vector to each time step."""

    def build(self, input_shape):
        self.embedding = self.add_weight(
            name="embedding",
            shape=(1, input_shape[1], input_shape[2]),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs + tf.cast(self.embedding, inputs.dtype)


def _transformer_block(x, model_dim, num_heads, ff_dim, dropout):
    """Pre-norm encoder block: normalization is applied before each sublayer."""
    shortcut = x
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=model_dim // num_heads, dropout=dropout
    )(x, x)
    x = layers.Dropout(dropout)(x)
    x = layers.Add()([x, shortcut])

    shortcut = x
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.Dense(ff_dim, activation="gelu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(model_dim)(x)
    x = layers.Dropout(dropout)(x)
    return layers.Add()([x, shortcut])


def build_cnn_transformer(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES):
    """The residual CNN extracts features; self-attention sees the whole word at once."""
    model_dim = 192
    inputs = layers.Input(shape=input_shape, name="image")

    x = _conv_bn_relu(inputs, 32, kernel_size=5, strides=(2, 2))
    for filters, strides in (
        (64, (2, 2)),
        (128, (2, 1)),
        (192, (2, 1)),
    ):
        x = _residual_block(x, filters, strides=strides)
        x = _residual_block(x, filters)

    x = _to_sequence(x)
    x = layers.Dense(model_dim)(x)
    x = PositionalEmbedding(name="positional_embedding")(x)
    x = layers.Dropout(0.1)(x)

    for _ in range(4):
        x = _transformer_block(
            x, model_dim, num_heads=4, ff_dim=4 * model_dim, dropout=0.1
        )

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return tf.keras.Model(inputs, _ctc_logits(x, num_classes), name="cnn_transformer")
