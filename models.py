"""Kelime görsellerinden metin okuyan (OCR) üç TensorFlow modeli.

    build_crnn             : CNN + çift yönlü LSTM
    build_gated_cnn        : tamamen evrişimli, kapılı (gated) ağ
    build_cnn_transformer  : artık bağlantılı CNN + Transformer kodlayıcı

Üç modelin de girdi ve çıktısı aynıdır, aynı CTC eğitim koduyla kullanılabilir:

    Girdi : (batch, 64, 256, 1), [0, 1] aralığında gri tonlamalı görsel
    Çıktı : (batch, 64, num_classes), softmax uygulanmamış logit değerleri

Çıktıdaki 64 zaman adımı, görselin soldan sağa 4 piksellik dilimleridir.
0 numaralı sınıf CTC boşluk (blank) sembolüdür; karakterler 1'den başlamalıdır.
"""

import tensorflow as tf
from tensorflow.keras import layers

INPUT_SHAPE = (64, 256, 1)  # yükseklik, genişlik, kanal

# Eğitim etiketlerindeki 77 farklı karakter (kelime içi boşluk dahil) + CTC blank.
NUM_CLASSES = 77 + 1


def _conv_bn_relu(x, filters, kernel_size=3, strides=1):
    # BatchNormalization kendi bias terimini içerdiği için evrişimde bias yok.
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
    """(batch, yükseklik, genişlik, kanal) -> (batch, genişlik, yükseklik * kanal)."""
    _, height, width, channels = x.shape
    x = layers.Permute((2, 1, 3))(x)
    return layers.Reshape((width, height * channels))(x)


def _ctc_logits(x, num_classes):
    # float32: mixed precision kullanılsa da CTC kaybı sayısal olarak kararlı kalır.
    return layers.Dense(num_classes, dtype="float32", name="logits")(x)


def build_crnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES):
    """CNN görsel özellikleri çıkarır, BiLSTM harfler arası bağlamı modeller."""
    inputs = layers.Input(shape=input_shape, name="image")

    # Genişlik yalnızca iki kez yarıya iner; böylece yeterli zaman adımı kalır.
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
    """Sigmoid kapının hangi özelliklerin geçeceğini seçtiği artık blok."""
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
    """Tekrarlayan katman içermez; bağlamı genişletilmiş (dilated) evrişimlerle kurar."""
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

    # Altı blok birlikte 29 zaman adımını, yani yaklaşık 116 pikseli görür.
    for dilation_rate in (1, 2, 4, 1, 2, 4):
        x = _gated_conv_block(x, 192, dilation_rate, dropout=0.2)

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return tf.keras.Model(inputs, _ctc_logits(x, num_classes), name="gated_cnn")


@tf.keras.utils.register_keras_serializable(package="yazi_tanima")
class PositionalEmbedding(layers.Layer):
    """Her zaman adımına öğrenilen bir konum vektörü ekler."""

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
    """Normalizasyonu alt katmanlardan önce uygulayan (pre-norm) kodlayıcı bloğu."""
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
    """Artık CNN özellikleri çıkarır, öz-dikkat tüm kelimeye aynı anda bakar."""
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
