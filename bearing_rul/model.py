"""The RUL regression CNN from IMS.ipynb (build_rul_cnn_v2)."""

from tensorflow.keras import layers, models
from tensorflow.keras.regularizers import l2


def _conv_block(filters, dropout):
    return [
        layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.SpatialDropout2D(dropout),
    ]


def build_rul_cnn_v2(input_shape=(224, 224, 3)):
    """Three conv blocks, global average pooling, sigmoid output in [0, 1]."""
    return models.Sequential(
        [
            layers.Input(shape=input_shape),
            *_conv_block(32, 0.2),
            *_conv_block(64, 0.3),
            *_conv_block(128, 0.4),
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu", kernel_regularizer=l2(0.001)),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="rul_cnn_v2",
    )
