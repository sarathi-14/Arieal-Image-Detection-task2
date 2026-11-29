"""Model architectures for Custom CNN and Transfer Learning (MobileNetV2, EfficientNetB0, ResNet50)."""

from __future__ import annotations

from typing import Tuple

from tensorflow import keras
from tensorflow.keras import layers

from src.config import CNN_LEARNING_RATE, INPUT_SHAPE, TRANSFER_FINETUNE_LR, TRANSFER_HEAD_LR


def _binary_metrics() -> list:
    return [
        keras.metrics.BinaryAccuracy(name="accuracy"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
        keras.metrics.AUC(name="auc"),
    ]


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    learning_rate: float = CNN_LEARNING_RATE,
) -> keras.Model:
    """Build a CPU-friendly 4-block Custom CNN for binary Bird vs. Drone classification."""
    inputs = keras.Input(shape=input_shape, name="input_image")

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv_block1")(inputs)
    x = layers.BatchNormalization(name="bn_block1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block1")(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv_block2")(x)
    x = layers.BatchNormalization(name="bn_block2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block2")(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv_block3")(x)
    x = layers.BatchNormalization(name="bn_block3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block3")(x)

    # Block 4
    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="conv_block4")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block4")(x)

    # Classification head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(128, activation="relu", name="fc_dense")(x)
    x = layers.Dropout(0.5, name="fc_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output_prob")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Custom_Aerial_CNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=_binary_metrics(),
    )
    return model


def _get_backbone(backbone_name: str, input_shape: Tuple[int, int, int], weights: str = "imagenet") -> keras.Model:
    key = backbone_name.lower().strip()
    if key == "mobilenetv2":
        return keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=weights,
        )
    if key == "efficientnetb0":
        return keras.applications.EfficientNetB0(
            input_shape=input_shape,
            include_top=False,
            weights=weights,
        )
    if key == "resnet50":
        return keras.applications.ResNet50(
            input_shape=input_shape,
            include_top=False,
            weights=weights,
        )
    raise ValueError(
        f"Unsupported backbone '{backbone_name}'. Expected 'mobilenetv2', 'efficientnetb0', or 'resnet50'."
    )


def build_transfer_model(
    backbone_name: str,
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    learning_rate: float = TRANSFER_HEAD_LR,
    weights: str = "imagenet",
) -> Tuple[keras.Model, keras.Model]:
    """Build a transfer learning binary classifier with a frozen pretrained base.

    Returns (full_model, base_model) so upper layers can be unfrozen for fine-tuning.
    """
    base_model = _get_backbone(backbone_name, input_shape=input_shape, weights=weights)
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.3, name="head_dropout_2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output_prob")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=f"Transfer_{backbone_name}")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=_binary_metrics(),
    )
    return model, base_model


def unfreeze_for_fine_tuning(
    model: keras.Model,
    base_model: keras.Model,
    unfreeze_last_n_layers: int = 30,
    learning_rate: float = TRANSFER_FINETUNE_LR,
) -> keras.Model:
    """Unfreeze the upper layers of the pretrained backbone and recompile with a low LR."""
    base_model.trainable = True
    if unfreeze_last_n_layers > 0:
        for layer in base_model.layers[:-unfreeze_last_n_layers]:
            layer.trainable = False

    # Keep BatchNormalization layers frozen during fine-tuning for stability
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=_binary_metrics(),
    )
    return model
