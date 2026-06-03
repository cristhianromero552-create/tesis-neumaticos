import cv2
import numpy as np
import tensorflow as tf
import streamlit as st


def make_gradcam_heatmap(
    img_array,
    model,
    last_conv_layer_name="conv5_block3_out"
):
    
    if last_conv_layer_name not in [
        layer.name for layer in model.layers
    ]:
        raise ValueError(
            f"La capa {last_conv_layer_name} no existe."
        )

    grad_model = tf.keras.models.Model(

        inputs=model.inputs,

        outputs=[
            model.get_layer(
                last_conv_layer_name
            ).output,

            model.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            img_array
        )

        pred_index = tf.argmax(
            predictions[0]
        ).numpy()

        class_channel = predictions[
            :, pred_index
        ]

    grads = tape.gradient(
        class_channel,
        conv_outputs
    )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0,1,2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(
        heatmap
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    max_val = tf.math.reduce_max(
        heatmap
    )

    if max_val > 0:
        heatmap /= max_val

    return heatmap.numpy()

def overlay_gradcam(
    original_image,
    heatmap,
    alpha=0.4
):

    heatmap = cv2.resize(

        heatmap,

        (
            original_image.shape[1],
            original_image.shape[0]
        )
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )
    
    original_image = np.uint8(
        original_image
    )

    superimposed_img = cv2.addWeighted(

        original_image,

        1 - alpha,

        heatmap,

        alpha,

        0
    )

    return superimposed_img

def generate_gradcam(
    model,
    original_image,
    img_array
):

    try:

        heatmap = make_gradcam_heatmap(
            img_array,
            model
        )

        gradcam_image = overlay_gradcam(
            original_image,
            heatmap
        )

        return heatmap, gradcam_image

    except Exception as e:

        print(
            f"Error Grad-CAM: {e}"
        )

        return None, original_image