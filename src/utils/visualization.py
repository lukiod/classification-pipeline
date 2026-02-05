import tensorflow as tf
import cv2
import numpy as np
import matplotlib.pyplot as plt
import wandb
from tensorflow.keras.models import Model
import logging
from tensorflow.keras.layers import Input
from src.models.logger import log_remark

logger = logging.getLogger("pipeline_logger")

def grad_cam(config,model, img_path: str):
    """
    Generate a Grad-CAM heatmap for the given model and input image.

    Args:
        model (tf.keras.Model): Trained Keras model to analyze.
        img_path (str): Path to the image to visualize Grad-CAM on.

    Returns:
        None. Displays and logs Grad-CAM heatmaps.
    """
    
    # Initialize Weights & Biases (W&B) for logging
    logger.info(f"Starting Grad-CAM for image: {img_path}")
    log_remark(f"Starting Grad-CAM for image: {img_path}")

    try:
        # Load and preprocess the image
        test_image = cv2.imread(img_path)
        test_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB)
        test_image = cv2.resize(test_image, (config.model.IMG_SIZE, config.model.IMG_SIZE))
        test_image = tf.convert_to_tensor(test_image, dtype=tf.float32) / 255.0
        img_array = tf.expand_dims(test_image, axis=0)
        logger.info("Image loaded and preprocessed.")
        log_remark("Image loaded and preprocessed.")

        # Define the last convolutional layer and create its model
        last_conv_layer_name = "conv2d_149"
        last_conv_layer = model.get_layer(last_conv_layer_name)
        last_conv_layer_model = Model(model.inputs, last_conv_layer.output)

        # Define classifier layers
        classifier_layer_names = [
            'max_pooling2d_149', 'dropout_55', 'flatten_29', 'dense_87', 'dense_88', 'dense_89'
        ]
        classifier_input = Input(shape=(10, 10, 512))
        x = classifier_input
        for layer_name in classifier_layer_names:
            x = model.get_layer(layer_name)(x)
        classifier_model = Model(classifier_input, x)
        logger.info("Grad-CAM model components initialized.")
        log_remark("Grad-CAM model components initialized.")

        # Compute gradients
        with tf.GradientTape() as tape:
            last_conv_layer_output = last_conv_layer_model(img_array)
            preds = classifier_model(last_conv_layer_output)
            top_pred_index = tf.argmax(preds[0])
            top_class_channel = preds[:, top_pred_index]

        grads = tape.gradient(top_class_channel, last_conv_layer_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()

        # Generate heatmap
        last_conv_layer_output = last_conv_layer_output.numpy()[0]
        for i in range(512):
            last_conv_layer_output[:, :, i] *= pooled_grads[i]

        heatmap = np.sum(last_conv_layer_output, axis=-1)
        heatmap = tf.nn.relu(heatmap)

        # Resize and visualize heatmap
        resized_heatmap = cv2.resize(np.array(heatmap), (config.model.IMG_SIZE, config.model.IMG_SIZE))
        logger.info("Grad-CAM heatmap generated.")
        log_remark("Grad-CAM heatmap generated.")

        plt.matshow(resized_heatmap * 255 + img_array[0, :, :, 0] / 255)
        logger.info("Grad-CAM heatmap visualization completed.")
        log_remark("Grad-CAM heatmap visualization completed.")

        # Convert plot to W&B Image
        wandb.log({
            "Grad-CAM": [wandb.Image(plt)],
            "Predicted Class": str(top_pred_index.numpy())
        })
        plt.close()

    except Exception as e:
        logger.error(f"Error during Grad-CAM generation: {e}", exc_info=True)
        raise

def plots_loss(history):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    loss_plot = wandb.Image(plt)
        
        # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    accuracy_plot = wandb.Image(plt)
    plt.close()
        
    wandb.log({
        "visualizations/loss_plot": loss_plot,
        "visualizations/accuracy_plot": accuracy_plot
    })