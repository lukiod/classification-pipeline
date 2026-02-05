import tensorflow as tf
import logging
import wandb
from typing import Dict, Any, Tuple
import numpy as np

logger = logging.getLogger("pipeline_logger")

class CustomLogger(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.train_step = 0
        self.val_step = 0
        
    def on_epoch_begin(self, epoch, logs=None):
        wandb.log({"epoch": epoch}, commit=False)
        
    def on_train_batch_end(self, batch, logs=None):
        self.train_step += 1
        wandb.log({
            "train/batch_loss": logs.get('loss'),
            "train/batch_accuracy": logs.get('accuracy'),
            "train/learning_rate": self.model.optimizer.learning_rate.numpy(),
            "batch": self.train_step
        }, commit=False)
        
    def on_epoch_end(self, epoch, logs=None):
        wandb.log({
            "train/epoch_loss": logs.get('loss'),
            "train/epoch_accuracy": logs.get('accuracy'),
            "val/epoch_loss": logs.get('val_loss', 0),
            "val/epoch_accuracy": logs.get('val_accuracy', 0),
        })
        
        # Log model gradients
        gradients = []
        for layer in self.model.layers:
            if hasattr(layer, 'kernel'):
                gradients.append(
                    tf.reduce_mean(tf.abs(layer.kernel)).numpy()
                )
        if gradients:
            mean_gradient = np.mean(gradients)
            max_gradient = np.max(gradients)
            min_gradient = np.min(gradients)

            if max_gradient > 1e3:
                print(f'Warning, exploding gradient detected! Gradient norm of {max_gradient: .2e}')
                wandb.alert(
                    title='Exploding gradient alert',
                    text=f'Warning, exploding gradient detected! Gradient norm of {max_gradient: .2e}'
                )

            if min_gradient < 1e-4:
                print(f'Warning, vanishing gradient detected! Gradient norm of {min_gradient: .2e}')
                wandb.alert(
                    title='Vanishing gradient alert',
                    text=f'Warning, vanishing gradient detected! Gradient norm of {min_gradient: .2e}'
                )

            wandb.log({
                "model/mean_gradient_magnitude": mean_gradient,
                "model/max_gradient_magnitude": max_gradient,
                "model/min_gradient_magnitude": min_gradient,
            })


def log_remark(remark: str):
    """Log a remark to Weights & Biases."""
    wandb.log({"remarks": remark})
