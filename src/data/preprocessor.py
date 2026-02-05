import tensorflow as tf
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
import logging
import wandb
from typing import Dict, Any
from src.models.logger import log_remark

logger = logging.getLogger("pipeline_logger")
class DataPreprocessor:
    """
    A class to preprocess data and provide metrics for model training

    Attributes:
        config: Project configuration dictionary
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize our DataPreprocessor

        Args:
            config (dict): Project configuration dictionary
        """

        self.config = config
        self.validate_loss_type()

    def validate_loss_type(self) -> None:
        """
        Validate the loss type in the configuration.

        Raises:
            ValueError: If the loss type is invalid.
        """

        loss_type = self.config.get("model", {}).get("LOSS", None)
        if loss_type not in self.config.model.VALID_LOSS_TYPES:
            logger.error(f"Invalid loss type provided: {loss_type}. Supported loss types: {self.config.model.VALID_LOSS_TYPES}")
            log_remark(f"Invalid loss type provided: {loss_type}. Supported loss types: {self.config.model.VALID_LOSS_TYPES}")
            raise ValueError(f"Invalid loss type: '{loss_type}'. Must be one of {self.config.model.VALID_LOSS_TYPES}")
        logger.info(f"Valid loss type detected: {loss_type}")
        log_remark(f"Valid loss type detected: {loss_type}")

    def get_class_weights(self, dataset: tf.data.Dataset) -> Dict[int, float]:
        """
        Compute class weights for our weighted loss function

        Args:
            dataset: Our training dataset

        Returns:
            class_weights (dict): Dictionary of class weights for our disease and Healthy classes 
        """

        logger.info("Calculating class weights.")
        log_remark("Calculating class weights.")

        try:
            labels = []

            for _, batch_labels in dataset:
                label_shape = batch_labels.shape
                if len(label_shape) > 1 and label_shape[1] > 1:
                    batch_indices = tf.argmax(batch_labels, axis=1)
                    labels.extend(batch_indices.numpy()) 
                else:
                    labels.extend(batch_labels.numpy()) 

            labels_flattened = np.array(labels).ravel()

            class_weights_arr = compute_class_weight(
                class_weight="balanced", classes=np.unique(labels_flattened), y=labels_flattened
            )

            class_weights = {i: weight for i, weight in enumerate(class_weights_arr)}
    
            # Log class weights as artifact
            wandb.log({"class_weights": class_weights})

            return class_weights
        except Exception as e:
            logger.error(f"Error while calculating class weights: {e}", exc_info=True)
            log_remark(f"Error while calculating class weights: {e}")
            raise
