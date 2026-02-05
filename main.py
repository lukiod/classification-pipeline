from src.utils.logging_config import setup_logger
from src.tasks.pipeline_tasks import (
    split_data,
    load_data,
    process_data,
    build_model,
    train_model,
    test_model,
    evaluate_model,
    grad_cam_task,
    lplots
)

import os
from time import sleep
from datetime import datetime
from typing import Dict, List, Tuple, Any
import numpy as np
import tensorflow as tf
import yaml
from tensorflow.keras import Sequential
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import (
    RandomFlip,
    RandomRotation,
    RandomContrast,
    GlobalAveragePooling2D,
    Dense,
    Dropout,Conv2D, BatchNormalization, ReLU, MaxPooling2D,  Flatten
)
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.callbacks import LearningRateScheduler
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.losses import CategoricalCrossentropy
import matplotlib.pyplot as plt 
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, confusion_matrix, roc_curve
import logging
import wandb
from wandb.integration.keras import WandbCallback
import shutil

from prefect import flow, task
import math
import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf
import seaborn as sns 
from src.models.logger import log_remark

logger = logging.getLogger("pipeline_logger")


@hydra.main(config_path="config", config_name="config", version_base='1.1')
def main(cfg: DictConfig):
    # Initialize logging and wandb
    logger = setup_logger()

    OmegaConf.set_struct(cfg, False)
    wandb.init(
        project=cfg.wandb.project,
        config={
            "learning_rate": cfg.model.LEARNING_RATE,
            "batch_size": cfg.model.BATCH_SIZE,
            "epochs": cfg.model.NUM_EPOCHS,
            "image_size": cfg.model.IMG_SIZE,
            "architecture": "Custom CNN",
            "dataset": cfg.wandb.DATASET ,
        }
    )

    if not cfg.get("REMARKS") or not cfg.experiment.REMARKS:
        logger.warning("Remarks are missing in the config.")
        remarks = input("Please enter your remarks for this run: ")
        cfg.experiment.REMARKS = remarks  # Update config with user input
        log_remark(remarks)
        logger.info(f"Using remarks from config: {remarks}")
    else:
        remarks = cfg.experiment.REMARKS
        log_remark(remarks)
        logger.info(f"Using remarks from config: {remarks}")
    

    
    data = cfg.data.base_dir
    orig = cfg.data.orig

    TRAIN_DIR = os.path.join(cfg.data.orig, 'train')
    TEST_DIR = os.path.join(cfg.data.orig, 'test')
    VAL_DIR = os.path.join(cfg.data.orig, 'val')
    
    # dynamically get class names + number of classes
    if not cfg.model.get('CLASS_NAMES', None):
        class_names = os.listdir(data)
        class_names = [cn for cn in class_names if cn != '.DS_Store'] # TODO find out why DS_Store shows up and prevent it
        cfg.model.CLASS_NAMES = class_names

    if not cfg.model.get('NUM_CLASSES', None):
        cfg.model.NUM_CLASSES = len(cfg.model.CLASS_NAMES)

    # assign label mode based on this
    if not cfg.model.get('LABEL_MODE', None):
        if cfg.model.NUM_CLASSES > 2:
            cfg.model.LABEL_MODE = 'categorical'
        else:
            cfg.model.LABEL_MODE = 'binary'

    LOSS = cfg.model.LOSS
    print("Starting pipeline with the following configuration:")
    try:
        logger.info("Starting pipeline...")
        log_remark("Starting pipeline...")

        split, orig_data = split_data(cfg, data, orig)
        logger.info("Data splitting completed successfully.")
        log_remark("Data splitting completed successfully.")

        train_data, test_data, val_data = load_data(cfg, TRAIN_DIR, TEST_DIR, VAL_DIR)
        logger.info("Data loading completed successfully.")
        log_remark("Data loading completed successfully.")

        class_weights = process_data(cfg, train_data)
        logger.info("Data processing completed successfully.")
        log_remark("Data processing completed successfully.")

        builder, model = build_model(cfg, LOSS, class_weights)
        logger.info("Model building completed successfully.")
        log_remark("Model building completed successfully.")

        fitted_model, history = train_model(builder, model, train_data, val_data)
        logger.info("Model training completed successfully.")
        log_remark("Model training completed successfully.")

        pred_labels = test_model(builder, fitted_model, test_data) 
        logger.info("Model testing completed successfully.")
        log_remark("Model testing completed successfully.")

        grad_cam_task(cfg,model, cfg.data.IMG_PATH)
        logger.info("Gradcam Generated successfully.")
        log_remark("Gradcam Generated successfully.")

        lplots(history)
        log_remark("Plot is complete.")

        accuracy, roc_auc, clf_report, conf_matrix = evaluate_model(cfg, pred_labels, test_data)
        print("Training finished, metrics are as follows:")
        print(f'Final Accuracy: {accuracy}')
        print(f'Final ROC-AUC: {roc_auc}')
        print(f'Classification report:\n{clf_report}')
        print(f'Confusion Matrix:\n{conf_matrix}')
        return history, accuracy, roc_auc, clf_report, conf_matrix
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        log_remark(f"Pipeline failed: {e}")

        raise

if __name__ == '__main__':
    main()