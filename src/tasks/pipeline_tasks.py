# src/tasks/pipeline_tasks.py
from prefect import task
from typing import Dict, Any, Tuple
import tensorflow as tf
from src.data.data_loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.models.model import ModelBuilder
from src.models.logger import CustomLogger
from src.utils.visualization import grad_cam
from src.utils.metrics import evaluate_model_performance
from src.utils.visualization import plots_loss
import logging

logger = logging.getLogger("pipeline_logger")


@task(cache_policy=None)
def split_data (config, base_dir, output_dir):
    """
    Task to load and augment our data

    Args:
        config: Project configuration directory
        train_dir: Directory to train data
        test_dir: Directory to test data
    
    Returns:
        train_data_augmented: Augmented train data
        test_data: Testing dataset
    """

    loader = DataLoader(config)
    loader.create_train_test_val_split(base_dir, output_dir)
    return base_dir,output_dir

@task(cache_policy=None)
def load_data(config, train_dir, test_dir, val_dir):
    """
    Task to load and augment our data

    Args:
        config: Project configuration directory
        train_dir: Directory to train data
        test_dir: Directory to test data
    
    Returns:
        train_data_augmented: Augmented train data
        test_data: Testing dataset
    """
    
    loader = DataLoader(config)
    train_data, test_data, val_data = loader.load_data(train_dir, test_dir, val_dir)
    train_data_augmented = loader.augment_data(train_data, is_train=True)
    return train_data_augmented, test_data, val_data


@task(cache_policy=None)
def process_data(config, train_data):
    """
    Task process our data and compute our class weights

    Args:
        config: Project configuration directory
        train_data: Training dataset
    
    Returns:
        class_weights: Directory of class weights for our disease and Healthy classes
    """
    processor = DataPreprocessor(config)
    class_weights  = processor.get_class_weights(train_data)
    return class_weights

@task(cache_policy=None)
def build_model(config, loss, class_weights):
    """
    Build and compile our model

    Args:
        config: Project configuration dictionary
        loss: Loss category
        class_weights: Class weights for our disease and Healthy classes
        train_data: Our training dataset
    
    Returns:
        build_result: tuple containing builder and model
            - builder: Confgured ModelBuilder object
            - model: Compiled model
    """
    
    builder = ModelBuilder(config, loss, class_weights)
    model = builder.build_model()
    return builder, model

@task(cache_policy=None)
def train_model(builder, model, train_data, val_data):
    """
    Train our model

    Args:
        builder: Configured ModelBuilder object
        model: Compiled model
        train_data: Our training dataset
    
    Returns:
        history: History object describing model training
    """

    history = builder.train_model(model, train_data, val_data)
    return model, history

@task(cache_policy=None)
def test_model(builder, model, test_data):
    """
    Test our model

    Args:
        builder: Configured ModelBuilder object
        model: Compiled model
        test_data: Our training dataset
    
    Returns:
        pred_labels: Predictions obtained from testing dataset
    """

    pred_labels = builder.test_model(model, test_data)
    return pred_labels
 

@task(cache_policy=None)
def evaluate_model(config, pred_labels, test_labels):
    """Task to evaluate the metrices"""
    accuracy, roc_auc, clf_report, conf_matrix=evaluate_model_performance(config,pred_labels,test_labels)
    return accuracy, roc_auc, clf_report, conf_matrix


@task(cache_policy=None)
def grad_cam_task(config, model, img_path):
    """Task to generate gradcam ovisualization"""
    grad_cam(config,model,img_path)
@task(cache_policy=None)
def lplots(history):
    """Task to generate gradcam ovisualization"""
    plots_loss(history)