import tensorflow as tf
from tensorflow.keras.models import Sequential, Model # type: ignore
from tensorflow.keras.layers import (Dense, Conv2D, BatchNormalization, ReLU, MaxPooling2D, Dropout, Flatten, Input)# type: ignore
from tensorflow.keras.callbacks import LearningRateScheduler # type: ignore
import logging
import wandb
from typing import Dict, Any, Tuple
from src.models.logger import CustomLogger
import os
import numpy as np 
from src.models.logger import log_remark


###here we are creating the logging object to log the information
logger = logging.getLogger("pipeline_logger")


class ModelBuilder:
    """
    Object to apply config, build, and train our model

    Attr:
        config (dict): Project configuration dictionary
        loss (str): Category for our loss function
        class_weights (dict): Class weights we obtained from data preprocessing
    """
    def __init__(self, config: Dict[str, Any], loss: str, class_weights: Dict[int, float]) -> None:
        """
        Initialize our ModelBuilder object

        Args:
            config (dict): Project configuration dictionary
            loss (str): Category for our loss function
            class_weights (dict): Class weights we obtained from data preprocessing
        """
        self.config = config
        self.class_weights = class_weights
        self.criterion = self.load_loss(loss, class_weights)
        self.lr_scheduler = self.create_lr_scheduler(self.config.scheduler.scheduler_type,self.config.scheduler.decay)
    
    def load_loss(self, loss: str, class_weights: Dict[int, float]) -> Any:
        """
        Load our loss function (only supports weighted binary crossentropy for now)

        Args:
            loss (str): Category for our loss function
            class_weights (dict): Class weights we obtained from data preprocessing
        
        Returns:
            loss_fn (function): Loss function to use for model training
        """
        ##Created the condition for multiclass and binary weight balancing
        if isinstance(loss, str):
            if loss == 'weighted_bce' or loss == 'weighted_binary_crossentropy':
                def weighted_bce(class_weights):
                    def loss_fn(y_true, y_pred):
                            y_true = tf.squeeze(tf.cast(y_true, tf.float32)) 
                            y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7) 
                            bce_loss = -(
                                class_weights[1] * y_true * tf.math.log(y_pred)
                                + class_weights[0] * (1 - y_true) * tf.math.log(1 - y_pred)
                            )
                            return tf.reduce_mean(bce_loss)
                    return loss_fn
                return weighted_bce
            elif loss == 'categorical_crossentropy':
                def categorical_crossentropy(class_weights):
                    def loss_fn(y_true,y_pred):
                        y_true = tf.cast(y_true, tf.float32)
                        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0)
                        n_classes = tf.keras.backend.int_shape(y_pred)[1]
                        weight_vector = tf.constant([class_weights[i] for i in range(n_classes)], dtype=tf.float32)
                        weight_vector = tf.reshape(weight_vector, (1, n_classes))
                        weighted_losses = y_true * tf.math.log(y_pred) * weight_vector
                        losses = -tf.reduce_sum(weighted_losses, axis=1)
                        return tf.reduce_mean(losses)
                    return loss_fn
                return categorical_crossentropy ##TODO CHANGE IT IF THIS DOES NOT WORKS
    
    
    def create_lr_scheduler(self,scheduler_type:str, decay:float)->LearningRateScheduler:
        """
        Create a simple learning rate scheduler with multiple decay options
        
        Args:
            scheduler_type (str): Type of decay ('time', 'exp')
            decay (float): Decay rate for time and exp decay
            
        Returns:
            LearningRateScheduler: The learning rate scheduler
        """
        def time_decay(epoch, lr):
            return lr / (1 + decay * epoch)
        
        def exp_decay(epoch, lr):
            return lr * (1 - decay)
        
        scheduler_map = {
            'time': time_decay,
            'exp': exp_decay,
        }
        
        if scheduler_type not in scheduler_map:
            raise ValueError("scheduler_type must be one of: 'time', 'exp'")
            
        return LearningRateScheduler(scheduler_map[scheduler_type])
        
    def build_model(self) -> tf.keras.Model:
        """
        Build and compile our model

        Returns:
            model (MobileNetV2): Our compiled model
        """
        
        layer_index = self.config.model.layer_index
        dropout_index = self.config.model.dropout_index
        flatten_index = self.config.model.flatten_index
        dense_index = self.config.model.dense_index

        model_layers = []
        for i in range(len(self.config.model.conv_filters)):
            print()
            if i == 0:
                # adding the input convolution layer
                model_layers.append(Conv2D(filters=self.config.model.conv_filters[i], 
                                        kernel_size=self.config.model.KERNEL_SIZE, 
                                        activation=self.config.model.ACTIVATION, 
                                        input_shape=(self.config.model.IMG_SIZE, self.config.model.IMG_SIZE, self.config.model.NUM_CHANNELS), name=f'conv2d_{layer_index}'))
            else:
                # add convolution layer
                model_layers.append(Conv2D(filters=self.config.model.conv_filters[i], 
                                        kernel_size=self.config.model.KERNEL_SIZE, 
                                        activation=self.config.model.ACTIVATION,
                                        name=f'conv2d_{layer_index}'))

            # add batch norm layer
            model_layers.append(BatchNormalization(name=f'batch_normalization_{layer_index}'))

            # add ReLU layer
            model_layers.append(ReLU(name=f're_lu_{layer_index}'))

            # add spatial pooling layer
            model_layers.append(MaxPooling2D(pool_size=2, strides=2, name=f'max_pooling2d_{layer_index}'))

            # add dropout layer
            model_layers.append(Dropout(self.config.model.dropout_rates.conv, name=f'dropout_{dropout_index}'))

            layer_index += 1
            dropout_index += 1

        # add fully connected layers (except for output layer)
        model_layers.append(Flatten(name=f'flatten_{flatten_index}'))

        for dense_units in self.config.model.dense_layers:
            model_layers.append(Dense(dense_units, activation=self.config.model.ACTIVATION, name=f"dense_{dense_index}"))
            model_layers.append(Dropout(self.config.model.dropout_rates.dense, name=f"dropout_{dropout_index}"))
            dense_index += 1
            dropout_index += 1

        # define activation for output layer
            assert self.config.model.LABEL_MODE in ['binary', 'categorical']
            activation_map = {'binary': 'sigmoid', 'categorical': 'softmax'}

        # define number of output nodes
        output_nodes = self.config.model.NUM_CLASSES
        if self.config.model.NUM_CLASSES == 2:
            output_nodes = 1

        model_layers.append(Dense(output_nodes, activation=activation_map[self.config.model.LABEL_MODE], name=f"dense_{dense_index}"))
        
        model = Sequential(model_layers)
        model.summary()
        criterion = self.criterion(self.class_weights)

        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.model.LEARNING_RATE),
                      loss=criterion,
                      metrics=list(self.config.evaluation.METRICS))
        
        return model

    def train_model(self, model, train_data, val_data):
        """
        Train our model and log results

        Args:
            config (dict): Project configuration dictionary
            model (MobileNetV2): Our compiled model
            train_data: Our training dataset

        Returns:
            history: History object from Keras after concluding model training
        """

        wandb_run_dir = wandb.run.dir
        hydra_dir = os.getcwd()
        model_name = f"model_hydra_{os.path.basename(hydra_dir)}_wandb_{wandb.run.id}.keras"
        model_path = os.path.join(wandb_run_dir,model_name) 
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor='val_accuracy',
            mode='auto',
            save_best_only=True,
            verbose=1,
            save_freq='epoch'            
        )

        ##here we are fitting the model and also giving the validation so that we can analyze the performance of the model
        history = model.fit(
            train_data,
            validation_data=val_data,
            epochs=self.config.model.NUM_EPOCHS,
            callbacks=[self.lr_scheduler, CustomLogger(),checkpoint_callback]
        )

        
        print(f"Saving model to: {model_path}")

        print(f"Wandb Run ID: {wandb.run.id}")
        print(f"Wandb Run Dir: {wandb.run.dir}")
        model.save(model_path)

        return history

    def test_model(self, model, test_data):
        """
        Evaluate model performance

        Args:
            test_data: Our testing dataset
        
        Returns:
            pred_labels: Our predicted labels corresponding to our testing dataset
        """
    
        pred_labels = model.predict(test_data, verbose=1)
        return pred_labels
