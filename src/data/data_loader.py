import os
import shutil
import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomContrast
from tensorflow.keras import Sequential
from sklearn.model_selection import train_test_split
from typing import Dict, Any, Tuple
import wandb
import logging
import numpy as np
from src.models.logger import log_remark

logger = logging.getLogger("pipeline_logger")


class DataLoader:
    """
    A class to load and augment data for model training and testing

    Attributes:
        config: Project configuration dictionary
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize data loader

        Args:
            config (dict): Project configuration dictionary
        """

        self.config = config

    def create_train_test_val_split(self, base_dir: str, output_dir: str) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
        """
        Creates train (80%), test (10%), and validation (10%) splits from a base directory of images. Puts images in local folder.
        
        Parameters:
        base_dir (str): Path to the base directory containing class folders
        output_dir (str): Path where splits will be created
        """

        try:
            logger.info("Starting train-test-validation split...")
            log_remark("Starting train-test-validation split...")

            # Create necessary directories
            for split in ['train', 'test', 'val']:
                for class_name in self.config.model.CLASS_NAMES:
                    os.makedirs(os.path.join(output_dir, split, class_name), exist_ok=True)
            
            total_train = 0
            total_test = 0
            total_val = 0
            
            # Process each class
            for class_name in self.config.model.CLASS_NAMES:
                # Get list of files in the class directory
                files = os.listdir(os.path.join(base_dir, class_name))
                
                # First split: separate train set (80%)
                train_files, temp_files = train_test_split(files, 
                                                        test_size=0.2,  # 20% for test+val
                                                        random_state=42)
                
                # Second split: split remaining 20% into test and val (50% each = 10% of total)
                test_files, val_files = train_test_split(temp_files,
                                                    test_size=0.5,  # 50% of 20% = 10%
                                                    random_state=42)
                
                # Print distribution for this class
                print(f"{class_name}:")
                print(f"  Train: {len(train_files)} images ({len(train_files)/len(files)*100:.1f}%)")
                print(f"  Test:  {len(test_files)} images ({len(test_files)/len(files)*100:.1f}%)")
                print(f"  Val:   {len(val_files)} images ({len(val_files)/len(files)*100:.1f}%)")
                
                # Update totals
                total_train += len(train_files)
                total_test += len(test_files)
                total_val += len(val_files)
                
                # Copy files to respective directories
                for split, files in [('train', train_files), 
                                ('test', test_files), 
                                ('val', val_files)]:
                    for fname in files:
                        src = os.path.join(base_dir, class_name, fname)
                        dst = os.path.join(output_dir, split, class_name, fname)
                        shutil.copy2(src, dst)
            
            # Print total distribution
            print("\nTotal distribution:")
            print(f"Training set:   {total_train} images ({total_train/(total_train + total_test + total_val)*100:.1f}%)")
            print(f"Test set:       {total_test} images ({total_test/(total_train + total_test + total_val)*100:.1f}%)")
            print(f"Validation set: {total_val} images ({total_val/(total_train + total_test + total_val)*100:.1f}%)")
            print(f"Total:          {total_train + total_test + total_val} images")

            return total_train, total_test, total_val
        
        except Exception as e:
            logger.error(f"Error in train-test-validation split: {e}", exc_info=True)
            raise

    def load_data(self, train_dir: str, test_dir: str, val_dir: str) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
        """
        Load and preprocess train and test image directories

        Args:
            train_dir (str): Directory to training data (contains subfolders disease and Healthy)
            test_dir (str): Directory to training data (contains subfolders disease and Healthy)
        
        Returns:
            data: A tuple containing the training and and testing datasets
                - The first element is the train dataset
                - The second element is the testing dataset
        """

        try:
            logger.info("Loading training and testing datasets...")
            logger.debug(f"Training directory: {train_dir}, Testing directory: {test_dir}")
            log_remark("Loading training and testing datasets...")
            log_remark(f"Training directory: {train_dir}, Testing directory: {test_dir}")

        # load train data as image dataset
            train_data = image_dataset_from_directory(
                directory=train_dir,
                batch_size=self.config.model.BATCH_SIZE,
                image_size=(self.config.model.IMG_SIZE, self.config.model.IMG_SIZE),
                label_mode=self.config.model.LABEL_MODE,
                class_names=self.config.model.CLASS_NAMES,
                shuffle=True,
                color_mode='rgb'
            )
            logger.info(f"Training data loaded successfully with {len(train_data)} batches.")
            log_remark(f"Training data loaded successfully with {len(train_data)} batches.")
            # limit size (w/o this there is an  EOF error)
            train_data = train_data.take(len(train_data))
            logger.debug("Training data size limited to avoid EOF errors.")

            # load test data as image dataset
            test_data = image_dataset_from_directory(
                directory=test_dir,
                batch_size=self.config.model.BATCH_SIZE,
                image_size=(self.config.model.IMG_SIZE, self.config.model.IMG_SIZE),
                label_mode=self.config.model.LABEL_MODE,
                shuffle=False,
                class_names=self.config.model.CLASS_NAMES,
                color_mode='rgb'
            )
            
            logger.info(f"Testing data loaded successfully with {len(test_data)} batches.")
            log_remark(f"Testing data loaded successfully with {len(test_data)} batches.")


            val_data = image_dataset_from_directory(
                directory=val_dir,
                batch_size=self.config.model.BATCH_SIZE,
                image_size=(self.config.model.IMG_SIZE, self.config.model.IMG_SIZE),
                label_mode=self.config.model.LABEL_MODE,
                class_names=self.config.model.CLASS_NAMES,
                shuffle=False,
                color_mode='rgb'
            )
            
            # Log datasets as artifacts to WandB
            wandb.log({"train_data": len(train_data), "source": test_dir})
            wandb.log({"test_data":len(test_data),"source": test_dir})
            logger.info("Dataset information logged to W&B.")



            return train_data, test_data, val_data
        except Exception as e:
            logger.error(f"Error while loading datasets: {e}", exc_info=True)
            log_remark(f"Error while loading datasets: {e}")
            raise
        

    def augment_data(self, dataset: tf.data.Dataset, is_train: bool) -> tf.data.Dataset:
        """
        Augment our dataset

        Args:
            dataset: The dataset we want to augment
            is_train (bool): Boolean variable for whether or not we are augmenting our train dataset
        
        Returns:
            dataset: The augmented dataset
        """

        # dictionary to check against augmentation classes (expand upon this as we add more augmentations)
        AUGMENTATION_CLASSES = {
            'RandomRotation': RandomRotation,
            'RandomFlip': RandomFlip,
            'RandomContrast': RandomContrast
        }
        
        transform_list = []
        transform_config = self.config['transforms']

        # assemble transforms
        for augment in transform_config:
            augment_name = augment.get('name')

            try:
                augment_class = AUGMENTATION_CLASSES[augment_name]
                params = augment['params']
                transform_list.append(augment_class(**params))
            except KeyError:
                raise ValueError(f'Unknown transform type: {augment_name}. Allowed types are {list(AUGMENTATION_CLASSES.keys())}')
            except TypeError as e:
                raise ValueError(f'Error configuring {augment_name}: {e}')   

        # create Sequential transform
        transform = Sequential(transform_list)

        # define augment function
        augment_func = lambda image, label: (transform(image, training = True), label)
        
        # apply augment function
        dataset = (
            dataset
            .map(augment_func, num_parallel_calls = tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE)
        )

        return dataset
