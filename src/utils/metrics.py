import numpy as np
from sklearn.metrics import (
    classification_report, accuracy_score, 
    roc_auc_score, confusion_matrix, roc_curve , auc
)
import matplotlib.pyplot as plt
import seaborn as sns
import wandb
import tensorflow as tf
import logging
from src.models.logger import log_remark

logger = logging.getLogger("pipeline_logger")


def evaluate_model_performance(config, pred_labels, test_data):
    """
    Evaluate model performance with various metrics

    Args:
        pred_labels: Predicted labels obtained from model testing
        test_data: Our testing dataset
    
    Returns:
        results: tuple containing model results
            - accuracy score
            - roc auc score
            - classification report
            - confusion matrix
    """
    if config.model.LABEL_MODE == "categorical":
            
        try:
            logger.info("Starting evaluation...")
            log_remark("Starting evaluation...")
            
            # Reset test dataset
            test_data = test_data.repeat(1)
            
            # Extract true labels more carefully
            true_labels = []
            batch_count = 0
            
            # Count total batches
            total_batches = tf.data.experimental.cardinality(test_data).numpy()
            logger.info(f"Total batches in test dataset: {total_batches}")
            log_remark(f"Total batches in test dataset: {total_batches}")

            # Get true labels
            for images, labels in test_data:
                true_labels.extend(labels.numpy())
                batch_count += 1
            true_labels = np.array(true_labels)
            
            logger.info(f"Processed {batch_count} batches")
            logger.info(f"True labels shape: {true_labels.shape}")
            logger.info(f"Predictions shape: {pred_labels.shape}")
            log_remark(f"Processed {batch_count} batches")
            log_remark(f"True labels shape: {true_labels.shape}")
            log_remark(f"Predictions shape: {pred_labels.shape}")

            # Convert to class indices
            pred_classes = np.argmax(pred_labels, axis=1)
            true_classes = np.argmax(true_labels, axis=1)
            
            # Calculate metrics
            accuracy = accuracy_score(true_classes, pred_classes)
            clf_report = classification_report(true_classes, pred_classes,zero_division=0)
            conf_matrix = confusion_matrix(true_classes, pred_classes)
            
            try:
                roc_auc = roc_auc_score(true_labels, pred_labels, multi_class='ovr', average='macro')
                
                # Plot ROC curve
                n_classes = true_labels.shape[1]
                fpr = dict()
                tpr = dict()
                roc_auc_dict = dict()

                plt.figure(figsize=(10, 8))
                
                # Calculate ROC curve for each class
                for i in range(n_classes):
                    fpr[i], tpr[i], _ = roc_curve(true_labels[:, i], pred_labels[:, i])
                    roc_auc_dict[i] = auc(fpr[i], tpr[i])
                    plt.plot(fpr[i], tpr[i], lw=2,
                            label=f'ROC curve class {i} (AUC = {roc_auc_dict[i]:.2f})')

                plt.plot([0, 1], [0, 1], 'k--', lw=2)
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('ROC Curves')
                plt.legend(loc="lower right")
                roc_curve_plot = wandb.Image(plt)
                plt.close()
                
            except Exception as e:
                logger.warning(f"Could not calculate ROC AUC: {e}")
                log_remark(f"Could not calculate ROC AUC: {e}")
                roc_auc = None
                roc_curve_plot = None

            # Plot confusion matrix
            plt.figure(figsize=(10, 8))
            sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            conf_matrix_plot = wandb.Image(plt)
            plt.close()

            # Log metrics
            metrics_dict = {
                "metrics/test_accuracy": accuracy,
                "visualizations/confusion_matrix": conf_matrix_plot
            }
            
            if roc_auc is not None:
                metrics_dict["metrics/roc_auc"] = roc_auc
                metrics_dict["visualizations/roc_curve"] = roc_curve_plot
            wandb.log(metrics_dict)

            # Sample predictions logging
            try:
                # Reset test dataset for sampling
                test_data = test_data.repeat(1)
                
                samples = []
                sample_count = 0
                max_samples = 5
                
                # Get sample batch
                for images, labels in test_data:
                    if sample_count >= max_samples:
                        break
                        
                    batch_preds = pred_labels[sample_count * config.model.BATCH_SIZE:
                                            (sample_count + 1) * config.model.BATCH_SIZE]
                    
                    for img, label, pred in zip(images.numpy(), labels.numpy(), batch_preds):
                        pred_class = np.argmax(pred)
                        true_class = np.argmax(label)
                        confidence = float(pred[pred_class])
                        
                        samples.append([
                            wandb.Image(img),
                            int(true_class),
                            int(pred_class),
                            confidence
                        ])
                    
                    sample_count += 1
                
                if samples:
                    wandb.log({
                        "predictions/samples": wandb.Table(
                            columns=["Image", "True Label", "Predicted Label", "Confidence"],
                            data=samples
                        )
                    })
                    logger.info(f"Successfully logged {len(samples)} sample predictions")
                    log_remark(f"Successfully logged {len(samples)} sample predictions")

            except Exception as e:
                logger.error(f"Error in sample predictions: {str(e)}", exc_info=True)
                logger.debug(f"pred_labels shape: {pred_labels.shape}")
                log_remark(f"Error in sample predictions: {str(e)}")
                log_remark(f"pred_labels shape: {pred_labels.shape}")
            
            # Print results
            print("\nEvaluation Results:")
            print(f"Test Accuracy: {accuracy:.4f}")
            if roc_auc is not None:
                print(f"ROC AUC Score: {roc_auc:.4f}")
            # print("\nClassification Report:")
            # print(clf_report_str)

            return accuracy, roc_auc, clf_report, conf_matrix
            
        except Exception as e:
            logger.error(f"Error during evaluation: {str(e)}", exc_info=True)
            log_remark(f"Error during evaluation: {str(e)}")
            raise   
    else:
        logger.info("Evaluating binary model performance...")
        log_remark("Evaluating binary model performance...")
        # extract true labels
        true_labels = []
        for _, labels in test_data:
            true_labels.extend(labels.numpy())
        true_labels = np.array(true_labels)

        # create binary categorical labels
        bin_labels = (pred_labels > 0.5).astype(int).ravel()

        accuracy = accuracy_score(true_labels, bin_labels)
        roc_auc = roc_auc_score(true_labels, bin_labels)
        clf_report = classification_report(true_labels, bin_labels, output_dict=True,zero_division=0 )
        clf_report_str = classification_report(true_labels, bin_labels,zero_division=0 )
        conf_matrix = confusion_matrix(true_labels, bin_labels)
            
        plt.figure(figsize=(10, 8))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        conf_matrix_plot = wandb.Image(plt)
        plt.close()

        # Create ROC curve
        fpr, tpr, _ = roc_curve(true_labels, pred_labels.ravel())
        plt.figure(figsize=(8, 8))
        plt.plot(fpr, tpr)
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        roc_plot = wandb.Image(plt)
        plt.close()

        clf_report_data = []
        for key in clf_report.keys():
            try:
                int_key = int(float(key))
                class_name = test_data.class_names[int_key]
                clf_report_data.append([class_name, clf_report[key]['precision'], clf_report[key]['recall'], clf_report[key]['f1-score'], clf_report[key]['support']])
            except ValueError:
                if key != 'accuracy':
                    clf_report_data.append([key, clf_report[key]['precision'], clf_report[key]['recall'], clf_report[key]['f1-score'], clf_report[key]['support']])
                
            # Log everything to wandb
        wandb.log({
            "metrics/test_accuracy": accuracy,
            "metrics/roc_auc": roc_auc,
            "visualizations/confusion_matrix": conf_matrix_plot,
            "visualizations/roc_curve": roc_plot,
            "metrics/confusion_matrix": conf_matrix.tolist(),
            "metrics/fpr": fpr.tolist(),
            "metrics/tpr": tpr.tolist(),
            "metrics/classification_report": wandb.Table(
                columns=['class', 'precision', 'recall', 'f1-score', 'support'],
                data=clf_report_data
            )
        })
        # Log sample predictions
        try:
            samples = []
            for (images, labels), preds in zip(list(test_data.take(5)), pred_labels[:5]):
                for img, label, pred in zip(images.numpy(), labels.numpy(), preds):
                    samples.append([
                        wandb.Image(img),
                        float(label),
                        float(pred[0]) if isinstance(pred, np.ndarray) else float(pred)
                    ])
            if samples:
                wandb.log({
                    "predictions/samples": wandb.Table(
                        columns=["Image", "True Label", "Predicted Probability"],
                        data=samples
                    )
                })
        except Exception as e:
            print(f"Warning: Could not log sample predictions: {e}")
        wandb.finish()
        return accuracy, roc_auc, clf_report, conf_matrix
