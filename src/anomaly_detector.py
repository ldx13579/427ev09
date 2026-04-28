import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union
from .autoencoder import StackedAutoencoder
from .train import Trainer


class AnomalyDetector:
    def __init__(
        self,
        model: StackedAutoencoder,
        threshold_method: str = 'mean_3std',
        custom_threshold: Optional[float] = None,
        percentile: float = 99.0,
        std_multiplier: float = 3.0
    ):
        self.model = model
        self.threshold_method = threshold_method
        self.custom_threshold = custom_threshold
        self.percentile = percentile
        self.std_multiplier = std_multiplier
        
        self.threshold = None
        self.normal_errors = None
        self.normal_mean = None
        self.normal_std = None

    def compute_reconstruction_error(
        self, 
        data: np.ndarray,
        error_type: str = 'mse',
        keep_original_dim: bool = False,
        per_timestep: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
        reconstructions = self.model.reconstruct(data)
        
        original_shape = data.shape
        
        if per_timestep and data.ndim == 3:
            squared_diff = np.square(data - reconstructions)
            abs_diff = np.abs(data - reconstructions)
            
            if error_type == 'mse':
                per_timestep_errors = np.mean(squared_diff, axis=2)
            elif error_type == 'mae':
                per_timestep_errors = np.mean(abs_diff, axis=2)
            elif error_type == 'rmse':
                per_timestep_errors = np.sqrt(np.mean(squared_diff, axis=2))
            else:
                raise ValueError(f"Unknown error type: {error_type}")
            
            aggregated_errors = np.mean(per_timestep_errors, axis=1)
            
            if keep_original_dim:
                return per_timestep_errors, aggregated_errors
            return aggregated_errors
        
        if data.ndim == 3:
            data_flat = data.reshape(data.shape[0], -1)
            reconstructions_flat = reconstructions.reshape(reconstructions.shape[0], -1)
        else:
            data_flat = data
            reconstructions_flat = reconstructions
        
        if error_type == 'mse':
            errors = np.mean(np.square(data_flat - reconstructions_flat), axis=1)
        elif error_type == 'mae':
            errors = np.mean(np.abs(data_flat - reconstructions_flat), axis=1)
        elif error_type == 'rmse':
            errors = np.sqrt(np.mean(np.square(data_flat - reconstructions_flat), axis=1))
        else:
            raise ValueError(f"Unknown error type: {error_type}")
        
        if keep_original_dim and data.ndim == 3:
            return data - reconstructions, errors
        
        return errors

    def fit(self, normal_data: np.ndarray, error_type: str = 'mse'):
        print("Fitting anomaly detector on normal data...")
        
        if normal_data is None or len(normal_data) == 0:
            print("Warning: Normal data is empty. Using default fallback values.")
            self.normal_errors = np.array([])
            self.normal_mean = 1.0
            self.normal_std = 0.5
            self.threshold = self.normal_mean + self.std_multiplier * self.normal_std
            print(f"Using fallback threshold: {self.threshold:.6f}")
            return self
        
        self.normal_errors = self.compute_reconstruction_error(normal_data, error_type)
        
        if self.normal_errors is None or len(self.normal_errors) == 0:
            print("Warning: Computed normal errors are empty. Using default fallback values.")
            self.normal_mean = 1.0
            self.normal_std = 0.5
            self.threshold = self.normal_mean + self.std_multiplier * self.normal_std
            print(f"Using fallback threshold: {self.threshold:.6f}")
            return self
        
        self.normal_mean = np.mean(self.normal_errors)
        self.normal_std = np.std(self.normal_errors)
        
        print(f"Normal data stats:")
        print(f"  Mean error: {self.normal_mean:.6f}")
        print(f"  Std error: {self.normal_std:.6f}")
        print(f"  Min error: {np.min(self.normal_errors):.6f}")
        print(f"  Max error: {np.max(self.normal_errors):.6f}")
        
        self._calculate_threshold()
        
        print(f"Threshold set to: {self.threshold:.6f} (method: {self.threshold_method})")
        
        return self

    def _calculate_threshold(self):
        if self.normal_errors is None or len(self.normal_errors) == 0:
            print("Warning: normal_errors is empty. Using fallback threshold.")
            self.normal_mean = 1.0 if self.normal_mean is None else self.normal_mean
            self.normal_std = 0.5 if self.normal_std is None else self.normal_std
            self.threshold = self.normal_mean + self.std_multiplier * self.normal_std
            return
        
        if self.threshold_method == 'mean_3std':
            self.threshold = self.normal_mean + self.std_multiplier * self.normal_std
        elif self.threshold_method == 'mean_2std':
            self.threshold = self.normal_mean + 2 * self.normal_std
        elif self.threshold_method == 'percentile':
            self.threshold = np.percentile(self.normal_errors, self.percentile)
        elif self.threshold_method == 'custom':
            if self.custom_threshold is None:
                raise ValueError("custom_threshold must be provided when using 'custom' method")
            self.threshold = self.custom_threshold
        elif self.threshold_method == 'adaptive':
            q1 = np.percentile(self.normal_errors, 25)
            q3 = np.percentile(self.normal_errors, 75)
            iqr = q3 - q1
            self.threshold = q3 + 1.5 * iqr
        else:
            raise ValueError(f"Unknown threshold method: {self.threshold_method}")

    def predict(
        self, 
        data: np.ndarray,
        error_type: str = 'mse',
        return_scores: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        if self.threshold is None:
            raise ValueError("Threshold not set. Call fit() first or set a custom threshold.")
        
        errors = self.compute_reconstruction_error(data, error_type)
        predictions = (errors > self.threshold).astype(int)
        
        if return_scores:
            return predictions, errors
        return predictions

    def evaluate(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        error_type: str = 'mse'
    ) -> Dict:
        predictions, scores = self.predict(data, error_type, return_scores=True)
        
        labels = labels.astype(int)
        predictions = predictions.astype(int)
        
        tp = np.sum((labels == 1) & (predictions == 1))
        fp = np.sum((labels == 0) & (predictions == 1))
        tn = np.sum((labels == 0) & (predictions == 0))
        fn = np.sum((labels == 1) & (predictions == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        
        normal_scores = scores[labels == 0]
        anomaly_scores = scores[labels == 1]
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'false_positive_rate': false_positive_rate,
            'false_negative_rate': false_negative_rate,
            'true_positives': tp,
            'false_positives': fp,
            'true_negatives': tn,
            'false_negatives': fn,
            'threshold': self.threshold,
            'normal_scores_mean': np.mean(normal_scores) if len(normal_scores) > 0 else 0,
            'normal_scores_std': np.std(normal_scores) if len(normal_scores) > 0 else 0,
            'anomaly_scores_mean': np.mean(anomaly_scores) if len(anomaly_scores) > 0 else 0,
            'anomaly_scores_std': np.std(anomaly_scores) if len(anomaly_scores) > 0 else 0,
            'scores': scores,
            'predictions': predictions
        }
        
        print("=" * 50)
        print("Anomaly Detection Evaluation Results")
        print("=" * 50)
        print(f"Threshold: {metrics['threshold']:.6f}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1_score']:.4f}")
        print(f"False Positive Rate: {metrics['false_positive_rate']:.4f}")
        print(f"False Negative Rate: {metrics['false_negative_rate']:.4f}")
        print("-" * 50)
        print(f"True Positives: {tp}")
        print(f"False Positives: {fp}")
        print(f"True Negatives: {tn}")
        print(f"False Negatives: {fn}")
        print("=" * 50)
        
        return metrics

    def plot_error_distribution(
        self,
        test_scores: Optional[np.ndarray] = None,
        test_labels: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
        bins: int = 50
    ):
        has_data = False
        
        if self.normal_errors is not None and len(self.normal_errors) > 0:
            has_data = True
        
        if test_scores is not None and len(test_scores) > 0:
            has_data = True
        
        if not has_data:
            print("Warning: No valid data available for plotting error distribution.")
            return
        
        plt.figure(figsize=(12, 8))
        
        if self.normal_errors is not None and len(self.normal_errors) > 0:
            sns.histplot(
                self.normal_errors, 
                bins=bins, 
                kde=True, 
                color='blue', 
                alpha=0.5, 
                label='Normal (Training)'
            )
        
        if test_scores is not None and test_labels is not None and len(test_scores) > 0:
            normal_mask = test_labels == 0
            anomaly_mask = test_labels == 1
            
            normal_test = test_scores[normal_mask]
            anomaly_test = test_scores[anomaly_mask]
            
            if len(normal_test) > 0:
                sns.histplot(
                    normal_test, 
                    bins=bins, 
                    kde=True, 
                    color='green', 
                    alpha=0.5, 
                    label='Normal (Test)'
                )
            
            if len(anomaly_test) > 0:
                sns.histplot(
                    anomaly_test, 
                    bins=bins, 
                    kde=True, 
                    color='red', 
                    alpha=0.5, 
                    label='Anomalies'
                )
        
        if self.threshold is not None:
            plt.axvline(
                x=self.threshold, 
                color='black', 
                linestyle='--', 
                linewidth=2,
                label=f'Threshold: {self.threshold:.4f}'
            )
        
        plt.title('Reconstruction Error Distribution', fontsize=16)
        plt.xlabel('Reconstruction Error', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        
        handles, labels = plt.gca().get_legend_handles_labels()
        if handles:
            plt.legend(handles=handles, labels=labels, fontsize=10)
        
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Error distribution plot saved to: {save_path}")
        
        plt.show()

    def plot_anomaly_scores(
        self,
        scores: np.ndarray,
        labels: Optional[np.ndarray] = None,
        save_path: Optional[str] = None
    ):
        if scores is None or len(scores) == 0:
            print("Warning: No valid scores available for plotting anomaly scores.")
            return
        
        plt.figure(figsize=(15, 6))
        
        plt.plot(scores, label='Reconstruction Error', color='blue', alpha=0.7)
        
        if self.threshold is not None:
            plt.axhline(
                y=self.threshold, 
                color='red', 
                linestyle='--', 
                linewidth=2,
                label=f'Threshold: {self.threshold:.4f}'
            )
        
        if labels is not None and len(labels) == len(scores):
            anomaly_indices = np.where(labels == 1)[0]
            if len(anomaly_indices) > 0:
                plt.scatter(
                    anomaly_indices, 
                    scores[anomaly_indices], 
                    color='red', 
                    s=50, 
                    zorder=5,
                    label='True Anomalies'
                )
        
        if self.threshold is not None:
            predicted_anomalies = np.where(scores > self.threshold)[0]
            if len(predicted_anomalies) > 0:
                plt.scatter(
                    predicted_anomalies, 
                    scores[predicted_anomalies], 
                    color='orange', 
                    s=30, 
                    marker='x',
                    zorder=4,
                    label='Predicted Anomalies'
                )
        
        plt.title('Anomaly Scores Over Time', fontsize=16)
        plt.xlabel('Sample Index', fontsize=12)
        plt.ylabel('Reconstruction Error', fontsize=12)
        
        handles, legend_labels = plt.gca().get_legend_handles_labels()
        if handles:
            plt.legend(handles=handles, labels=legend_labels, fontsize=10)
        
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Anomaly scores plot saved to: {save_path}")
        
        plt.show()

    def update_threshold(
        self,
        new_method: Optional[str] = None,
        new_std_multiplier: Optional[float] = None,
        new_percentile: Optional[float] = None,
        new_custom_threshold: Optional[float] = None
    ):
        if new_method:
            self.threshold_method = new_method
        
        if new_std_multiplier:
            self.std_multiplier = new_std_multiplier
        
        if new_percentile:
            self.percentile = new_percentile
        
        if new_custom_threshold is not None:
            self.custom_threshold = new_custom_threshold
        
        if self.normal_errors is not None:
            self._calculate_threshold()
            print(f"Threshold updated to: {self.threshold:.6f} (method: {self.threshold_method})")
        else:
            print("Warning: Normal errors not available. Call fit() first to update threshold automatically.")
