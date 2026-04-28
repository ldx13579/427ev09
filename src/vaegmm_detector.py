import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import warnings

from .vae import VariationalAutoencoder
from .gmm_clusterer import GMMClusterer


class VAEGMMAnomalyDetector:
    def __init__(
        self,
        vae: VariationalAutoencoder,
        gmm: Optional[GMMClusterer] = None,
        n_gmm_components: int = 5,
        distance_type: str = 'mahalanobis',
        scoring_method: str = 'combined',
        reconstruction_weight: float = 0.5,
        latent_weight: float = 0.5,
        kl_weight: float = 0.0,
        threshold_method: str = 'percentile',
        threshold_percentile: float = 99.0,
        std_multiplier: float = 3.0
    ):
        self.vae = vae
        self.gmm = gmm if gmm else GMMClusterer(n_components=n_gmm_components)
        self.n_gmm_components = n_gmm_components
        self.distance_type = distance_type
        self.scoring_method = scoring_method
        self.reconstruction_weight = reconstruction_weight
        self.latent_weight = latent_weight
        self.kl_weight = kl_weight
        self.threshold_method = threshold_method
        self.threshold_percentile = threshold_percentile
        self.std_multiplier = std_multiplier
        
        self.threshold = None
        self.normal_scores = None
        self.normal_mean = None
        self.normal_std = None
        self.is_fitted = False
        self.gmm_fitted = False

    def fit_gmm(
        self,
        X: np.ndarray,
        use_latent_mean: bool = True,
        find_optimal_components: bool = False,
        min_components: int = 2,
        max_components: int = 10
    ) -> Dict:
        if X is None or len(X) == 0:
            raise ValueError("Input data X is empty or None.")
        
        print("Extracting latent representations from VAE...")
        
        if use_latent_mean:
            z_mean, z_log_var, z = self.vae.encode(X, return_distribution_params=True)
            latent_data = z_mean
        else:
            z = self.vae.encode(X, return_distribution_params=False)
            latent_data = z
        
        print(f"Latent data shape: {latent_data.shape}")
        
        if find_optimal_components:
            print(f"Finding optimal number of components (range: {min_components}-{max_components})...")
            optimal_results = self.gmm.find_optimal_components(
                latent_data,
                min_components=min_components,
                max_components=max_components,
                criterion='bic'
            )
            best_n = optimal_results['best_n']
            print(f"Optimal number of components: {best_n}")
            
            self.gmm = GMMClusterer(
                n_components=best_n,
                covariance_type=self.gmm.covariance_type,
                max_iter=self.gmm.max_iter,
                n_init=self.gmm.n_init,
                random_state=self.gmm.random_state
            )
        
        print("Fitting GMM on latent space...")
        self.gmm.fit(latent_data)
        self.gmm_fitted = True
        
        cluster_stats = self.gmm.get_cluster_statistics(latent_data)
        
        print(f"GMM fitted with {cluster_stats['n_components']} components")
        print(f"Cluster sizes: {cluster_stats.get('cluster_sizes', 'N/A')}")
        
        return {
            'latent_data': latent_data,
            'cluster_stats': cluster_stats
        }

    def compute_anomaly_score(
        self,
        X: np.ndarray,
        return_components: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict]]:
        if X is None or len(X) == 0:
            raise ValueError("Input data X is empty or None.")
        
        n_samples = len(X)
        
        reconstruction_error = self.vae.compute_reconstruction_error(X, error_type='mse')
        
        latent_stats = self.vae.compute_latent_statistics(X)
        z_mean = latent_stats['z_mean']
        z = latent_stats['z']
        kl_divergence = latent_stats['kl_divergence']
        
        latent_distance = np.zeros(n_samples)
        
        if self.gmm_fitted:
            if self.distance_type == 'mahalanobis':
                latent_distance = self.gmm.compute_mahalanobis_distance(z_mean)
            elif self.distance_type == 'euclidean':
                latent_distance = self.gmm.compute_euclidean_distance(z_mean)
            else:
                latent_distance = self.gmm.compute_mahalanobis_distance(z_mean)
        
        if self.scoring_method == 'reconstruction':
            anomaly_score = reconstruction_error
        elif self.scoring_method == 'latent':
            anomaly_score = latent_distance
        elif self.scoring_method == 'kl_divergence':
            anomaly_score = kl_divergence
        elif self.scoring_method == 'combined':
            recon_norm = (reconstruction_error - np.min(reconstruction_error)) / (np.max(reconstruction_error) - np.min(reconstruction_error) + 1e-8)
            
            if np.max(latent_distance) > 0:
                latent_norm = (latent_distance - np.min(latent_distance)) / (np.max(latent_distance) - np.min(latent_distance) + 1e-8)
            else:
                latent_norm = latent_distance
            
            kl_max = np.max(kl_divergence)
            if kl_max > 0:
                kl_norm = kl_divergence / kl_max
            else:
                kl_norm = np.zeros_like(kl_divergence)
            
            total_weight = self.reconstruction_weight + self.latent_weight + self.kl_weight
            
            anomaly_score = (
                self.reconstruction_weight * recon_norm +
                self.latent_weight * latent_norm +
                self.kl_weight * kl_norm
            ) / total_weight if total_weight > 0 else recon_norm
        else:
            anomaly_score = reconstruction_error
        
        if return_components:
            components = {
                'reconstruction_error': reconstruction_error,
                'latent_distance': latent_distance,
                'kl_divergence': kl_divergence,
                'z_mean': z_mean,
                'z': z
            }
            return anomaly_score, components
        
        return anomaly_score

    def fit(
        self,
        X_normal: np.ndarray,
        fit_vae: bool = False,
        X_val: Optional[np.ndarray] = None,
        vae_epochs: int = 100,
        vae_batch_size: int = 32,
        use_latent_mean: bool = True,
        find_optimal_components: bool = False,
        min_components: int = 2,
        max_components: int = 10,
        vae_callbacks: List = None
    ) -> Dict:
        if X_normal is None or len(X_normal) == 0:
            raise ValueError("Normal training data is empty or None.")
        
        print("=" * 60)
        print("Fitting VAE-GMM Anomaly Detector")
        print("=" * 60)
        
        fit_info = {}
        
        if fit_vae:
            print("\n1. Training VAE...")
            if X_val is None:
                from sklearn.model_selection import train_test_split
                X_train, X_val = train_test_split(X_normal, test_size=0.2, random_state=42)
            else:
                X_train = X_normal
            
            history = self.vae.train(
                x_train=X_train,
                x_val=X_val,
                epochs=vae_epochs,
                batch_size=vae_batch_size,
                callbacks=vae_callbacks
            )
            fit_info['vae_history'] = history.history
            print("VAE training completed.")
        
        print("\n2. Fitting GMM on latent space...")
        gmm_info = self.fit_gmm(
            X=X_normal,
            use_latent_mean=use_latent_mean,
            find_optimal_components=find_optimal_components,
            min_components=min_components,
            max_components=max_components
        )
        fit_info['gmm_info'] = gmm_info
        
        print("\n3. Computing anomaly scores on normal data...")
        self.normal_scores, normal_components = self.compute_anomaly_score(
            X_normal, 
            return_components=True
        )
        
        self.normal_mean = np.mean(self.normal_scores)
        self.normal_std = np.std(self.normal_scores)
        
        print(f"Normal score stats:")
        print(f"  Mean: {self.normal_mean:.6f}")
        print(f"  Std: {self.normal_std:.6f}")
        print(f"  Min: {np.min(self.normal_scores):.6f}")
        print(f"  Max: {np.max(self.normal_scores):.6f}")
        
        print("\n4. Setting anomaly threshold...")
        self._calculate_threshold()
        
        self.is_fitted = True
        
        print(f"\nThreshold set to: {self.threshold:.6f} (method: {self.threshold_method})")
        print("\n" + "=" * 60)
        
        fit_info['normal_scores'] = self.normal_scores
        fit_info['normal_components'] = normal_components
        fit_info['threshold'] = self.threshold
        
        return fit_info

    def _calculate_threshold(self):
        if self.normal_scores is None or len(self.normal_scores) == 0:
            warnings.warn("Normal scores are empty. Using default threshold of 1.0")
            self.threshold = 1.0
            return
        
        if self.threshold_method == 'percentile':
            self.threshold = np.percentile(self.normal_scores, self.threshold_percentile)
        elif self.threshold_method == 'mean_std':
            self.threshold = self.normal_mean + self.std_multiplier * self.normal_std
        elif self.threshold_method == 'max':
            self.threshold = np.max(self.normal_scores)
        elif self.threshold_method == 'iqr':
            q1 = np.percentile(self.normal_scores, 25)
            q3 = np.percentile(self.normal_scores, 75)
            iqr = q3 - q1
            self.threshold = q3 + 1.5 * iqr
        else:
            self.threshold = np.percentile(self.normal_scores, 99.0)

    def predict(
        self,
        X: np.ndarray,
        return_scores: bool = False,
        return_components: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict]]:
        if not self.is_fitted:
            raise RuntimeError("Detector has not been fitted yet. Call fit() first.")
        
        if X is None or len(X) == 0:
            raise ValueError("Input data X is empty or None.")
        
        if return_components:
            scores, components = self.compute_anomaly_score(X, return_components=True)
        else:
            scores = self.compute_anomaly_score(X, return_components=False)
            components = None
        
        predictions = (scores > self.threshold).astype(int)
        
        if return_components and components is not None:
            return predictions, scores, components
        elif return_scores:
            return predictions, scores
        return predictions

    def evaluate(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        return_details: bool = False
    ) -> Dict:
        if not self.is_fitted:
            raise RuntimeError("Detector has not been fitted yet. Call fit() first.")
        
        predictions, scores, components = self.predict(X, return_scores=True, return_components=True)
        
        y_true = y_true.astype(int)
        predictions = predictions.astype(int)
        
        tp = np.sum((y_true == 1) & (predictions == 1))
        fp = np.sum((y_true == 0) & (predictions == 1))
        tn = np.sum((y_true == 0) & (predictions == 0))
        fn = np.sum((y_true == 1) & (predictions == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        
        normal_scores = scores[y_true == 0]
        anomaly_scores = scores[y_true == 1]
        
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
        }
        
        if return_details:
            metrics['scores'] = scores
            metrics['predictions'] = predictions
            metrics['components'] = components
        
        print("=" * 50)
        print("VAE-GMM Anomaly Detection Evaluation")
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

    def update_threshold(
        self,
        new_method: Optional[str] = None,
        new_percentile: Optional[float] = None,
        new_std_multiplier: Optional[float] = None
    ):
        if new_method:
            self.threshold_method = new_method
        
        if new_percentile:
            self.threshold_percentile = new_percentile
        
        if new_std_multiplier:
            self.std_multiplier = new_std_multiplier
        
        if self.normal_scores is not None and len(self.normal_scores) > 0:
            self._calculate_threshold()
            print(f"Threshold updated to: {self.threshold:.6f} (method: {self.threshold_method})")
        else:
            print("Warning: Normal scores not available. Call fit() first.")

    def get_latent_representation(
        self,
        X: np.ndarray,
        use_latent_mean: bool = True
    ) -> np.ndarray:
        if use_latent_mean:
            z_mean, _, _ = self.vae.encode(X, return_distribution_params=True)
            return z_mean
        else:
            return self.vae.encode(X, return_distribution_params=False)

    def get_cluster_assignments(
        self,
        X: np.ndarray,
        use_latent_mean: bool = True
    ) -> np.ndarray:
        if not self.gmm_fitted:
            raise RuntimeError("GMM has not been fitted yet. Call fit() first.")
        
        latent_data = self.get_latent_representation(X, use_latent_mean=use_latent_mean)
        return self.gmm.predict(latent_data)

    def online_update(
        self,
        X_new_normal: np.ndarray,
        learning_rate: float = 0.1,
        update_threshold: bool = True,
        threshold_learning_rate: float = 0.01,
        use_latent_mean: bool = True,
        finetune_encoder: bool = True,
        encoder_learning_rate: float = 1e-4,
        encoder_batch_size: int = 32,
        encoder_epochs_per_batch: int = 1,
        freeze_decoder: bool = True,
        shuffle_batches: bool = False
    ) -> Dict:
        if not self.is_fitted:
            raise RuntimeError("Detector has not been fitted yet. Call fit() first.")
        
        if X_new_normal is None or len(X_new_normal) == 0:
            return {
                'status': 'no_data',
                'message': 'No new normal data provided for update'
            }
        
        print("=" * 65)
        print("Performing Online Update with Full Batch Processing")
        print("=" * 65)
        
        update_info = {}
        n_samples = len(X_new_normal)
        
        print(f"\n1. Processing ALL {n_samples} new normal samples (no truncation)...")
        
        if finetune_encoder:
            print(f"\n2. Finetuning VAE encoder on ALL {n_samples} samples...")
            print(f"   Batch size: {encoder_batch_size}, Learning rate: {encoder_learning_rate}")
            print(f"   Freeze decoder: {freeze_decoder}, Epochs per batch: {encoder_epochs_per_batch}")
            
            n_batches = (n_samples + encoder_batch_size - 1) // encoder_batch_size
            print(f"   Total batches: {n_batches}")
            
            finetune_result = self.vae.finetune_batches(
                x_data=X_new_normal,
                batch_size=encoder_batch_size,
                learning_rate=encoder_learning_rate,
                freeze_decoder=freeze_decoder,
                epochs_per_batch=encoder_epochs_per_batch,
                shuffle=shuffle_batches,
                verbose=1
            )
            
            update_info['encoder_finetune'] = finetune_result
            print(f"   Encoder finetuning completed. Mean loss: {finetune_result.get('mean_loss', 'N/A')}")
        
        print(f"\n3. Computing latent representations from UPDATED encoder...")
        latent_new = self.get_latent_representation(
            X_new_normal, 
            use_latent_mean=use_latent_mean
        )
        
        print(f"\n4. Updating GMM cluster centers on ALL {n_samples} latent samples...")
        print(f"   Learning rate: {learning_rate}")
        
        n_batches_gmm = (n_samples + encoder_batch_size - 1) // encoder_batch_size
        indices = np.arange(n_samples)
        if shuffle_batches:
            np.random.shuffle(indices)
        
        all_cluster_updates = []
        total_samples_processed = 0
        
        for batch_idx in range(n_batches_gmm):
            start = batch_idx * encoder_batch_size
            end = min(start + encoder_batch_size, n_samples)
            batch_indices = indices[start:end]
            
            batch_latent = latent_new[batch_indices]
            
            gmm_update_info = self.gmm.update_centers_online(
                batch_latent,
                learning_rate=learning_rate,
                assign_to_nearest=True
            )
            
            all_cluster_updates.append(gmm_update_info)
            total_samples_processed += len(batch_latent)
        
        update_info['gmm_updates'] = all_cluster_updates
        update_info['total_samples_processed'] = total_samples_processed
        
        print(f"   GMM updates completed. Total samples processed: {total_samples_processed}")
        
        cluster_stats = {}
        for k in range(self.gmm.n_components):
            cluster_stats[k] = {
                'mean': self.gmm.means_[k].copy(),
                'weight': self.gmm.weights_[k]
            }
        update_info['final_cluster_centers'] = cluster_stats
        
        if update_threshold:
            print(f"\n5. Updating anomaly threshold using ALL {n_samples} samples...")
            print(f"   Threshold learning rate: {threshold_learning_rate}")
            
            new_scores = self.compute_anomaly_score(X_new_normal)
            
            new_mean = np.mean(new_scores)
            new_std = np.std(new_scores)
            new_percentile = np.percentile(new_scores, self.threshold_percentile)
            
            old_mean = self.normal_mean
            old_std = self.normal_std
            old_threshold = self.threshold
            
            if self.normal_mean is not None and self.normal_std is not None:
                self.normal_mean = (1 - threshold_learning_rate) * self.normal_mean + threshold_learning_rate * new_mean
                self.normal_std = (1 - threshold_learning_rate) * self.normal_std + threshold_learning_rate * new_std
            else:
                self.normal_mean = new_mean
                self.normal_std = new_std
            
            if self.threshold_method == 'mean_std':
                self.threshold = self.normal_mean + self.std_multiplier * self.normal_std
            elif self.threshold_method == 'percentile':
                if self.threshold is not None:
                    self.threshold = (1 - threshold_learning_rate) * self.threshold + threshold_learning_rate * new_percentile
                else:
                    self.threshold = new_percentile
            
            update_info['threshold_update'] = {
                'old_mean': old_mean,
                'new_mean': new_mean,
                'updated_mean': self.normal_mean,
                'old_std': old_std,
                'new_std': new_std,
                'updated_std': self.normal_std,
                'old_threshold': old_threshold,
                'new_threshold': self.threshold,
                'new_percentile_value': new_percentile
            }
            
            print(f"   Threshold updated from {old_threshold if old_threshold else 'N/A':.6f} to {self.threshold:.6f}")
        
        update_info['status'] = 'success'
        update_info['n_samples_used'] = n_samples
        update_info['encoder_finetuned'] = finetune_encoder
        
        print("\n" + "=" * 65)
        print("Online Update Completed Summary")
        print("=" * 65)
        print(f"  ✓ Total samples processed: {n_samples} (NO TRUNCATION)")
        print(f"  ✓ Encoder finetuned: {finetune_encoder}")
        print(f"  ✓ GMM centers updated: Yes")
        print(f"  ✓ Threshold updated: {update_threshold}")
        
        return update_info

    def get_cluster_info(self) -> Dict:
        if not self.gmm_fitted:
            return {'status': 'gmm_not_fitted'}
        
        return {
            'n_components': self.gmm.n_components,
            'means': self.gmm.means_.copy() if self.gmm.means_ is not None else None,
            'weights': self.gmm.weights_.copy() if self.gmm.weights_ is not None else None,
            'covariance_type': self.gmm.covariance_type
        }

    def reset(self):
        self.threshold = None
        self.normal_scores = None
        self.normal_mean = None
        self.normal_std = None
        self.is_fitted = False
        self.gmm_fitted = False
