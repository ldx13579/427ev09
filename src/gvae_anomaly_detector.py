import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import warnings

from .gvae import GraphVariationalAutoencoder
from .adversarial_regularization import AdversarialGVAE
from .graph_builder import GraphBuilder, DynamicGraphBuilder


class GVAEAnomalyDetector:
    def __init__(
        self,
        n_nodes: int,
        node_feature_dim: int,
        latent_dim: int,
        encoder_hidden_dims: List[int],
        decoder_hidden_dims: Optional[List[int]] = None,
        use_adversarial: bool = True,
        edge_method: str = 'mutual_info',
        edge_threshold: float = 0.1,
        k_neighbors: Optional[int] = None,
        dynamic_graph: bool = True,
        graph_update_rate: float = 0.1,
        node_recon_weight: float = 0.4,
        graph_recon_weight: float = 0.3,
        kl_weight: float = 0.15,
        discriminator_weight: float = 0.15,
        threshold_method: str = 'percentile',
        threshold_percentile: float = 99.0,
        std_multiplier: float = 3.0
    ):
        self.n_nodes = n_nodes
        self.node_feature_dim = node_feature_dim
        self.latent_dim = latent_dim
        self.encoder_hidden_dims = encoder_hidden_dims
        self.decoder_hidden_dims = decoder_hidden_dims if decoder_hidden_dims else encoder_hidden_dims[::-1]
        self.use_adversarial = use_adversarial
        
        self.edge_method = edge_method
        self.edge_threshold = edge_threshold
        self.k_neighbors = k_neighbors
        self.dynamic_graph = dynamic_graph
        self.graph_update_rate = graph_update_rate
        
        self.node_recon_weight = node_recon_weight
        self.graph_recon_weight = graph_recon_weight
        self.kl_weight = kl_weight
        self.discriminator_weight = discriminator_weight
        
        self.threshold_method = threshold_method
        self.threshold_percentile = threshold_percentile
        self.std_multiplier = std_multiplier
        
        self.gvae_model = None
        self.graph_builder = None
        self.adjacency_matrix = None
        
        self.threshold = None
        self.normal_scores = None
        self.normal_mean = None
        self.normal_std = None
        self.is_fitted = False
        
        self.score_stats = {
            'sample_node_error': {'mean': 0.0, 'std': 1.0},
            'graph_recon_error': {'mean': 0.0, 'std': 1.0},
            'kl_divergence': {'mean': 0.0, 'std': 1.0},
            'discriminator_score': {'mean': 0.0, 'std': 1.0}
        }
        
        self._build_models()

    def _build_models(self):
        if self.use_adversarial:
            self.gvae_model = AdversarialGVAE(
                n_nodes=self.n_nodes,
                node_feature_dim=self.node_feature_dim,
                latent_dim=self.latent_dim,
                gvae_encoder_dims=self.encoder_hidden_dims,
                gvae_decoder_dims=self.decoder_hidden_dims,
                generator_hidden_dims=self.encoder_hidden_dims,
                discriminator_hidden_dims=self.encoder_hidden_dims,
                recon_weight=self.node_recon_weight,
                graph_recon_weight=self.graph_recon_weight,
                kl_weight=self.kl_weight
            )
        else:
            self.gvae_model = GraphVariationalAutoencoder(
                n_nodes=self.n_nodes,
                node_feature_dim=self.node_feature_dim,
                latent_dim=self.latent_dim,
                encoder_hidden_dims=self.encoder_hidden_dims,
                decoder_hidden_dims=self.decoder_hidden_dims,
                recon_weight=self.node_recon_weight,
                graph_recon_weight=self.graph_recon_weight,
                kl_weight=self.kl_weight
            )
        
        if self.dynamic_graph:
            self.graph_builder = DynamicGraphBuilder(
                n_nodes=self.n_nodes,
                edge_method=self.edge_method,
                threshold=self.edge_threshold,
                k_neighbors=self.k_neighbors,
                update_rate=self.graph_update_rate
            )
        else:
            self.graph_builder = GraphBuilder(
                n_nodes=self.n_nodes,
                edge_method=self.edge_method,
                threshold=self.edge_threshold,
                k_neighbors=self.k_neighbors
            )

    def build_graph(
        self,
        X: np.ndarray,
        physical_connections: Optional[Dict[Tuple[int, int], float]] = None,
        preserve_physical_connections: bool = True
    ) -> np.ndarray:
        if X.ndim == 3:
            X_reshaped = X.transpose(1, 0, 2).reshape(self.n_nodes, -1)
        else:
            X_reshaped = X.T
        
        if isinstance(self.graph_builder, DynamicGraphBuilder):
            if self.adjacency_matrix is not None:
                self.adjacency_matrix, _ = self.graph_builder.update_graph(
                    X_reshaped,
                    preserve_physical_connections=preserve_physical_connections
                )
            else:
                if hasattr(self.graph_builder, 'build_initial_graph'):
                    self.adjacency_matrix, _ = self.graph_builder.build_initial_graph(
                        X_reshaped,
                        physical_connections=physical_connections
                    )
                else:
                    self.adjacency_matrix = self.graph_builder.build_from_data(
                        X_reshaped,
                        physical_couplings=physical_connections
                    )
        else:
            self.adjacency_matrix = self.graph_builder.build_from_data(
                X_reshaped,
                physical_couplings=physical_connections
            )
        
        return self.adjacency_matrix

    def train(
        self,
        X_train: np.ndarray,
        adj_train: Optional[np.ndarray] = None,
        physical_connections: Optional[Dict[Tuple[int, int], float]] = None,
        X_val: Optional[np.ndarray] = None,
        adj_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        n_discriminator_steps: int = 1,
        verbose: int = 1
    ) -> Dict:
        if adj_train is None:
            adj_train = self.build_graph(X_train, physical_connections)
        
        if X_val is not None and adj_val is None:
            adj_val = self.build_graph(X_val, physical_connections)
        
        n_samples = X_train.shape[0]
        
        if adj_train.ndim == 2:
            adj_train_3d = np.tile(adj_train[np.newaxis, :, :], (n_samples, 1, 1))
        else:
            adj_train_3d = adj_train
        
        if X_val is not None:
            n_val = X_val.shape[0]
            if adj_val.ndim == 2:
                adj_val_3d = np.tile(adj_val[np.newaxis, :, :], (n_val, 1, 1))
            else:
                adj_val_3d = adj_val
        else:
            adj_val_3d = None
        
        if verbose >= 1:
            print(f"Training GVAE{' with Adversarial Regularization' if self.use_adversarial else ''}...")
            print(f"  X shape: {X_train.shape}")
            print(f"  Adjacency shape: {adj_train_3d.shape}")
            print(f"  Epochs: {epochs}, Batch size: {batch_size}")
        
        if self.use_adversarial:
            history = self.gvae_model.train(
                X_train=X_train,
                adj_train=adj_train_3d,
                epochs=epochs,
                batch_size=batch_size,
                n_discriminator_steps=n_discriminator_steps,
                verbose=verbose
            )
        else:
            history = self.gvae_model.train(
                X_train=X_train,
                adj_train=adj_train_3d,
                X_val=X_val,
                adj_val=adj_val_3d,
                epochs=epochs,
                batch_size=batch_size,
                verbose=verbose
            )
        
        return history

    def fit(
        self,
        X_normal: np.ndarray,
        adj_normal: Optional[np.ndarray] = None,
        physical_connections: Optional[Dict[Tuple[int, int], float]] = None,
        fit_model: bool = True,
        epochs: int = 100,
        batch_size: int = 32,
        n_discriminator_steps: int = 1,
        verbose: int = 1
    ) -> Dict:
        print("=" * 60)
        print("Fitting GVAE Anomaly Detector")
        print("=" * 60)
        
        fit_info = {}
        
        if adj_normal is None:
            print("\n1. Building graph from data...")
            adj_normal = self.build_graph(X_normal, physical_connections)
            print(f"   Adjacency matrix shape: {adj_normal.shape}")
            print(f"   Number of edges: {int(np.sum(adj_normal) - np.trace(adj_normal)) // 2}")
        
        fit_info['adjacency_matrix'] = adj_normal.copy()
        
        if fit_model:
            print("\n2. Training GVAE model...")
            history = self.train(
                X_train=X_normal,
                adj_train=adj_normal,
                epochs=epochs,
                batch_size=batch_size,
                n_discriminator_steps=n_discriminator_steps,
                verbose=verbose
            )
            fit_info['training_history'] = history
        
        print("\n3. Computing anomaly scores on normal data...")
        self.normal_scores = self.compute_anomaly_score(
            X_normal, 
            adj_normal,
            return_individual=True
        )
        
        self.normal_mean = np.mean(self.normal_scores['combined_score'])
        self.normal_std = np.std(self.normal_scores['combined_score'])
        
        for score_key in ['sample_node_error', 'graph_recon_error', 'kl_divergence']:
            if score_key in self.normal_scores:
                self.score_stats[score_key]['mean'] = np.mean(self.normal_scores[score_key])
                self.score_stats[score_key]['std'] = np.std(self.normal_scores[score_key])
        
        if self.use_adversarial and 'discriminator_score' in self.normal_scores:
            self.score_stats['discriminator_score']['mean'] = np.mean(self.normal_scores['discriminator_score'])
            self.score_stats['discriminator_score']['std'] = np.std(self.normal_scores['discriminator_score'])
        
        print(f"\nNormal score statistics (before z-score):")
        print(f"  Combined score - Mean: {self.normal_mean:.6f}, Std: {self.normal_std:.6f}")
        print(f"  Node recon error - Mean: {self.score_stats['sample_node_error']['mean']:.6f}, Std: {self.score_stats['sample_node_error']['std']:.6f}")
        print(f"  Graph recon error - Mean: {self.score_stats['graph_recon_error']['mean']:.6f}, Std: {self.score_stats['graph_recon_error']['std']:.6f}")
        print(f"  KL divergence - Mean: {self.score_stats['kl_divergence']['mean']:.6f}, Std: {self.score_stats['kl_divergence']['std']:.6f}")
        if self.use_adversarial:
            print(f"  Discriminator score - Mean: {self.score_stats['discriminator_score']['mean']:.6f}, Std: {self.score_stats['discriminator_score']['std']:.6f}")
        
        print("\n4. Setting anomaly threshold...")
        self._calculate_threshold()
        print(f"   Threshold: {self.threshold:.6f} (method: {self.threshold_method})")
        
        self.is_fitted = True
        
        fit_info['normal_scores'] = self.normal_scores
        fit_info['threshold'] = self.threshold
        
        print("\n" + "=" * 60)
        print("Fitting Complete")
        print("=" * 60)
        
        return fit_info

    def _calculate_threshold(self):
        if self.normal_scores is None or len(self.normal_scores['combined_score']) == 0:
            warnings.warn("Normal scores are empty. Using default threshold of 1.0")
            self.threshold = 1.0
            return
        
        scores = self.normal_scores['combined_score']
        
        if self.threshold_method == 'percentile':
            self.threshold = np.percentile(scores, self.threshold_percentile)
        elif self.threshold_method == 'mean_std':
            self.threshold = self.normal_mean + self.std_multiplier * self.normal_std
        elif self.threshold_method == 'max':
            self.threshold = np.max(scores)
        elif self.threshold_method == 'iqr':
            q1 = np.percentile(scores, 25)
            q3 = np.percentile(scores, 75)
            iqr = q3 - q1
            self.threshold = q3 + 1.5 * iqr
        else:
            self.threshold = np.percentile(scores, 99.0)

    def compute_anomaly_score(
        self,
        X: np.ndarray,
        adj: Optional[np.ndarray] = None,
        return_individual: bool = False,
        use_zscore_normalization: bool = True
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        if adj is None:
            if self.adjacency_matrix is not None:
                adj = self.adjacency_matrix
            else:
                adj = self.build_graph(X)
        
        n_samples = X.shape[0]
        if adj.ndim == 2:
            adj_3d = np.tile(adj[np.newaxis, :, :], (n_samples, 1, 1))
        else:
            adj_3d = adj
        
        if self.use_adversarial:
            scores = self.gvae_model.compute_anomaly_score(X, adj_3d)
            
            if use_zscore_normalization and self.is_fitted:
                norm_node_error = self._zscore_normalize(
                    scores['sample_node_error'], 
                    self.score_stats['sample_node_error']['mean'],
                    self.score_stats['sample_node_error']['std']
                )
                norm_graph_error = self._zscore_normalize(
                    scores['graph_recon_error'],
                    self.score_stats['graph_recon_error']['mean'],
                    self.score_stats['graph_recon_error']['std']
                )
                norm_kl = self._zscore_normalize(
                    scores['kl_divergence'],
                    self.score_stats['kl_divergence']['mean'],
                    self.score_stats['kl_divergence']['std']
                )
                norm_discriminator = self._zscore_normalize(
                    scores['discriminator_score'],
                    self.score_stats['discriminator_score']['mean'],
                    self.score_stats['discriminator_score']['std']
                )
                
                combined_score = (
                    self.node_recon_weight * norm_node_error +
                    self.graph_recon_weight * norm_graph_error +
                    self.kl_weight * norm_kl +
                    self.discriminator_weight * norm_discriminator
                )
                
                scores['normalized_sample_node_error'] = norm_node_error
                scores['normalized_graph_recon_error'] = norm_graph_error
                scores['normalized_kl_divergence'] = norm_kl
                scores['normalized_discriminator_score'] = norm_discriminator
            else:
                combined_score = (
                    self.node_recon_weight * scores['sample_node_error'] +
                    self.graph_recon_weight * scores['graph_recon_error'] +
                    self.kl_weight * scores['kl_divergence'] +
                    self.discriminator_weight * scores['discriminator_score']
                )
        else:
            graph_scores = self.gvae_model.compute_graph_anomaly_score(X, adj_3d)
            
            if use_zscore_normalization and self.is_fitted:
                norm_node_error = self._zscore_normalize(
                    graph_scores['sample_node_error'],
                    self.score_stats['sample_node_error']['mean'],
                    self.score_stats['sample_node_error']['std']
                )
                norm_graph_error = self._zscore_normalize(
                    graph_scores['graph_recon_error'],
                    self.score_stats['graph_recon_error']['mean'],
                    self.score_stats['graph_recon_error']['std']
                )
                norm_kl = self._zscore_normalize(
                    graph_scores['kl_divergence'],
                    self.score_stats['kl_divergence']['mean'],
                    self.score_stats['kl_divergence']['std']
                )
                
                combined_score = (
                    self.node_recon_weight * norm_node_error +
                    self.graph_recon_weight * norm_graph_error +
                    self.kl_weight * norm_kl
                )
                
                graph_scores['normalized_sample_node_error'] = norm_node_error
                graph_scores['normalized_graph_recon_error'] = norm_graph_error
                graph_scores['normalized_kl_divergence'] = norm_kl
            else:
                combined_score = (
                    self.node_recon_weight * graph_scores['sample_node_error'] +
                    self.graph_recon_weight * graph_scores['graph_recon_error'] +
                    self.kl_weight * graph_scores['kl_divergence']
                )
            
            scores = {
                'combined_score': combined_score,
                **graph_scores
            }
        
        scores['combined_score'] = combined_score
        
        if return_individual:
            return scores
        return combined_score
    
    @staticmethod
    def _zscore_normalize(x: np.ndarray, mean: float, std: float, epsilon: float = 1e-10) -> np.ndarray:
        normalized = (x - mean) / (std + epsilon)
        return normalized
    
    @staticmethod
    def compute_stable_mahalanobis(
        X: np.ndarray,
        mean: np.ndarray,
        cov: np.ndarray,
        regularization: float = 1e-6
    ) -> np.ndarray:
        n_samples = X.shape[0]
        n_features = X.shape[1] if X.ndim > 1 else 1
        
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        if cov.ndim == 0:
            cov = np.array([[cov]])
        
        n_dim = cov.shape[0]
        
        if n_dim == 1 and cov.shape[0] == 1:
            inv_cov = 1.0 / (cov[0, 0] + regularization)
            diff = X - mean.reshape(1, -1)
            mahalanobis_sq = np.sum(diff ** 2 * inv_cov, axis=1)
            return np.sqrt(np.maximum(mahalanobis_sq, 0))
        
        cov_reg = cov + regularization * np.eye(n_dim)
        
        try:
            U, S, Vt = np.linalg.svd(cov_reg, full_matrices=True)
            
            eps = 1e-10
            S_inv = np.where(S > eps, 1.0 / S, 0.0)
            
            diff = X - mean.reshape(1, -1)
            diff_rotated = diff @ U
            
            mahalanobis_sq = np.sum(diff_rotated ** 2 * S_inv.reshape(1, -1), axis=1)
            
            return np.sqrt(np.maximum(mahalanobis_sq, 0))
        except Exception as e:
            warnings.warn(f"SVD failed, using fallback method: {e}")
            try:
                L = np.linalg.cholesky(cov_reg)
                inv_L = np.linalg.inv(L)
                inv_cov = inv_L.T @ inv_L
                
                diff = X - mean.reshape(1, -1)
                mahalanobis_sq = np.sum((diff @ inv_cov) * diff, axis=1)
                return np.sqrt(np.maximum(mahalanobis_sq, 0))
            except:
                inv_cov = np.eye(n_dim)
                diff = X - mean.reshape(1, -1)
                mahalanobis_sq = np.sum((diff @ inv_cov) * diff, axis=1)
                return np.sqrt(np.maximum(mahalanobis_sq, 0))
    
    @staticmethod
    def compute_regularized_covariance(
        X: np.ndarray,
        regularization: float = 1e-6,
        method: str = 'shrinkage'
    ) -> Tuple[np.ndarray, np.ndarray]:
        mean = np.mean(X, axis=0)
        n_samples = X.shape[0]
        
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        X_centered = X - mean.reshape(1, -1)
        
        if method == 'shrinkage':
            sample_cov = np.cov(X_centered, rowvar=False, bias=True)
            
            if sample_cov.ndim == 0:
                sample_cov = np.array([[sample_cov]])
            
            n_features = sample_cov.shape[0]
            
            if n_features > 1:
                variances = np.diag(sample_cov)
                avg_variance = np.mean(variances)
                
                target = avg_variance * np.eye(n_features)
                
                lambda_ = regularization
                if lambda_ is None or lambda_ <= 0:
                    if n_samples > 1:
                        lambda_ = min(1.0, n_features * (n_samples - 1) / (n_samples * n_samples))
                    else:
                        lambda_ = 0.5
                
                shrunk_cov = (1 - lambda_) * sample_cov + lambda_ * target
            else:
                shrunk_cov = sample_cov + regularization
            
            return mean, shrunk_cov
        
        elif method == 'diagonal':
            sample_cov = np.cov(X_centered, rowvar=False, bias=True)
            if sample_cov.ndim == 0:
                sample_cov = np.array([[sample_cov]])
            
            n_features = sample_cov.shape[0]
            reg_cov = sample_cov + regularization * np.eye(n_features)
            
            return mean, reg_cov
        
        else:
            sample_cov = np.cov(X_centered, rowvar=False, bias=True)
            if sample_cov.ndim == 0:
                sample_cov = np.array([[sample_cov]])
            
            return mean, sample_cov

    def predict(
        self,
        X: np.ndarray,
        adj: Optional[np.ndarray] = None,
        return_scores: bool = False,
        return_details: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict]]:
        if not self.is_fitted:
            raise RuntimeError("Detector not fitted. Call fit() first.")
        
        scores = self.compute_anomaly_score(X, adj, return_individual=True)
        combined_score = scores['combined_score']
        
        predictions = (combined_score > self.threshold).astype(int)
        
        if return_details:
            return predictions, combined_score, scores
        elif return_scores:
            return predictions, combined_score
        return predictions

    def evaluate(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        adj: Optional[np.ndarray] = None,
        return_details: bool = False
    ) -> Dict:
        predictions, scores, details = self.predict(X, adj, return_details=True)
        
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
        }
        
        if return_details:
            metrics['scores'] = details
            metrics['predictions'] = predictions
        
        print("=" * 50)
        print("GVAE Anomaly Detection Evaluation")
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

    def generate_hard_anomalies(
        self,
        X_real: np.ndarray,
        adj: Optional[np.ndarray] = None,
        n_samples: Optional[int] = None,
        validate_distance: bool = True,
        min_mahalanobis_threshold: float = 2.0,
        regularization: float = 1e-6,
        cov_method: str = 'shrinkage'
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.use_adversarial:
            raise RuntimeError("Hard anomaly generation requires adversarial training. Set use_adversarial=True.")
        
        if adj is None:
            if self.adjacency_matrix is not None:
                adj = self.adjacency_matrix
            else:
                adj = self.build_graph(X_real)
        
        X_anomaly, validity = self.gvae_model.generate_hard_anomalies(
            X_real, adj, n_samples, return_scores=True
        )
        
        if validate_distance:
            print("Validating anomaly separation using stable Mahalanobis distance...")
            
            if X_real.ndim == 3:
                X_real_reshaped = X_real.reshape(X_real.shape[0], -1)
                X_anomaly_reshaped = X_anomaly.reshape(X_anomaly.shape[0], -1)
            else:
                X_real_reshaped = X_real
                X_anomaly_reshaped = X_anomaly
            
            normal_mean, normal_cov = self.compute_regularized_covariance(
                X_real_reshaped,
                regularization=regularization,
                method=cov_method
            )
            
            print(f"  Using {cov_method} covariance regularization (lambda={regularization})")
            
            mahalanobis_distances = self.compute_stable_mahalanobis(
                X_anomaly_reshaped,
                normal_mean,
                normal_cov,
                regularization=regularization
            )
            
            valid_indices = np.where(mahalanobis_distances >= min_mahalanobis_threshold)[0]
            
            n_valid = len(valid_indices)
            n_total = len(X_anomaly)
            
            print(f"  Mahalanobis distance stats:")
            print(f"    Mean: {np.mean(mahalanobis_distances):.4f}, Std: {np.std(mahalanobis_distances):.4f}")
            print(f"    Min: {np.min(mahalanobis_distances):.4f}, Max: {np.max(mahalanobis_distances):.4f}")
            print(f"  {n_valid}/{n_total} anomalies passed validation (threshold: {min_mahalanobis_threshold})")
            
            if n_valid == 0:
                print("  Warning: No anomalies passed validation. Using all generated anomalies.")
                valid_indices = list(range(n_total))
            
            X_anomaly = X_anomaly[valid_indices]
            validity = validity[valid_indices]
        
        return X_anomaly, validity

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
        
        if self.normal_scores is not None and len(self.normal_scores['combined_score']) > 0:
            self._calculate_threshold()
            print(f"Threshold updated to: {self.threshold:.6f} (method: {self.threshold_method})")
        else:
            print("Warning: Normal scores not available. Call fit() first.")

    def get_cluster_info(self) -> Dict:
        return {
            'n_nodes': self.n_nodes,
            'adjacency_matrix': self.adjacency_matrix.copy() if self.adjacency_matrix is not None else None,
            'threshold': self.threshold,
            'is_fitted': self.is_fitted,
            'use_adversarial': self.use_adversarial
        }

    def save_weights(self, filepath: str):
        self.gvae_model.save_weights(filepath)

    def load_weights(self, filepath: str):
        self.gvae_model.load_weights(filepath)
