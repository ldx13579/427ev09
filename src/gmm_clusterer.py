import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from typing import Dict, List, Optional, Tuple, Union
import warnings


class GMMClusterer:
    def __init__(
        self,
        n_components: int = 5,
        covariance_type: str = 'full',
        max_iter: int = 200,
        n_init: int = 10,
        random_state: int = 42,
        reg_covar: float = 1e-6
    ):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state
        self.reg_covar = reg_covar
        
        self.gmm = None
        self.means_ = None
        self.covariances_ = None
        self.weights_ = None
        self.precisions_ = None
        self.precisions_cholesky_ = None
        
        self.is_fitted = False

    def fit(self, X: np.ndarray) -> 'GMMClusterer':
        if X is None or len(X) == 0:
            raise ValueError("Input data X is empty or None.")
        
        if len(X) < self.n_components:
            warnings.warn(
                f"Number of samples ({len(X)}) is less than number of components ({self.n_components}). "
                f"Reducing n_components to {len(X)}."
            )
            self.n_components = max(1, len(X))
        
        self.gmm = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            max_iter=self.max_iter,
            n_init=self.n_init,
            random_state=self.random_state,
            reg_covar=self.reg_covar
        )
        
        self.gmm.fit(X)
        
        self.means_ = self.gmm.means_
        self.covariances_ = self.gmm.covariances_
        self.weights_ = self.gmm.weights_
        self.precisions_ = self.gmm.precisions_
        self.precisions_cholesky_ = self.gmm.precisions_cholesky_
        
        self.is_fitted = True
        
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("GMMClusterer has not been fitted yet. Call fit() first.")
        
        return self.gmm.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("GMMClusterer has not been fitted yet. Call fit() first.")
        
        return self.gmm.predict_proba(X)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("GMMClusterer has not been fitted yet. Call fit() first.")
        
        return self.gmm.score_samples(X)

    def compute_mahalanobis_distance(
        self, 
        X: np.ndarray,
        per_component: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        if not self.is_fitted:
            raise RuntimeError("GMMClusterer has not been fitted yet. Call fit() first.")
        
        n_samples = X.shape[0]
        n_components = self.n_components
        
        distances = np.zeros((n_samples, n_components))
        
        for k in range(n_components):
            diff = X - self.means_[k]
            
            if self.covariance_type == 'full':
                try:
                    precision = self.precisions_[k]
                    distances[:, k] = np.sum(np.dot(diff, precision) * diff, axis=1)
                except:
                    cov = self.covariances_[k]
                    inv_cov = np.linalg.inv(cov + np.eye(cov.shape[0]) * self.reg_covar)
                    distances[:, k] = np.sum(np.dot(diff, inv_cov) * diff, axis=1)
            elif self.covariance_type == 'diag':
                inv_cov_diag = 1.0 / (self.covariances_[k] + self.reg_covar)
                distances[:, k] = np.sum(diff ** 2 * inv_cov_diag, axis=1)
            elif self.covariance_type == 'tied':
                try:
                    precision = self.precisions_
                    distances[:, k] = np.sum(np.dot(diff, precision) * diff, axis=1)
                except:
                    cov = self.covariances_
                    inv_cov = np.linalg.inv(cov + np.eye(cov.shape[0]) * self.reg_covar)
                    distances[:, k] = np.sum(np.dot(diff, inv_cov) * diff, axis=1)
            elif self.covariance_type == 'spherical':
                inv_cov = 1.0 / (self.covariances_[k] + self.reg_covar)
                distances[:, k] = np.sum(diff ** 2, axis=1) * inv_cov
        
        mahalanobis_distances = np.sqrt(np.maximum(distances, 0))
        
        min_mahalanobis = np.min(mahalanobis_distances, axis=1)
        best_components = np.argmin(mahalanobis_distances, axis=1)
        
        if per_component:
            return mahalanobis_distances, min_mahalanobis
        
        return min_mahalanobis

    def compute_euclidean_distance(
        self,
        X: np.ndarray,
        per_component: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        if not self.is_fitted:
            raise RuntimeError("GMMClusterer has not been fitted yet. Call fit() first.")
        
        n_samples = X.shape[0]
        n_components = self.n_components
        
        distances = np.zeros((n_samples, n_components))
        
        for k in range(n_components):
            diff = X - self.means_[k]
            distances[:, k] = np.sqrt(np.sum(diff ** 2, axis=1))
        
        min_distance = np.min(distances, axis=1)
        best_components = np.argmin(distances, axis=1)
        
        if per_component:
            return distances, min_distance
        
        return min_distance

    def get_cluster_statistics(self, X: np.ndarray = None) -> Dict:
        if not self.is_fitted:
            raise RuntimeError("GMMClusterer has not been fitted yet. Call fit() first.")
        
        stats = {
            'n_components': self.n_components,
            'means': self.means_.copy(),
            'weights': self.weights_.copy(),
            'covariances': self.covariances_.copy() if self.covariances_ is not None else None,
            'covariance_type': self.covariance_type
        }
        
        if X is not None:
            labels = self.predict(X)
            proba = self.predict_proba(X)
            
            cluster_sizes = [np.sum(labels == k) for k in range(self.n_components)]
            stats['cluster_sizes'] = cluster_sizes
            
            if len(X) > 1 and self.n_components > 1:
                try:
                    stats['silhouette_score'] = silhouette_score(X, labels)
                except:
                    stats['silhouette_score'] = None
                
                try:
                    stats['calinski_harabasz_score'] = calinski_harabasz_score(X, labels)
                except:
                    stats['calinski_harabasz_score'] = None
                
                try:
                    stats['davies_bouldin_score'] = davies_bouldin_score(X, labels)
                except:
                    stats['davies_bouldin_score'] = None
        
        return stats

    def update_centers_online(
        self,
        X_new: np.ndarray,
        learning_rate: float = 0.1,
        assign_to_nearest: bool = True
    ) -> Dict:
        if not self.is_fitted:
            raise RuntimeError("GMMClusterer has not been fitted yet. Call fit() first.")
        
        if X_new is None or len(X_new) == 0:
            return {'status': 'no_data', 'message': 'No new data provided'}
        
        n_new = len(X_new)
        
        if assign_to_nearest:
            proba = self.predict_proba(X_new)
            assignments = np.argmax(proba, axis=1)
        else:
            distances, _ = self.compute_mahalanobis_distance(X_new, per_component=True)
            assignments = np.argmin(distances, axis=1)
        
        update_info = {
            'n_new_samples': n_new,
            'assignments': assignments,
            'per_cluster_updates': {}
        }
        
        for k in range(self.n_components):
            cluster_mask = assignments == k
            n_cluster_new = np.sum(cluster_mask)
            
            if n_cluster_new > 0:
                cluster_new_data = X_new[cluster_mask]
                new_mean = np.mean(cluster_new_data, axis=0)
                
                old_mean = self.means_[k].copy()
                
                self.means_[k] = (1 - learning_rate) * self.means_[k] + learning_rate * new_mean
                
                if self.covariance_type == 'diag' or self.covariance_type == 'spherical':
                    if self.covariance_type == 'diag':
                        new_cov = np.var(cluster_new_data, axis=0)
                    else:
                        new_cov = np.var(cluster_new_data)
                    
                    if self.covariance_type == 'diag':
                        self.covariances_[k] = (1 - learning_rate) * self.covariances_[k] + learning_rate * new_cov
                    else:
                        self.covariances_[k] = (1 - learning_rate) * self.covariances_[k] + learning_rate * new_cov
                
                update_info['per_cluster_updates'][k] = {
                    'n_new': n_cluster_new,
                    'old_mean': old_mean,
                    'new_mean': new_mean,
                    'updated_mean': self.means_[k].copy()
                }
            else:
                update_info['per_cluster_updates'][k] = {
                    'n_new': 0,
                    'message': 'No new samples assigned to this cluster'
                }
        
        return update_info

    def find_optimal_components(
        self,
        X: np.ndarray,
        min_components: int = 1,
        max_components: int = 10,
        criterion: str = 'bic'
    ) -> Dict:
        if X is None or len(X) == 0:
            raise ValueError("Input data X is empty or None.")
        
        results = {
            'n_components': [],
            'bic': [],
            'aic': [],
            'silhouette': [],
            'best_n': None,
            'best_score': None
        }
        
        max_components = min(max_components, len(X) - 1)
        
        for n in range(min_components, max_components + 1):
            gmm = GaussianMixture(
                n_components=n,
                covariance_type=self.covariance_type,
                max_iter=self.max_iter,
                n_init=self.n_init,
                random_state=self.random_state
            )
            
            gmm.fit(X)
            
            results['n_components'].append(n)
            results['bic'].append(gmm.bic(X))
            results['aic'].append(gmm.aic(X))
            
            if n > 1 and len(X) > n:
                try:
                    labels = gmm.predict(X)
                    results['silhouette'].append(silhouette_score(X, labels))
                except:
                    results['silhouette'].append(None)
            else:
                results['silhouette'].append(None)
        
        if criterion == 'bic':
            best_idx = np.argmin(results['bic'])
        elif criterion == 'aic':
            best_idx = np.argmin(results['aic'])
        elif criterion == 'silhouette':
            valid_scores = [s for s in results['silhouette'] if s is not None]
            if valid_scores:
                best_score = max(valid_scores)
                best_idx = results['silhouette'].index(best_score)
            else:
                best_idx = 0
        else:
            best_idx = 0
        
        results['best_n'] = results['n_components'][best_idx]
        results['best_score'] = {
            'bic': results['bic'][best_idx],
            'aic': results['aic'][best_idx],
            'silhouette': results['silhouette'][best_idx]
        }
        
        return results
