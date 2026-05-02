import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import warnings
from dataclasses import dataclass

from .gvae_anomaly_detector import GVAEAnomalyDetector
from .vaegmm_detector import VAEGMMAnomalyDetector
from .anomaly_detector import AnomalyDetector
from .graph_builder import GraphBuilder, build_sensor_graph


@dataclass
class PhaseMetrics:
    phase_name: str
    f1_score: float
    precision: float
    recall: float
    false_positive_rate: float
    false_negative_rate: float
    accuracy: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    threshold: float


class GVAEEvaluator:
    def __init__(
        self,
        n_nodes: int,
        node_feature_dim: int,
        latent_dim: int,
        encoder_hidden_dims: List[int],
        random_state: int = 42
    ):
        self.n_nodes = n_nodes
        self.node_feature_dim = node_feature_dim
        self.latent_dim = latent_dim
        self.encoder_hidden_dims = encoder_hidden_dims
        self.random_state = random_state
        
        np.random.seed(random_state)
        
        self.models = {}
        self.results = {}
        self.phase_metrics = {}

    def register_model(
        self,
        name: str,
        model_type: str = 'gvae',
        use_adversarial: bool = True,
        **kwargs
    ):
        if model_type == 'gvae':
            model = GVAEAnomalyDetector(
                n_nodes=self.n_nodes,
                node_feature_dim=self.node_feature_dim,
                latent_dim=self.latent_dim,
                encoder_hidden_dims=self.encoder_hidden_dims,
                use_adversarial=use_adversarial,
                **kwargs
            )
        elif model_type == 'vaegmm':
            from .vae import VariationalAutoencoder
            vae = VariationalAutoencoder(
                input_dim=self.node_feature_dim,
                latent_dim=self.latent_dim,
                encoding_layers=self.encoder_hidden_dims,
                **kwargs
            )
            model = VAEGMMAnomalyDetector(
                vae=vae,
                n_gmm_components=5,
                **kwargs
            )
        elif model_type == 'traditional':
            from .autoencoder import StackedAutoencoder
            ae = StackedAutoencoder(
                input_dim=self.node_feature_dim,
                encoding_layers=self.encoder_hidden_dims + [self.latent_dim],
                **kwargs
            )
            model = AnomalyDetector(
                model=ae,
                threshold_method='mean_3std',
                **kwargs
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.models[name] = {
            'model': model,
            'type': model_type,
            'is_fitted': False
        }
        
        return model

    def build_graph(
        self,
        X: np.ndarray,
        method: str = 'mutual_info',
        threshold: float = 0.1,
        k_neighbors: Optional[int] = None,
        physical_connections: Optional[Dict[Tuple[int, int], float]] = None
    ) -> np.ndarray:
        adjacency, weights = build_sensor_graph(
            X,
            method=method,
            threshold=threshold,
            k_neighbors=k_neighbors,
            physical_connections=physical_connections
        )
        return adjacency

    def fit_models(
        self,
        X_normal: np.ndarray,
        adjacency: Optional[np.ndarray] = None,
        physical_connections: Optional[Dict[Tuple[int, int], float]] = None,
        epochs: int = 100,
        batch_size: int = 32,
        n_discriminator_steps: int = 1,
        verbose: int = 1
    ) -> Dict:
        if adjacency is None:
            adjacency = self.build_graph(
                X_normal,
                physical_connections=physical_connections
            )
        
        fit_info = {}
        
        for name, model_info in self.models.items():
            print(f"\n{'='*60}")
            print(f"Fitting model: {name}")
            print(f"{'='*60}")
            
            model = model_info['model']
            model_type = model_info['type']
            
            try:
                if model_type == 'gvae':
                    history = model.fit(
                        X_normal=X_normal,
                        adj_normal=adjacency,
                        fit_model=True,
                        epochs=epochs,
                        batch_size=batch_size,
                        n_discriminator_steps=n_discriminator_steps,
                        verbose=verbose
                    )
                    fit_info[name] = history
                elif model_type == 'vaegmm':
                    from sklearn.model_selection import train_test_split
                    
                    X_flat = X_normal.reshape(X_normal.shape[0], -1)
                    X_train, X_val = train_test_split(X_flat, test_size=0.2, random_state=self.random_state)
                    
                    history = model.fit(
                        X_normal=X_train,
                        fit_vae=True,
                        X_val=X_val,
                        vae_epochs=epochs,
                        vae_batch_size=batch_size
                    )
                    fit_info[name] = history
                elif model_type == 'traditional':
                    X_flat = X_normal.reshape(X_normal.shape[0], -1)
                    
                    if hasattr(model, 'train'):
                        from sklearn.model_selection import train_test_split
                        X_train, X_val = train_test_split(X_flat, test_size=0.2, random_state=self.random_state)
                        model.train(X_train, X_val, epochs=epochs, batch_size=batch_size)
                    
                    if hasattr(model, 'fit'):
                        model.fit(X_flat)
                    
                    fit_info[name] = {'status': 'fitted'}
                
                model_info['is_fitted'] = True
                print(f"✓ Model '{name}' fitted successfully")
                
            except Exception as e:
                print(f"✗ Error fitting model '{name}': {e}")
                import traceback
                traceback.print_exc()
        
        return fit_info

    def evaluate_model(
        self,
        name: str,
        X: np.ndarray,
        y_true: np.ndarray,
        adjacency: Optional[np.ndarray] = None
    ) -> Optional[PhaseMetrics]:
        if name not in self.models:
            warnings.warn(f"Model '{name}' not registered")
            return None
        
        model_info = self.models[name]
        if not model_info['is_fitted']:
            warnings.warn(f"Model '{name}' not fitted")
            return None
        
        model = model_info['model']
        model_type = model_info['type']
        
        try:
            if model_type == 'gvae':
                metrics_dict = model.evaluate(X, y_true, adj=adjacency, return_details=False)
            elif model_type in ['vaegmm', 'traditional']:
                X_flat = X.reshape(X.shape[0], -1)
                metrics_dict = model.evaluate(X_flat, y_true, return_details=False)
            else:
                return None
            
            return PhaseMetrics(
                phase_name='',
                f1_score=metrics_dict['f1_score'],
                precision=metrics_dict['precision'],
                recall=metrics_dict['recall'],
                false_positive_rate=metrics_dict['false_positive_rate'],
                false_negative_rate=metrics_dict['false_negative_rate'],
                accuracy=metrics_dict['accuracy'],
                true_positives=metrics_dict['true_positives'],
                false_positives=metrics_dict['false_positives'],
                true_negatives=metrics_dict['true_negatives'],
                false_negatives=metrics_dict['false_negatives'],
                threshold=metrics_dict.get('threshold', 0.0)
            )
            
        except Exception as e:
            warnings.warn(f"Error evaluating model '{name}': {e}")
            return None

    def run_drift_evaluation(
        self,
        drift_data_dict: Dict,
        initial_train_data: np.ndarray,
        adjacency: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        verbose: int = 1
    ) -> Dict:
        print("\n" + "="*70)
        print("Running Sensor Drift Evaluation")
        print("="*70)
        
        if adjacency is None:
            adjacency = self.build_graph(initial_train_data)
        
        print(f"\n1. Fitting models on initial normal data...")
        self.fit_models(
            X_normal=initial_train_data,
            adjacency=adjacency,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        results = {}
        
        data_phases = drift_data_dict.get('phase_boundaries', [])
        all_data = drift_data_dict.get('data')
        all_labels = drift_data_dict.get('labels')
        
        if all_data is None or all_labels is None:
            raise ValueError("drift_data_dict must contain 'data' and 'labels'")
        
        print(f"\n2. Evaluating models across drift phases...")
        
        for phase_info in data_phases:
            if phase_info['type'] == 'transition':
                continue
            
            phase_name = phase_info['name']
            start = phase_info['start_sample']
            end = phase_info['end_sample']
            
            X_phase = all_data[start:end]
            y_phase = all_labels[start:end]
            
            n_anomalies = np.sum(y_phase)
            
            print(f"\n  Phase: {phase_name}")
            print(f"    Samples: {len(X_phase)}, Anomalies: {n_anomalies}")
            
            if n_anomalies == 0:
                print(f"    Skipping - no anomalies in this phase")
                continue
            
            phase_results = {}
            
            for name in self.models.keys():
                metrics = self.evaluate_model(name, X_phase, y_phase, adjacency)
                
                if metrics:
                    metrics.phase_name = phase_name
                    phase_results[name] = metrics
                    
                    print(f"    {name}: F1={metrics.f1_score:.4f}, "
                          f"FPR={metrics.false_positive_rate:.4f}")
                    
                    if phase_name not in self.phase_metrics:
                        self.phase_metrics[phase_name] = {}
                    self.phase_metrics[phase_name][name] = metrics
            
            results[phase_name] = phase_results
        
        self.results['drift_evaluation'] = results
        
        return results

    def get_comparison_summary(self) -> Dict:
        summary = {
            'models': list(self.models.keys()),
            'phases': list(self.phase_metrics.keys()),
            'phase_comparison': {},
            'overall_comparison': {}
        }
        
        for phase_name, model_results in self.phase_metrics.items():
            summary['phase_comparison'][phase_name] = {}
            for model_name, metrics in model_results.items():
                summary['phase_comparison'][phase_name][model_name] = {
                    'f1_score': metrics.f1_score,
                    'precision': metrics.precision,
                    'recall': metrics.recall,
                    'false_positive_rate': metrics.false_positive_rate,
                    'false_negative_rate': metrics.false_negative_rate
                }
        
        for model_name in self.models.keys():
            model_phase_results = []
            f1_scores = []
            fpr_scores = []
            
            for phase_name, model_results in self.phase_metrics.items():
                if model_name in model_results:
                    metrics = model_results[model_name]
                    f1_scores.append(metrics.f1_score)
                    fpr_scores.append(metrics.false_positive_rate)
                    model_phase_results.append({
                        'phase': phase_name,
                        'f1_score': metrics.f1_score,
                        'false_positive_rate': metrics.false_positive_rate
                    })
            
            if f1_scores:
                summary['overall_comparison'][model_name] = {
                    'mean_f1': np.mean(f1_scores),
                    'std_f1': np.std(f1_scores),
                    'min_f1': np.min(f1_scores),
                    'max_f1': np.max(f1_scores),
                    'mean_fpr': np.mean(fpr_scores),
                    'std_fpr': np.std(fpr_scores),
                    'phase_results': model_phase_results
                }
        
        return summary

    def print_comparison_report(self):
        summary = self.get_comparison_summary()
        
        print("\n" + "="*70)
        print("MODEL COMPARISON REPORT - Sensor Drift Scenario")
        print("="*70)
        
        print("\n1. Phase-wise F1-Score Comparison:")
        print("-"*70)
        
        if summary['phase_comparison']:
            phases = list(summary['phase_comparison'].keys())
            models = list(summary['overall_comparison'].keys())
            
            header = "Phase".ljust(25)
            for model in models:
                header += f"{model[:20]:<25}"
            print(header)
            print("-"*70)
            
            for phase in phases:
                row = phase.ljust(25)
                for model in models:
                    if phase in summary['phase_comparison'] and model in summary['phase_comparison'][phase]:
                        f1 = summary['phase_comparison'][phase][model]['f1_score']
                        fpr = summary['phase_comparison'][phase][model]['false_positive_rate']
                        row += f"F1:{f1:.3f} FPR:{fpr:.3f}".ljust(25)
                    else:
                        row += "N/A".ljust(25)
                print(row)
        
        print("\n2. Overall Performance Summary:")
        print("-"*70)
        
        if summary['overall_comparison']:
            print(f"{'Model':<30} {'Mean F1':<12} {'Std F1':<12} {'Mean FPR':<12} {'Min-Max F1':<20}")
            print("-"*90)
            
            for model, stats in summary['overall_comparison'].items():
                print(f"{model[:28]:<30} "
                      f"{stats['mean_f1']:.4f}".ljust(12) +
                      f"{stats['std_f1']:.4f}".ljust(12) +
                      f"{stats['mean_fpr']:.4f}".ljust(12) +
                      f"[{stats['min_f1']:.3f}-{stats['max_f1']:.3f}]".ljust(20))
        
        print("\n" + "="*70)


def create_default_evaluator(
    n_nodes: int = 10,
    node_feature_dim: int = 1,
    latent_dim: int = 16,
    encoder_hidden_dims: Optional[List[int]] = None,
    random_state: int = 42
) -> GVAEEvaluator:
    if encoder_hidden_dims is None:
        encoder_hidden_dims = [64, 32]
    
    evaluator = GVAEEvaluator(
        n_nodes=n_nodes,
        node_feature_dim=node_feature_dim,
        latent_dim=latent_dim,
        encoder_hidden_dims=encoder_hidden_dims,
        random_state=random_state
    )
    
    evaluator.register_model(
        name='GVAE (Graph + Adversarial)',
        model_type='gvae',
        use_adversarial=True,
        edge_method='mutual_info'
    )
    
    evaluator.register_model(
        name='GVAE (Graph Only)',
        model_type='gvae',
        use_adversarial=False,
        edge_method='mutual_info'
    )
    
    evaluator.register_model(
        name='VAE-GMM (No Graph)',
        model_type='vaegmm'
    )
    
    evaluator.register_model(
        name='Traditional AE',
        model_type='traditional'
    )
    
    return evaluator
