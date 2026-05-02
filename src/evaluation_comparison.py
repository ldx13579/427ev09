import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import matplotlib.pyplot as plt
import warnings

from .vae import VariationalAutoencoder
from .autoencoder import StackedAutoencoder
from .vaegmm_detector import VAEGMMAnomalyDetector
from .anomaly_detector import AnomalyDetector
from .gmm_clusterer import GMMClusterer
from .data_preprocessing import DataPreprocessor


@dataclass
class EvaluationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    false_negative_rate: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    
    @classmethod
    def from_predictions(cls, y_true: np.ndarray, y_pred: np.ndarray) -> 'EvaluationMetrics':
        y_true = y_true.astype(int)
        y_pred = y_pred.astype(int)
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        
        return cls(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            false_positive_rate=fpr,
            false_negative_rate=fnr,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn
        )
    
    def to_dict(self) -> Dict:
        return {
            'accuracy': self.accuracy,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score,
            'false_positive_rate': self.false_positive_rate,
            'false_negative_rate': self.false_negative_rate,
            'true_positives': self.true_positives,
            'false_positives': self.false_positives,
            'true_negatives': self.true_negatives,
            'false_negatives': self.false_negatives
        }


class ModelComparisonEvaluator:
    def __init__(
        self,
        random_state: int = 42
    ):
        self.random_state = random_state
        np.random.seed(random_state)
        
        self.models = {}
        self.results = {}
        self.phase_results = {}

    def register_model(
        self,
        name: str,
        model: Any,
        model_type: str = 'vaegmm'
    ):
        self.models[name] = {
            'model': model,
            'type': model_type,
            'is_fitted': False
        }

    def fit_models(
        self,
        X_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        vae_epochs: int = 50,
        vae_batch_size: int = 64,
        fit_vae: bool = True,
        use_latent_mean: bool = True,
        find_optimal_components: bool = False
    ):
        for name, model_info in self.models.items():
            print(f"\n{'='*60}")
            print(f"Fitting model: {name}")
            print(f"{'='*60}")
            
            model = model_info['model']
            model_type = model_info['type']
            
            try:
                if model_type == 'vaegmm':
                    model.fit(
                        X_normal=X_train,
                        fit_vae=fit_vae,
                        X_val=X_val,
                        vae_epochs=vae_epochs,
                        vae_batch_size=vae_batch_size,
                        use_latent_mean=use_latent_mean,
                        find_optimal_components=find_optimal_components
                    )
                elif model_type == 'traditional_ae':
                    if hasattr(model, 'train') and X_val is not None:
                        model.train(X_train, X_val, epochs=vae_epochs, batch_size=vae_batch_size)
                    
                    if hasattr(model, 'fit'):
                        model.fit(X_train)
                elif model_type == 'anomaly_detector':
                    if hasattr(model, 'fit'):
                        model.fit(X_train)
                
                model_info['is_fitted'] = True
                print(f"✓ Model '{name}' fitted successfully")
                
            except Exception as e:
                print(f"✗ Error fitting model '{name}': {e}")
                import traceback
                traceback.print_exc()

    def evaluate_model(
        self,
        name: str,
        X: np.ndarray,
        y_true: np.ndarray
    ) -> Optional[EvaluationMetrics]:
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
            if model_type in ['vaegmm', 'traditional_ae']:
                y_pred = model.predict(X)
            elif model_type == 'anomaly_detector':
                y_pred = model.predict(X)
            else:
                warnings.warn(f"Unknown model type: {model_type}")
                return None
            
            return EvaluationMetrics.from_predictions(y_true, y_pred)
            
        except Exception as e:
            warnings.warn(f"Error evaluating model '{name}': {e}")
            return None

    def evaluate_all_models(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        phase_name: Optional[str] = None
    ) -> Dict[str, EvaluationMetrics]:
        results = {}
        
        for name in self.models.keys():
            metrics = self.evaluate_model(name, X, y_true)
            if metrics is not None:
                results[name] = metrics
                
                if phase_name:
                    if phase_name not in self.phase_results:
                        self.phase_results[phase_name] = {}
                    self.phase_results[phase_name][name] = metrics
        
        return results

    def run_concept_drift_evaluation(
        self,
        drift_data: Dict,
        X_initial_train: np.ndarray,
        batch_size: int = 100,
        learning_rate: float = 0.1,
        update_interval: int = 5,
        vae_epochs: int = 50
    ) -> Dict:
        data = drift_data['data']
        labels = drift_data['labels']
        phase_boundaries = drift_data['phase_boundaries']
        
        print("\n" + "="*70)
        print("Running Concept Drift Evaluation")
        print("="*70)
        
        self.results['initial_fit'] = {
            'phase': 'Initial',
            'models': {}
        }
        
        from sklearn.model_selection import train_test_split
        X_train, X_val = train_test_split(X_initial_train, test_size=0.2, random_state=self.random_state)
        
        self.fit_models(
            X_train=X_train,
            X_val=X_val,
            vae_epochs=vae_epochs
        )
        
        all_results = []
        sample_indices = []
        current_sample = 0
        
        for phase_info in phase_boundaries:
            if phase_info['type'] == 'transition':
                continue
            
            phase_name = phase_info['name']
            start = phase_info['start_sample']
            end = phase_info['end_sample']
            
            X_phase = data[start:end]
            y_phase = labels[start:end]
            
            print(f"\nEvaluating phase: {phase_name}")
            print(f"  Samples: {len(X_phase)}, Anomalies: {np.sum(y_phase)}")
            
            phase_results = self.evaluate_all_models(X_phase, y_phase, phase_name)
            
            for name, metrics in phase_results.items():
                all_results.append({
                    'phase': phase_name,
                    'model': name,
                    'f1_score': metrics.f1_score,
                    'precision': metrics.precision,
                    'recall': metrics.recall,
                    'accuracy': metrics.accuracy
                })
            
            normal_mask = y_phase == 0
            X_normal_phase = X_phase[normal_mask]
            
            if len(X_normal_phase) > 0:
                for name, model_info in self.models.items():
                    if model_info['type'] == 'vaegmm' and model_info['is_fitted']:
                        try:
                            batches = np.array_split(X_normal_phase, max(1, len(X_normal_phase) // batch_size))
                            
                            for i, batch in enumerate(batches):
                                if len(batch) > 0 and (i + 1) % update_interval == 0:
                                    model_info['model'].online_update(
                                        batch,
                                        learning_rate=learning_rate,
                                        update_threshold=True
                                    )
                        except Exception as e:
                            warnings.warn(f"Error during online update for model '{name}': {e}")
            
            current_sample = end
        
        self.results['phase_comparison'] = all_results
        
        return self.results

    def get_comparison_summary(self) -> Dict:
        summary = {
            'models': list(self.models.keys()),
            'phase_results': {},
            'overall_comparison': {}
        }
        
        for phase_name, model_results in self.phase_results.items():
            summary['phase_results'][phase_name] = {}
            for model_name, metrics in model_results.items():
                summary['phase_results'][phase_name][model_name] = metrics.to_dict()
        
        for model_name in self.models.keys():
            model_phase_results = []
            for phase_name, model_results in self.phase_results.items():
                if model_name in model_results:
                    model_phase_results.append(model_results[model_name].f1_score)
            
            if model_phase_results:
                summary['overall_comparison'][model_name] = {
                    'mean_f1': np.mean(model_phase_results),
                    'std_f1': np.std(model_phase_results),
                    'min_f1': np.min(model_phase_results),
                    'max_f1': np.max(model_phase_results),
                    'phase_f1s': model_phase_results
                }
        
        return summary

    def plot_f1_comparison(
        self,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (14, 8)
    ):
        if not self.phase_results:
            print("No phase results available for plotting")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        phases = list(self.phase_results.keys())
        models = list(self.models.keys())
        
        f1_data = {model: [] for model in models}
        precision_data = {model: [] for model in models}
        recall_data = {model: [] for model in models}
        
        for phase in phases:
            for model in models:
                if phase in self.phase_results and model in self.phase_results[phase]:
                    metrics = self.phase_results[phase][model]
                    f1_data[model].append(metrics.f1_score)
                    precision_data[model].append(metrics.precision)
                    recall_data[model].append(metrics.recall)
                else:
                    f1_data[model].append(np.nan)
                    precision_data[model].append(np.nan)
                    recall_data[model].append(np.nan)
        
        ax1 = axes[0, 0]
        x = np.arange(len(phases))
        width = 0.8 / len(models)
        
        for i, model in enumerate(models):
            ax1.bar(x + i * width, f1_data[model], width, label=model, alpha=0.7)
        
        ax1.set_xlabel('Phase')
        ax1.set_ylabel('F1-Score')
        ax1.set_title('F1-Score Comparison Across Phases')
        ax1.set_xticks(x + width * (len(models) - 1) / 2)
        ax1.set_xticklabels(phases, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1.05])
        
        ax2 = axes[0, 1]
        for model in models:
            ax2.plot(phases, f1_data[model], 'o-', label=model, linewidth=2, markersize=8)
        
        ax2.set_xlabel('Phase')
        ax2.set_ylabel('F1-Score')
        ax2.set_title('F1-Score Trend During Concept Drift')
        ax2.set_xticklabels(phases, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1.05])
        
        ax3 = axes[1, 0]
        x_models = np.arange(len(models))
        mean_f1s = [np.nanmean(f1_data[model]) for model in models]
        std_f1s = [np.nanstd(f1_data[model]) for model in models]
        
        ax3.barh(x_models, mean_f1s, xerr=std_f1s, alpha=0.7, capsize=5)
        ax3.set_yticks(x_models)
        ax3.set_yticklabels(models)
        ax3.set_xlabel('Mean F1-Score (±Std)')
        ax3.set_title('Overall Model Performance')
        ax3.grid(True, alpha=0.3, axis='x')
        ax3.set_xlim([0, 1.05])
        
        ax4 = axes[1, 1]
        
        x_vals = np.arange(len(phases))
        bar_width = 0.25
        
        for i, model in enumerate(models[:3]):
            ax4.bar(x_vals + i * bar_width, precision_data[model], bar_width, 
                    label=f'{model} (Precision)', alpha=0.5, hatch='/')
            ax4.bar(x_vals + i * bar_width, recall_data[model], bar_width,
                    bottom=precision_data[model], label=f'{model} (Recall)', alpha=0.5, hatch='\\')
        
        ax4.set_xlabel('Phase')
        ax4.set_ylabel('Score')
        ax4.set_title('Precision vs Recall Comparison')
        ax4.set_xticks(x_vals + bar_width)
        ax4.set_xticklabels(phases, rotation=45, ha='right')
        ax4.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim([0, 2.1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to: {save_path}")
        
        plt.show()

    def print_comparison_report(self):
        summary = self.get_comparison_summary()
        
        print("\n" + "="*70)
        print("MODEL COMPARISON REPORT")
        print("="*70)
        
        print("\n1. Phase-wise F1-Score Comparison:")
        print("-"*50)
        
        if summary['phase_results']:
            phases = list(summary['phase_results'].keys())
            models = list(summary['overall_comparison'].keys())
            
            header = "Phase".ljust(20)
            for model in models:
                header += f"{model[:15]:<15}"
            print(header)
            print("-"*50)
            
            for phase in phases:
                row = phase.ljust(20)
                for model in models:
                    if phase in summary['phase_results'] and model in summary['phase_results'][phase]:
                        f1 = summary['phase_results'][phase][model]['f1_score']
                        row += f"{f1:.4f}".ljust(15)
                    else:
                        row += "N/A".ljust(15)
                print(row)
        
        print("\n2. Overall Performance Summary:")
        print("-"*50)
        
        if summary['overall_comparison']:
            print(f"{'Model':<25} {'Mean F1':<12} {'Std F1':<12} {'Min F1':<12} {'Max F1':<12}")
            print("-"*75)
            
            for model, stats in summary['overall_comparison'].items():
                print(f"{model:<25} {stats['mean_f1']:.4f}".ljust(37) +
                      f" {stats['std_f1']:.4f}".ljust(12) +
                      f" {stats['min_f1']:.4f}".ljust(12) +
                      f" {stats['max_f1']:.4f}".ljust(12))
        
        print("\n" + "="*70)


def create_comparison_models(
    input_dim: int,
    latent_dim: int = 8,
    encoding_layers: List[int] = None,
    n_gmm_components: int = 5,
    random_state: int = 42
) -> ModelComparisonEvaluator:
    if encoding_layers is None:
        encoding_layers = [64, 32, 16]
    
    evaluator = ModelComparisonEvaluator(random_state=random_state)
    
    vae = VariationalAutoencoder(
        input_dim=input_dim,
        latent_dim=latent_dim,
        encoding_layers=encoding_layers,
        dropout_rate=0.1,
        learning_rate=0.001
    )
    
    vaegmm_detector = VAEGMMAnomalyDetector(
        vae=vae,
        n_gmm_components=n_gmm_components,
        distance_type='mahalanobis',
        scoring_method='combined',
        reconstruction_weight=0.5,
        latent_weight=0.5,
        threshold_method='percentile',
        threshold_percentile=99.0
    )
    
    evaluator.register_model(
        name='VAE-GMM (with Online Learning)',
        model=vaegmm_detector,
        model_type='vaegmm'
    )
    
    vae2 = VariationalAutoencoder(
        input_dim=input_dim,
        latent_dim=latent_dim,
        encoding_layers=encoding_layers,
        dropout_rate=0.1,
        learning_rate=0.001
    )
    
    vaegmm_no_update = VAEGMMAnomalyDetector(
        vae=vae2,
        n_gmm_components=n_gmm_components,
        distance_type='mahalanobis',
        scoring_method='combined',
        reconstruction_weight=0.5,
        latent_weight=0.5,
        threshold_method='percentile',
        threshold_percentile=99.0
    )
    
    evaluator.register_model(
        name='VAE-GMM (No Update)',
        model=vaegmm_no_update,
        model_type='vaegmm'
    )
    
    traditional_ae = StackedAutoencoder(
        input_dim=input_dim,
        encoding_layers=encoding_layers + [latent_dim],
        dropout_rate=0.1,
        learning_rate=0.001
    )
    
    traditional_detector = AnomalyDetector(
        model=traditional_ae,
        threshold_method='mean_3std',
        std_multiplier=3.0
    )
    
    evaluator.register_model(
        name='Traditional AE (Reconstruction Only)',
        model=traditional_detector,
        model_type='anomaly_detector'
    )
    
    return evaluator
