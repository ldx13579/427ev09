import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from typing import Dict, List, Optional, Tuple
from .autoencoder import StackedAutoencoder


class Trainer:
    def __init__(
        self,
        model: StackedAutoencoder,
        epochs: int = 100,
        batch_size: int = 32,
        patience: int = 10,
        min_delta: float = 1e-4,
        reduce_lr_factor: float = 0.5,
        reduce_lr_patience: int = 5,
        checkpoint_path: Optional[str] = None
    ):
        self.model = model
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.min_delta = min_delta
        self.reduce_lr_factor = reduce_lr_factor
        self.reduce_lr_patience = reduce_lr_patience
        self.checkpoint_path = checkpoint_path
        
        self.history = None
        self.callbacks = self._build_callbacks()

    def _build_callbacks(self) -> List:
        callbacks = []
        
        early_stopping = EarlyStopping(
            monitor='val_loss',
            min_delta=self.min_delta,
            patience=self.patience,
            verbose=1,
            mode='min',
            restore_best_weights=True
        )
        callbacks.append(early_stopping)
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=self.reduce_lr_factor,
            patience=self.reduce_lr_patience,
            min_lr=1e-7,
            verbose=1,
            mode='min'
        )
        callbacks.append(reduce_lr)
        
        if self.checkpoint_path:
            checkpoint = ModelCheckpoint(
                filepath=self.checkpoint_path,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=True,
                mode='min',
                verbose=1
            )
            callbacks.append(checkpoint)
        
        return callbacks

    def train(
        self,
        x_train: np.ndarray,
        x_val: np.ndarray,
        verbose: int = 1
    ) -> Dict:
        print(f"Starting training with {x_train.shape[0]} samples...")
        print(f"Validation samples: {x_val.shape[0]}")
        print(f"Epochs: {self.epochs}, Batch size: {self.batch_size}")
        print("-" * 50)
        
        self.history = self.model.train(
            x_train=x_train,
            x_val=x_val,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=verbose,
            callbacks=self.callbacks
        )
        
        return self.history.history

    def evaluate(self, x_test: np.ndarray) -> Dict:
        print("Evaluating model on test data...")
        
        reconstructions = self.model.reconstruct(x_test)
        
        mse = np.mean(np.square(x_test - reconstructions), axis=1)
        mae = np.mean(np.abs(x_test - reconstructions), axis=1)
        
        metrics = {
            'mean_mse': np.mean(mse),
            'std_mse': np.std(mse),
            'mean_mae': np.mean(mae),
            'std_mae': np.std(mae),
            'min_mse': np.min(mse),
            'max_mse': np.max(mse),
            'reconstructions': reconstructions,
            'mse_per_sample': mse,
            'mae_per_sample': mae
        }
        
        print(f"Mean MSE: {metrics['mean_mse']:.6f}")
        print(f"Std MSE: {metrics['std_mse']:.6f}")
        print(f"Mean MAE: {metrics['mean_mae']:.6f}")
        print(f"Std MAE: {metrics['std_mae']:.6f}")
        
        return metrics

    def plot_training_history(self, save_path: Optional[str] = None):
        if self.history is None:
            raise ValueError("No training history available. Train the model first.")
        
        plt.figure(figsize=(12, 6))
        plt.plot(self.history.history['loss'], label='Training Loss', color='blue')
        plt.plot(self.history.history['val_loss'], label='Validation Loss', color='orange')
        plt.title('Model Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to: {save_path}")
        
        plt.show()

    def plot_reconstructions(
        self,
        original: np.ndarray,
        reconstructed: np.ndarray,
        num_samples: int = 5,
        feature_indices: Optional[List[int]] = None,
        save_path: Optional[str] = None
    ):
        if original.ndim == 3:
            original = original.reshape(original.shape[0], -1)
            reconstructed = reconstructed.reshape(reconstructed.shape[0], -1)
        
        num_samples = min(num_samples, original.shape[0])
        
        if feature_indices is None:
            feature_indices = list(range(min(5, original.shape[1])))
        
        fig, axes = plt.subplots(num_samples, len(feature_indices), figsize=(15, 3*num_samples))
        fig.suptitle('Original vs Reconstructed Data', fontsize=16)
        
        if num_samples == 1:
            axes = np.array([axes])
        if len(feature_indices) == 1:
            axes = axes.reshape(-1, 1)
        
        for i in range(num_samples):
            for j, feat_idx in enumerate(feature_indices):
                ax = axes[i, j]
                ax.plot(original[i], label='Original', alpha=0.7, color='blue')
                ax.plot(reconstructed[i], label='Reconstructed', alpha=0.7, color='red')
                ax.set_title(f'Sample {i+1}, Feature {feat_idx}')
                ax.set_xlabel('Time Step')
                ax.set_ylabel('Value')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Reconstruction plot saved to: {save_path}")
        
        plt.show()
