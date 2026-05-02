import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Layer, Dense, Dropout, Input, LSTM, GRU, 
    Bidirectional, Concatenate, Lambda
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from typing import Dict, List, Optional, Tuple, Union
import warnings

from .graph_builder import GraphBuilder
from .gvae import GraphConvolution


class GraphAnomalyGenerator(Layer):
    def __init__(
        self,
        n_nodes: int,
        node_feature_dim: int,
        hidden_dims: List[int],
        noise_dim: int = 32,
        dropout_rate: float = 0.1,
        activation: str = 'leaky_relu',
        **kwargs
    ):
        super(GraphAnomalyGenerator, self).__init__(**kwargs)
        self.n_nodes = n_nodes
        self.node_feature_dim = node_feature_dim
        self.hidden_dims = hidden_dims
        self.noise_dim = noise_dim
        self.dropout_rate = dropout_rate
        self.activation = activation
        
        self.gcn_layers = []
        self.dropout_layers = []
        
        for i, units in enumerate(hidden_dims):
            self.gcn_layers.append(
                GraphConvolution(units=units, activation=activation)
            )
            if dropout_rate > 0 and i < len(hidden_dims) - 1:
                self.dropout_layers.append(Dropout(dropout_rate))
        
        self.output_gcn = GraphConvolution(units=node_feature_dim, activation='linear')
        self.noise_projection = Dense(node_feature_dim)

    def call(self, inputs):
        X_real, adj, noise = inputs
        
        noise_proj = self.noise_projection(noise)
        noise_expanded = tf.expand_dims(noise_proj, axis=1)
        noise_tiled = tf.tile(noise_expanded, [1, self.n_nodes, 1])
        
        h = X_real + noise_tiled
        
        for i, gcn in enumerate(self.gcn_layers):
            h = gcn([h, adj])
            if i < len(self.dropout_layers):
                h = self.dropout_layers[i](h)
        
        X_anomaly = self.output_gcn([h, adj])
        
        return X_anomaly


class GraphDiscriminator(Layer):
    def __init__(
        self,
        n_nodes: int,
        hidden_dims: List[int],
        dropout_rate: float = 0.1,
        activation: str = 'leaky_relu',
        **kwargs
    ):
        super(GraphDiscriminator, self).__init__(**kwargs)
        self.n_nodes = n_nodes
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.activation = activation
        
        self.gcn_layers = []
        self.dropout_layers = []
        
        for i, units in enumerate(hidden_dims):
            self.gcn_layers.append(
                GraphConvolution(units=units, activation=activation)
            )
            if dropout_rate > 0 and i < len(hidden_dims) - 1:
                self.dropout_layers.append(Dropout(dropout_rate))
        
        self.classifier = Dense(1, activation='sigmoid')

    def call(self, inputs):
        X, adj = inputs
        
        h = X
        for i, gcn in enumerate(self.gcn_layers):
            h = gcn([h, adj])
            if i < len(self.dropout_layers):
                h = self.dropout_layers[i](h)
        
        h_pooled = tf.reduce_mean(h, axis=1)
        
        validity = self.classifier(h_pooled)
        
        return validity, h


class AdversarialGVAE:
    def __init__(
        self,
        n_nodes: int,
        node_feature_dim: int,
        latent_dim: int,
        gvae_encoder_dims: List[int],
        gvae_decoder_dims: Optional[List[int]] = None,
        generator_hidden_dims: Optional[List[int]] = None,
        discriminator_hidden_dims: Optional[List[int]] = None,
        noise_dim: int = 32,
        dropout_rate: float = 0.1,
        learning_rate: float = 0.0002,
        kl_weight: float = 1.0,
        recon_weight: float = 1.0,
        graph_recon_weight: float = 0.5,
        adv_weight: float = 0.5,
        gp_weight: float = 10.0
    ):
        self.n_nodes = n_nodes
        self.node_feature_dim = node_feature_dim
        self.latent_dim = latent_dim
        self.gvae_encoder_dims = gvae_encoder_dims
        self.gvae_decoder_dims = gvae_decoder_dims if gvae_decoder_dims else gvae_encoder_dims[::-1]
        self.generator_hidden_dims = generator_hidden_dims if generator_hidden_dims else [64, 32]
        self.discriminator_hidden_dims = discriminator_hidden_dims if discriminator_hidden_dims else [64, 32]
        self.noise_dim = noise_dim
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.kl_weight = kl_weight
        self.recon_weight = recon_weight
        self.graph_recon_weight = graph_recon_weight
        self.adv_weight = adv_weight
        self.gp_weight = gp_weight
        
        self.generator = None
        self.discriminator = None
        self.gvae_model = None
        
        self._build_models()

    def _build_models(self):
        from .gvae import GraphEncoder, GraphDecoder, GraphReconstructionLayer, SamplingLayer
        
        X_input = Input(shape=(self.n_nodes, self.node_feature_dim), name='node_features')
        adj_input = Input(shape=(self.n_nodes, self.n_nodes), name='adjacency_matrix')
        noise_input = Input(shape=(self.noise_dim,), name='noise')
        
        self.encoder = GraphEncoder(
            hidden_dims=self.gvae_encoder_dims,
            latent_dim=self.latent_dim,
            dropout_rate=self.dropout_rate,
            activation='relu'
        )
        
        self.decoder = GraphDecoder(
            hidden_dims=self.gvae_decoder_dims,
            output_dim=self.node_feature_dim,
            dropout_rate=self.dropout_rate,
            activation='relu',
            output_activation='linear'
        )
        
        self.graph_decoder = GraphReconstructionLayer(activation='sigmoid')
        
        self.generator = GraphAnomalyGenerator(
            n_nodes=self.n_nodes,
            node_feature_dim=self.node_feature_dim,
            hidden_dims=self.generator_hidden_dims,
            noise_dim=self.noise_dim,
            dropout_rate=self.dropout_rate,
            activation='leaky_relu'
        )
        
        self.discriminator = GraphDiscriminator(
            n_nodes=self.n_nodes,
            hidden_dims=self.discriminator_hidden_dims,
            dropout_rate=self.dropout_rate,
            activation='leaky_relu'
        )
        
        z_mean, z_log_var, z = self.encoder([X_input, adj_input])
        X_recon = self.decoder([z, adj_input])
        adj_recon = self.graph_decoder(z)
        
        self.gvae_model = Model(
            inputs=[X_input, adj_input],
            outputs=[X_recon, adj_recon, z_mean, z_log_var, z]
        )
        
        X_fake = self.generator([X_input, adj_input, noise_input])
        
        self.generator_model = Model(
            inputs=[X_input, adj_input, noise_input],
            outputs=X_fake
        )
        
        real_validity, real_features = self.discriminator([X_input, adj_input])
        fake_validity, fake_features = self.discriminator([X_fake, adj_input])
        
        self.discriminator_model = Model(
            inputs=[X_input, adj_input],
            outputs=[real_validity, real_features]
        )
        
        self.encoder_discriminator_model = Model(
            inputs=[X_input, adj_input],
            outputs=[z_mean, z_log_var, real_validity, real_features]
        )
        
        self.generator_discriminator_model = Model(
            inputs=[X_input, adj_input, noise_input],
            outputs=[fake_validity, fake_features, X_fake]
        )

    def _gvae_loss(self, X_true, adj_true, X_recon, adj_recon, z_mean, z_log_var):
        recon_loss = tf.reduce_mean(
            tf.reduce_sum(tf.square(X_true - X_recon), axis=[1, 2])
        )
        
        graph_recon_loss = -tf.reduce_mean(
            tf.reduce_sum(
                adj_true * tf.math.log(adj_recon + 1e-10) +
                (1 - adj_true) * tf.math.log(1 - adj_recon + 1e-10),
                axis=[1, 2]
            )
        )
        
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),
                axis=[1, 2]
            )
        )
        
        total_gvae_loss = (
            self.recon_weight * recon_loss +
            self.graph_recon_weight * graph_recon_loss +
            self.kl_weight * kl_loss
        )
        
        return total_gvae_loss, recon_loss, graph_recon_loss, kl_loss

    def _gradient_penalty(self, X_real, X_fake, adj):
        batch_size = tf.shape(X_real)[0]
        
        alpha = tf.random.uniform([batch_size, 1, 1], 0.0, 1.0)
        interpolates = alpha * X_real + (1 - alpha) * X_fake
        
        with tf.GradientTape() as tape:
            tape.watch(interpolates)
            validity, _ = self.discriminator([interpolates, adj])
        
        gradients = tape.gradient(validity, interpolates)
        slopes = tf.sqrt(tf.reduce_sum(tf.square(gradients), axis=[1, 2]) + 1e-10)
        gp = tf.reduce_mean((slopes - 1.0) ** 2)
        
        return gp

    def train_step(
        self,
        X_real: np.ndarray,
        adj: np.ndarray,
        n_discriminator_steps: int = 1
    ) -> Dict[str, float]:
        batch_size = X_real.shape[0]
        metrics = {}
        
        for _ in range(n_discriminator_steps):
            noise = np.random.normal(0, 1, (batch_size, self.noise_dim)).astype(np.float32)
            
            with tf.GradientTape(persistent=True) as tape:
                X_fake = self.generator([X_real, adj, noise], training=True)
                
                real_validity, real_features = self.discriminator([X_real, adj], training=True)
                fake_validity, fake_features = self.discriminator([X_fake, adj], training=True)
                
                d_loss_real = -tf.reduce_mean(real_validity)
                d_loss_fake = tf.reduce_mean(fake_validity)
                
                gp = self._gradient_penalty(X_real, X_fake, adj)
                
                d_loss = d_loss_real + d_loss_fake + self.gp_weight * gp
            
            d_gradients = tape.gradient(
                d_loss, 
                self.discriminator.trainable_variables + self.generator.trainable_variables
            )
            
            d_optimizer = Adam(learning_rate=self.learning_rate, beta_1=0.5)
            d_optimizer.apply_gradients(
                zip(d_gradients, self.discriminator.trainable_variables + self.generator.trainable_variables)
            )
        
        noise = np.random.normal(0, 1, (batch_size, self.noise_dim)).astype(np.float32)
        
        with tf.GradientTape(persistent=True) as tape:
            X_recon, adj_recon, z_mean, z_log_var, z = self.gvae_model([X_real, adj], training=True)
            
            gvae_loss, recon_loss, graph_recon_loss, kl_loss = self._gvae_loss(
                X_real, adj, X_recon, adj_recon, z_mean, z_log_var
            )
            
            X_fake = self.generator([X_real, adj, noise], training=True)
            fake_validity, fake_features = self.discriminator([X_fake, adj], training=True)
            
            g_loss = -tf.reduce_mean(fake_validity)
            
            _, real_features = self.discriminator([X_real, adj], training=True)
            feature_matching_loss = tf.reduce_mean(
                tf.abs(tf.reduce_mean(real_features, axis=1) - tf.reduce_mean(fake_features, axis=1))
            )
            
            total_loss = (
                gvae_loss + 
                self.adv_weight * g_loss + 
                0.1 * feature_matching_loss
            )
        
        gvae_gradients = tape.gradient(
            total_loss,
            self.encoder.trainable_variables + self.decoder.trainable_variables + self.generator.trainable_variables
        )
        
        g_optimizer = Adam(learning_rate=self.learning_rate, beta_1=0.5)
        g_optimizer.apply_gradients(
            zip(
                gvae_gradients,
                self.encoder.trainable_variables + self.decoder.trainable_variables + self.generator.trainable_variables
            )
        )
        
        metrics = {
            'gvae_loss': float(gvae_loss.numpy()),
            'recon_loss': float(recon_loss.numpy()),
            'graph_recon_loss': float(graph_recon_loss.numpy()),
            'kl_loss': float(kl_loss.numpy()),
            'd_loss': float(d_loss.numpy()) if 'd_loss' in dir() else 0.0,
            'g_loss': float(g_loss.numpy()),
            'feature_matching_loss': float(feature_matching_loss.numpy())
        }
        
        return metrics

    def train(
        self,
        X_train: np.ndarray,
        adj_train: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        n_discriminator_steps: int = 1,
        verbose: int = 1,
        callbacks: List = None
    ) -> Dict[str, List[float]]:
        n_samples = X_train.shape[0]
        n_batches = (n_samples + batch_size - 1) // batch_size
        
        history = {
            'gvae_loss': [],
            'recon_loss': [],
            'graph_recon_loss': [],
            'kl_loss': [],
            'd_loss': [],
            'g_loss': []
        }
        
        for epoch in range(epochs):
            epoch_metrics = {k: 0.0 for k in history.keys()}
            n_valid_batches = 0
            
            indices = np.random.permutation(n_samples)
            
            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, n_samples)
                batch_indices = indices[start:end]
                
                X_batch = X_train[batch_indices]
                adj_batch = adj_train[batch_indices]
                
                metrics = self.train_step(X_batch, adj_batch, n_discriminator_steps)
                
                for key in history.keys():
                    if key in metrics:
                        epoch_metrics[key] += metrics[key]
                n_valid_batches += 1
            
            if n_valid_batches > 0:
                for key in history.keys():
                    epoch_metrics[key] /= n_valid_batches
                    history[key].append(epoch_metrics[key])
            
            if verbose >= 1 and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch+1}/{epochs}: "
                      f"GVAE Loss: {epoch_metrics.get('gvae_loss', 0):.4f}, "
                      f"Recon: {epoch_metrics.get('recon_loss', 0):.4f}, "
                      f"D Loss: {epoch_metrics.get('d_loss', 0):.4f}, "
                      f"G Loss: {epoch_metrics.get('g_loss', 0):.4f}")
        
        return history

    def generate_hard_anomalies(
        self,
        X_real: np.ndarray,
        adj: np.ndarray,
        n_samples: Optional[int] = None,
        return_scores: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        if n_samples is None:
            n_samples = X_real.shape[0]
        
        if n_samples > X_real.shape[0]:
            indices = np.random.choice(X_real.shape[0], n_samples, replace=True)
            X_seed = X_real[indices]
            adj_seed = adj[indices] if adj.ndim == 3 else adj
        else:
            indices = np.random.choice(X_real.shape[0], n_samples, replace=False)
            X_seed = X_real[indices]
            adj_seed = adj[indices] if adj.ndim == 3 else adj
        
        if adj_seed.ndim == 2:
            adj_seed = np.tile(adj_seed[np.newaxis, :, :], (n_samples, 1, 1))
        
        noise = np.random.normal(0, 1, (n_samples, self.noise_dim)).astype(np.float32)
        
        X_anomaly = self.generator([X_seed, adj_seed, noise], training=False)
        X_anomaly_np = X_anomaly.numpy() if hasattr(X_anomaly, 'numpy') else K.eval(X_anomaly)
        
        if return_scores:
            validity, _ = self.discriminator([X_anomaly_np, adj_seed], training=False)
            scores = validity.numpy() if hasattr(validity, 'numpy') else K.eval(validity)
            return X_anomaly_np, scores
        
        return X_anomaly_np

    def encode(
        self,
        X: np.ndarray,
        adj: np.ndarray,
        return_distribution_params: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        z_mean, z_log_var, z = self.encoder([X, adj], training=False)
        
        z_mean_np = K.eval(z_mean) if hasattr(z_mean, 'numpy') else z_mean.numpy()
        z_log_var_np = K.eval(z_log_var) if hasattr(z_log_var, 'numpy') else z_log_var.numpy()
        z_np = K.eval(z) if hasattr(z, 'numpy') else z.numpy()
        
        if return_distribution_params:
            return z_mean_np, z_log_var_np, z_np
        return z_np

    def reconstruct(
        self,
        X: np.ndarray,
        adj: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        outputs = self.gvae_model.predict([X, adj], verbose=0)
        X_recon = outputs[0]
        adj_recon = outputs[1]
        return X_recon, adj_recon

    def compute_anomaly_score(
        self,
        X: np.ndarray,
        adj: np.ndarray
    ) -> Dict[str, np.ndarray]:
        X_recon, adj_recon = self.reconstruct(X, adj)
        
        node_recon_error = np.mean(np.square(X - X_recon), axis=-1)
        
        graph_recon_error = -np.sum(
            adj * np.log(adj_recon + 1e-10) +
            (1 - adj) * np.log(1 - adj_recon + 1e-10),
            axis=(1, 2)
        )
        
        z_mean, z_log_var, z = self.encode(X, adj)
        kl_divergence = -0.5 * np.sum(
            1 + z_log_var - np.square(z_mean) - np.exp(z_log_var),
            axis=(1, 2)
        )
        
        validity, _ = self.discriminator([X, adj], training=False)
        validity_np = validity.numpy() if hasattr(validity, 'numpy') else K.eval(validity)
        discriminator_score = 1.0 - validity_np.flatten()
        
        combined_score = (
            0.4 * np.mean(node_recon_error, axis=-1) +
            0.3 * graph_recon_error +
            0.2 * kl_divergence +
            0.1 * discriminator_score
        )
        
        return {
            'node_recon_error': node_recon_error,
            'sample_node_error': np.mean(node_recon_error, axis=-1),
            'graph_recon_error': graph_recon_error,
            'kl_divergence': kl_divergence,
            'discriminator_score': discriminator_score,
            'combined_score': combined_score,
            'validity': validity_np
        }

    def save_weights(self, filepath: str):
        self.gvae_model.save_weights(filepath + '_gvae.h5')
        self.discriminator_model.save_weights(filepath + '_discriminator.h5')
        self.generator_model.save_weights(filepath + '_generator.h5')

    def load_weights(self, filepath: str):
        self.gvae_model.load_weights(filepath + '_gvae.h5')
        self.discriminator_model.load_weights(filepath + '_discriminator.h5')
        self.generator_model.load_weights(filepath + '_generator.h5')
