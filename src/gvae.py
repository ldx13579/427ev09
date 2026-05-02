import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Layer, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from typing import Dict, List, Optional, Tuple, Union
import warnings


class GraphConvolution(Layer):
    def __init__(
        self,
        units: int,
        activation: str = 'relu',
        use_bias: bool = True,
        **kwargs
    ):
        super(GraphConvolution, self).__init__(**kwargs)
        self.units = units
        self.activation = tf.keras.activations.get(activation)
        self.use_bias = use_bias
        self.kernel = None
        self.bias = None

    def build(self, input_shape):
        input_dim = input_shape[0][-1]
        
        self.kernel = self.add_weight(
            shape=(input_dim, self.units),
            initializer='glorot_uniform',
            name='kernel'
        )
        
        if self.use_bias:
            self.bias = self.add_weight(
                shape=(self.units,),
                initializer='zeros',
                name='bias'
            )
        
        super(GraphConvolution, self).build(input_shape)

    def call(self, inputs):
        X, adj = inputs
        
        X = tf.cast(X, tf.float32)
        adj = tf.cast(adj, tf.float32)
        
        output = tf.matmul(X, self.kernel)
        output = tf.matmul(adj, output)
        
        if self.use_bias:
            output = output + self.bias
        
        if self.activation is not None:
            output = self.activation(output)
        
        return output

    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], input_shape[0][1], self.units)


class SamplingLayer(Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        n_nodes = tf.shape(z_mean)[1]
        dim = tf.shape(z_mean)[2]
        epsilon = K.random_normal(shape=(batch, n_nodes, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class GraphEncoder(Layer):
    def __init__(
        self,
        hidden_dims: List[int],
        latent_dim: int,
        dropout_rate: float = 0.1,
        activation: str = 'relu',
        **kwargs
    ):
        super(GraphEncoder, self).__init__(**kwargs)
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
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
        
        self.z_mean_gcn = GraphConvolution(units=latent_dim, activation='linear')
        self.z_log_var_gcn = GraphConvolution(units=latent_dim, activation='linear')
        self.sampling = SamplingLayer()

    def call(self, inputs):
        X, adj = inputs
        
        h = X
        for i, gcn in enumerate(self.gcn_layers):
            h = gcn([h, adj])
            if i < len(self.dropout_layers):
                h = self.dropout_layers[i](h)
        
        z_mean = self.z_mean_gcn([h, adj])
        z_log_var = self.z_log_var_gcn([h, adj])
        z = self.sampling([z_mean, z_log_var])
        
        return z_mean, z_log_var, z


class GraphDecoder(Layer):
    def __init__(
        self,
        hidden_dims: List[int],
        output_dim: int,
        dropout_rate: float = 0.1,
        activation: str = 'relu',
        output_activation: str = 'linear',
        **kwargs
    ):
        super(GraphDecoder, self).__init__(**kwargs)
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout_rate = dropout_rate
        self.activation = activation
        self.output_activation = output_activation
        
        self.gcn_layers = []
        self.dropout_layers = []
        
        for i, units in enumerate(hidden_dims):
            self.gcn_layers.append(
                GraphConvolution(units=units, activation=activation)
            )
            if dropout_rate > 0 and i < len(hidden_dims) - 1:
                self.dropout_layers.append(Dropout(dropout_rate))
        
        self.output_gcn = GraphConvolution(units=output_dim, activation=output_activation)

    def call(self, inputs):
        Z, adj = inputs
        
        h = Z
        for i, gcn in enumerate(self.gcn_layers):
            h = gcn([h, adj])
            if i < len(self.dropout_layers):
                h = self.dropout_layers[i](h)
        
        X_recon = self.output_gcn([h, adj])
        
        return X_recon


class GraphReconstructionLayer(Layer):
    def __init__(
        self,
        activation: str = 'sigmoid',
        **kwargs
    ):
        super(GraphReconstructionLayer, self).__init__(**kwargs)
        self.activation = tf.keras.activations.get(activation)

    def call(self, inputs):
        Z = inputs
        
        adj_recon_logits = tf.matmul(Z, Z, transpose_b=True)
        adj_recon = self.activation(adj_recon_logits)
        
        return adj_recon


class GraphVariationalAutoencoder:
    def __init__(
        self,
        n_nodes: int,
        node_feature_dim: int,
        latent_dim: int,
        encoder_hidden_dims: List[int],
        decoder_hidden_dims: Optional[List[int]] = None,
        dropout_rate: float = 0.1,
        activation: str = 'relu',
        output_activation: str = 'linear',
        learning_rate: float = 0.001,
        kl_weight: float = 1.0,
        recon_weight: float = 1.0,
        graph_recon_weight: float = 0.5
    ):
        self.n_nodes = n_nodes
        self.node_feature_dim = node_feature_dim
        self.latent_dim = latent_dim
        self.encoder_hidden_dims = encoder_hidden_dims
        self.decoder_hidden_dims = decoder_hidden_dims if decoder_hidden_dims else encoder_hidden_dims[::-1]
        self.dropout_rate = dropout_rate
        self.activation = activation
        self.output_activation = output_activation
        self.learning_rate = learning_rate
        self.kl_weight = kl_weight
        self.recon_weight = recon_weight
        self.graph_recon_weight = graph_recon_weight
        
        self.encoder = None
        self.decoder = None
        self.graph_decoder = None
        self.gvae_model = None
        
        self._build_model()

    def _build_model(self):
        X_input = Input(shape=(self.n_nodes, self.node_feature_dim), name='node_features')
        adj_input = Input(shape=(self.n_nodes, self.n_nodes), name='adjacency_matrix')
        
        self.encoder = GraphEncoder(
            hidden_dims=self.encoder_hidden_dims,
            latent_dim=self.latent_dim,
            dropout_rate=self.dropout_rate,
            activation=self.activation
        )
        
        z_mean, z_log_var, z = self.encoder([X_input, adj_input])
        
        self.decoder = GraphDecoder(
            hidden_dims=self.decoder_hidden_dims,
            output_dim=self.node_feature_dim,
            dropout_rate=self.dropout_rate,
            activation=self.activation,
            output_activation=self.output_activation
        )
        
        X_recon = self.decoder([z, adj_input])
        
        self.graph_decoder = GraphReconstructionLayer(activation='sigmoid')
        adj_recon = self.graph_decoder(z)
        
        self.gvae_model = Model(
            inputs=[X_input, adj_input],
            outputs=[X_recon, adj_recon, z_mean, z_log_var, z]
        )
        
        self._compile_model()

    def _compile_model(self):
        def gvae_loss(y_true, y_pred):
            X_true, adj_true = y_true
            X_recon, adj_recon, z_mean, z_log_var, z = y_pred
            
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
            
            total_loss = (
                self.recon_weight * recon_loss +
                self.graph_recon_weight * graph_recon_loss +
                self.kl_weight * kl_loss
            )
            
            return total_loss
        
        optimizer = Adam(learning_rate=self.learning_rate)
        
        self.gvae_model.add_loss(
            gvae_loss(
                [self.gvae_model.input[0], self.gvae_model.input[1]],
                self.gvae_model.output
            )
        )
        
        self.gvae_model.compile(optimizer=optimizer)

    def train(
        self,
        X_train: np.ndarray,
        adj_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        adj_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: int = 1,
        callbacks: List = None
    ) -> tf.keras.callbacks.History:
        validation_data = None
        if X_val is not None and adj_val is not None:
            validation_data = ([X_val, adj_val], None)
        
        history = self.gvae_model.fit(
            [X_train, adj_train],
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            validation_data=validation_data,
            verbose=verbose,
            callbacks=callbacks
        )
        
        return history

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

    def decode(
        self,
        z: np.ndarray,
        adj: np.ndarray
    ) -> np.ndarray:
        X_recon = self.decoder([z, adj], training=False)
        return K.eval(X_recon) if hasattr(X_recon, 'numpy') else X_recon.numpy()

    def reconstruct(
        self,
        X: np.ndarray,
        adj: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        outputs = self.gvae_model.predict([X, adj], verbose=0)
        X_recon = outputs[0]
        adj_recon = outputs[1]
        return X_recon, adj_recon

    def compute_reconstruction_error(
        self,
        X: np.ndarray,
        adj: np.ndarray,
        per_node: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        X_recon, adj_recon = self.reconstruct(X, adj)
        
        node_recon_error = np.mean(np.square(X - X_recon), axis=-1)
        
        graph_recon_error = -np.sum(
            adj * np.log(adj_recon + 1e-10) +
            (1 - adj) * np.log(1 - adj_recon + 1e-10),
            axis=(1, 2)
        )
        
        if per_node:
            return node_recon_error, graph_recon_error
        
        sample_node_error = np.mean(node_recon_error, axis=-1)
        return sample_node_error, graph_recon_error

    def compute_latent_statistics(
        self,
        X: np.ndarray,
        adj: np.ndarray
    ) -> Dict[str, np.ndarray]:
        z_mean, z_log_var, z = self.encode(X, adj, return_distribution_params=True)
        
        z_var = np.exp(z_log_var)
        z_std = np.sqrt(z_var + 1e-8)
        
        kl_divergence = -0.5 * np.sum(
            1 + z_log_var - np.square(z_mean) - np.exp(z_log_var),
            axis=(1, 2)
        )
        
        return {
            'z_mean': z_mean,
            'z_log_var': z_log_var,
            'z_var': z_var,
            'z_std': z_std,
            'z': z,
            'kl_divergence': kl_divergence
        }

    def compute_graph_anomaly_score(
        self,
        X: np.ndarray,
        adj: np.ndarray
    ) -> Dict[str, np.ndarray]:
        X_recon, adj_recon = self.reconstruct(X, adj)
        latent_stats = self.compute_latent_statistics(X, adj)
        
        node_recon_error = np.mean(np.square(X - X_recon), axis=-1)
        
        adj_recon_binary = (adj_recon > 0.5).astype(float)
        edge_changes = np.sum(np.abs(adj - adj_recon_binary), axis=(1, 2)) / (self.n_nodes ** 2)
        
        graph_recon_error = -np.sum(
            adj * np.log(adj_recon + 1e-10) +
            (1 - adj) * np.log(1 - adj_recon + 1e-10),
            axis=(1, 2)
        )
        
        per_node_deviation = np.mean(
            np.abs(latent_stats['z_mean'] - np.mean(latent_stats['z_mean'], axis=1, keepdims=True)),
            axis=-1
        )
        
        return {
            'node_recon_error': node_recon_error,
            'sample_node_error': np.mean(node_recon_error, axis=-1),
            'graph_recon_error': graph_recon_error,
            'edge_change_rate': edge_changes,
            'per_node_deviation': per_node_deviation,
            'kl_divergence': latent_stats['kl_divergence'],
            'adj_recon': adj_recon
        }

    def save_weights(self, filepath: str):
        self.gvae_model.save_weights(filepath)

    def load_weights(self, filepath: str):
        self.gvae_model.load_weights(filepath)

    def summary(self):
        print("Graph Variational Autoencoder (GVAE) Summary:")
        print(f"  Number of nodes: {self.n_nodes}")
        print(f"  Node feature dimension: {self.node_feature_dim}")
        print(f"  Latent dimension: {self.latent_dim}")
        print(f"  Encoder hidden dimensions: {self.encoder_hidden_dims}")
        print(f"  Decoder hidden dimensions: {self.decoder_hidden_dims}")
        print("\nModel Architecture:")
        self.gvae_model.summary()
