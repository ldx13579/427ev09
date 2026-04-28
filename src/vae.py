import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, Layer
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from typing import List, Optional, Tuple, Dict


class Sampling(Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = K.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class VariationalAutoencoder:
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        encoding_layers: List[int],
        decoding_layers: Optional[List[int]] = None,
        activation: str = 'relu',
        output_activation: str = 'linear',
        dropout_rate: float = 0.0,
        learning_rate: float = 0.001,
        kl_weight: float = 1.0
    ):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoding_layers = encoding_layers
        self.decoding_layers = decoding_layers if decoding_layers else encoding_layers[::-1]
        self.activation = activation
        self.output_activation = output_activation
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.kl_weight = kl_weight
        
        self.encoder = None
        self.decoder = None
        self.vae = None
        self.z_mean_layer = None
        self.z_log_var_layer = None
        
        self._build_model()

    def _build_model(self):
        inputs = Input(shape=(self.input_dim,), name='encoder_input')
        x = inputs
        
        for i, units in enumerate(self.encoding_layers):
            x = Dense(units, activation=self.activation, name=f'encoder_dense_{i}')(x)
            if self.dropout_rate > 0 and i < len(self.encoding_layers) - 1:
                x = Dropout(self.dropout_rate, name=f'encoder_dropout_{i}')(x)
        
        z_mean = Dense(self.latent_dim, name='z_mean')(x)
        z_log_var = Dense(self.latent_dim, name='z_log_var')(x)
        z = Sampling(name='z')([z_mean, z_log_var])
        
        self.z_mean_layer = z_mean
        self.z_log_var_layer = z_log_var
        
        self.encoder = Model(
            inputs=inputs, 
            outputs=[z_mean, z_log_var, z], 
            name='encoder'
        )
        
        latent_inputs = Input(shape=(self.latent_dim,), name='z_sampling')
        x = latent_inputs
        
        for i, units in enumerate(self.decoding_layers):
            x = Dense(units, activation=self.activation, name=f'decoder_dense_{i}')(x)
            if self.dropout_rate > 0 and i < len(self.decoding_layers) - 1:
                x = Dropout(self.dropout_rate, name=f'decoder_dropout_{i}')(x)
        
        outputs = Dense(self.input_dim, activation=self.output_activation, name='decoder_output')(x)
        
        self.decoder = Model(inputs=latent_inputs, outputs=outputs, name='decoder')
        
        outputs = self.decoder(self.encoder(inputs)[2])
        
        self.vae = Model(inputs=inputs, outputs=outputs, name='vae')
        
        self._compile_vae()

    def _compile_vae(self):
        def vae_loss(y_true, y_pred):
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(tf.square(y_true - y_pred), axis=1)
            )
            
            z_mean = self.encoder(self.vae.inputs[0])[0]
            z_log_var = self.encoder(self.vae.inputs[0])[1]
            
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
            )
            
            return reconstruction_loss + self.kl_weight * kl_loss
        
        self.vae.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss=vae_loss
        )

    def summary(self):
        print("VAE Summary:")
        self.vae.summary()
        print("\nEncoder Summary:")
        self.encoder.summary()
        print("\nDecoder Summary:")
        self.decoder.summary()

    def train(
        self,
        x_train: np.ndarray,
        x_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: int = 1,
        callbacks: List = None
    ) -> tf.keras.callbacks.History:
        history = self.vae.fit(
            x_train, x_train,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            validation_data=(x_val, x_val),
            verbose=verbose,
            callbacks=callbacks
        )
        return history

    def encode(
        self, 
        x: np.ndarray,
        return_distribution_params: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        z_mean, z_log_var, z = self.encoder.predict(x, verbose=0)
        
        if return_distribution_params:
            return z_mean, z_log_var, z
        return z

    def decode(self, z: np.ndarray) -> np.ndarray:
        return self.decoder.predict(z, verbose=0)

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        return self.vae.predict(x, verbose=0)

    def compute_reconstruction_error(
        self, 
        x: np.ndarray,
        error_type: str = 'mse'
    ) -> np.ndarray:
        reconstructions = self.reconstruct(x)
        
        if x.ndim == 3:
            x_flat = x.reshape(x.shape[0], -1)
            reconstructions_flat = reconstructions.reshape(reconstructions.shape[0], -1)
        else:
            x_flat = x
            reconstructions_flat = reconstructions
        
        if error_type == 'mse':
            errors = np.mean(np.square(x_flat - reconstructions_flat), axis=1)
        elif error_type == 'mae':
            errors = np.mean(np.abs(x_flat - reconstructions_flat), axis=1)
        elif error_type == 'rmse':
            errors = np.sqrt(np.mean(np.square(x_flat - reconstructions_flat), axis=1) + 1e-8)
        else:
            raise ValueError(f"Unknown error type: {error_type}")
        
        return errors

    def compute_latent_statistics(
        self,
        x: np.ndarray
    ) -> Dict[str, np.ndarray]:
        z_mean, z_log_var, z = self.encode(x, return_distribution_params=True)
        
        z_var = np.exp(z_log_var)
        z_std = np.sqrt(z_var + 1e-8)
        
        kl_divergence = -0.5 * np.sum(
            1 + z_log_var - np.square(z_mean) - np.exp(z_log_var),
            axis=1
        )
        
        return {
            'z_mean': z_mean,
            'z_log_var': z_log_var,
            'z_var': z_var,
            'z_std': z_std,
            'z': z,
            'kl_divergence': kl_divergence
        }

    def save_weights(self, filepath: str):
        self.vae.save_weights(filepath)

    def load_weights(self, filepath: str):
        self.vae.load_weights(filepath)

    def save_model(self, filepath: str):
        self.vae.save(filepath)
