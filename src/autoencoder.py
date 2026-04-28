import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from typing import List, Optional, Tuple


class StackedAutoencoder:
    def __init__(
        self,
        input_dim: int,
        encoding_layers: List[int],
        decoding_layers: Optional[List[int]] = None,
        activation: str = 'relu',
        output_activation: str = 'linear',
        dropout_rate: float = 0.0,
        learning_rate: float = 0.001
    ):
        self.input_dim = input_dim
        self.encoding_layers = encoding_layers
        self.decoding_layers = decoding_layers if decoding_layers else encoding_layers[::-1]
        self.activation = activation
        self.output_activation = output_activation
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        
        self.encoder = None
        self.decoder = None
        self.autoencoder = None
        
        self._build_model()

    def _build_model(self):
        inputs = Input(shape=(self.input_dim,))
        x = inputs
        
        for i, units in enumerate(self.encoding_layers):
            x = Dense(units, activation=self.activation)(x)
            if self.dropout_rate > 0 and i < len(self.encoding_layers) - 1:
                x = Dropout(self.dropout_rate)(x)
        
        encoded = x
        self.encoder = Model(inputs=inputs, outputs=encoded, name='encoder')
        
        decoder_inputs = Input(shape=(self.encoding_layers[-1],))
        x = decoder_inputs
        
        for i, units in enumerate(self.decoding_layers):
            if i < len(self.decoding_layers) - 1:
                x = Dense(units, activation=self.activation)(x)
                if self.dropout_rate > 0:
                    x = Dropout(self.dropout_rate)(x)
            else:
                x = Dense(self.input_dim, activation=self.output_activation)(x)
        
        decoded = x
        self.decoder = Model(inputs=decoder_inputs, outputs=decoded, name='decoder')
        
        autoencoder_output = self.decoder(self.encoder(inputs))
        self.autoencoder = Model(inputs=inputs, outputs=autoencoder_output, name='autoencoder')
        
        self.autoencoder.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='mse'
        )

    def summary(self):
        print("Autoencoder Summary:")
        self.autoencoder.summary()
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
        history = self.autoencoder.fit(
            x_train, x_train,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            validation_data=(x_val, x_val),
            verbose=verbose,
            callbacks=callbacks
        )
        return history

    def encode(self, x: np.ndarray) -> np.ndarray:
        return self.encoder.predict(x, verbose=0)

    def decode(self, encoded_data: np.ndarray) -> np.ndarray:
        return self.decoder.predict(encoded_data, verbose=0)

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        return self.autoencoder.predict(x, verbose=0)

    def save_weights(self, filepath: str):
        self.autoencoder.save_weights(filepath)

    def load_weights(self, filepath: str):
        self.autoencoder.load_weights(filepath)

    def save_model(self, filepath: str):
        self.autoencoder.save(filepath)
