import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional


class DataPreprocessor:
    def __init__(self, scaler_type: str = 'standard'):
        self.scaler_type = scaler_type
        self.scaler = None
        self._initialize_scaler()

    def _initialize_scaler(self):
        if self.scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif self.scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaler type: {self.scaler_type}")

    def load_data(self, file_path: str, **kwargs) -> pd.DataFrame:
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path, **kwargs)
        elif file_path.endswith(('.xlsx', '.xls')):
            return pd.read_excel(file_path, **kwargs)
        elif file_path.endswith('.npy'):
            data = np.load(file_path, **kwargs)
            return pd.DataFrame(data)
        else:
            raise ValueError(f"Unsupported file format: {file_path}")

    def handle_missing_values(self, data: pd.DataFrame, strategy: str = 'drop') -> pd.DataFrame:
        if strategy == 'drop':
            return data.dropna()
        elif strategy == 'mean':
            return data.fillna(data.mean())
        elif strategy == 'median':
            return data.fillna(data.median())
        elif strategy == 'ffill':
            return data.fillna(method='ffill')
        elif strategy == 'bfill':
            return data.fillna(method='bfill')
        else:
            raise ValueError(f"Unknown missing value strategy: {strategy}")

    def fit_transform(self, data: pd.DataFrame) -> np.ndarray:
        return self.scaler.fit_transform(data)

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(data)

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return self.scaler.inverse_transform(data)

    def split_data(
        self, 
        data: np.ndarray, 
        test_size: float = 0.2, 
        random_state: int = 42,
        shuffle: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        return train_test_split(
            data, 
            test_size=test_size, 
            random_state=random_state,
            shuffle=shuffle
        )

    def create_sequences(
        self, 
        data: np.ndarray, 
        sequence_length: int, 
        step: int = 1
    ) -> np.ndarray:
        sequences = []
        for i in range(0, len(data) - sequence_length + 1, step):
            sequences.append(data[i:i + sequence_length])
        return np.array(sequences)

    def preprocess_pipeline(
        self,
        file_path: str,
        handle_missing: str = 'drop',
        test_size: float = 0.2,
        sequence_length: Optional[int] = None,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        data = self.load_data(file_path, **kwargs)
        data = self.handle_missing_values(data, strategy=handle_missing)
        data_scaled = self.fit_transform(data)
        
        if sequence_length:
            sequences = self.create_sequences(data_scaled, sequence_length)
            train_data, test_data = self.split_data(sequences, test_size=test_size)
            return train_data, test_data, data_scaled, data.values
        else:
            train_data, test_data = self.split_data(data_scaled, test_size=test_size)
            return train_data, test_data, data_scaled, data.values
