import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum


class DriftType(Enum):
    SUDDEN = "sudden"
    GRADUAL = "gradual"
    RECURRING = "recurring"
    INCREMENTAL = "incremental"


@dataclass
class DataPhase:
    name: str
    n_samples: int
    mean: np.ndarray
    std: np.ndarray
    frequencies: Optional[np.ndarray] = None
    amplitudes: Optional[np.ndarray] = None
    noise_level: float = 0.1
    anomaly_ratio: float = 0.0
    anomaly_magnitude: float = 3.0


class ConceptDriftGenerator:
    def __init__(
        self,
        n_features: int = 10,
        random_state: int = 42
    ):
        self.n_features = n_features
        self.random_state = random_state
        np.random.seed(random_state)
        
        self.phases = []
        self.current_phase_idx = 0

    def add_phase(
        self,
        name: str,
        n_samples: int,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        frequencies: Optional[np.ndarray] = None,
        amplitudes: Optional[np.ndarray] = None,
        noise_level: float = 0.1,
        anomaly_ratio: float = 0.0,
        anomaly_magnitude: float = 3.0
    ):
        if mean is None:
            mean = np.zeros(self.n_features)
        if std is None:
            std = np.ones(self.n_features)
        if frequencies is None:
            frequencies = np.random.uniform(0.01, 0.1, self.n_features)
        if amplitudes is None:
            amplitudes = np.random.uniform(0.5, 2.0, self.n_features)
        
        phase = DataPhase(
            name=name,
            n_samples=n_samples,
            mean=mean,
            std=std,
            frequencies=frequencies,
            amplitudes=amplitudes,
            noise_level=noise_level,
            anomaly_ratio=anomaly_ratio,
            anomaly_magnitude=anomaly_magnitude
        )
        self.phases.append(phase)
        
        return self

    def generate_phase_data(
        self,
        phase: DataPhase,
        start_time: float = 0.0,
        return_timestamps: bool = False
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        n_samples = phase.n_samples
        time = np.linspace(start_time, start_time + n_samples * 0.1, n_samples)
        
        data = np.zeros((n_samples, self.n_features))
        
        for i in range(self.n_features):
            freq = phase.frequencies[i] if phase.frequencies is not None else 0.05
            amp = phase.amplitudes[i] if phase.amplitudes is not None else 1.0
            
            signal = amp * np.sin(2 * np.pi * freq * time + np.random.uniform(0, 2 * np.pi))
            noise = np.random.normal(0, phase.noise_level, n_samples)
            
            data[:, i] = phase.mean[i] + phase.std[i] * signal + noise
        
        labels = np.zeros(n_samples, dtype=int)
        
        if phase.anomaly_ratio > 0:
            n_anomalies = int(n_samples * phase.anomaly_ratio)
            if n_anomalies > 0:
                anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
                anomaly_indices = np.sort(anomaly_indices)
                labels[anomaly_indices] = 1
                
                for idx in anomaly_indices:
                    anomaly_type = np.random.randint(0, 4)
                    
                    if anomaly_type == 0:
                        data[idx] += phase.anomaly_magnitude * np.random.uniform(1, 2, self.n_features)
                    elif anomaly_type == 1:
                        data[idx] -= phase.anomaly_magnitude * np.random.uniform(1, 2, self.n_features)
                    elif anomaly_type == 2:
                        data[idx] *= phase.anomaly_magnitude * np.random.uniform(2, 4, self.n_features)
                    elif anomaly_type == 3:
                        data[idx] = np.random.uniform(
                            -phase.anomaly_magnitude * 2,
                            phase.anomaly_magnitude * 2,
                            self.n_features
                        )
        
        if return_timestamps:
            return data, labels, time
        return data, labels

    def generate_gradual_drift(
        self,
        start_phase: DataPhase,
        end_phase: DataPhase,
        n_samples: int,
        start_time: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        data = np.zeros((n_samples, self.n_features))
        labels = np.zeros(n_samples, dtype=int)
        time = np.linspace(start_time, start_time + n_samples * 0.1, n_samples)
        
        alpha = np.linspace(0, 1, n_samples)
        
        for t in range(n_samples):
            w = alpha[t]
            
            for i in range(self.n_features):
                mean_t = (1 - w) * start_phase.mean[i] + w * end_phase.mean[i]
                std_t = (1 - w) * start_phase.std[i] + w * end_phase.std[i]
                
                freq_start = start_phase.frequencies[i] if start_phase.frequencies is not None else 0.05
                freq_end = end_phase.frequencies[i] if end_phase.frequencies is not None else 0.05
                freq_t = (1 - w) * freq_start + w * freq_end
                
                amp_start = start_phase.amplitudes[i] if start_phase.amplitudes is not None else 1.0
                amp_end = end_phase.amplitudes[i] if end_phase.amplitudes is not None else 1.0
                amp_t = (1 - w) * amp_start + w * amp_end
                
                noise_level_t = (1 - w) * start_phase.noise_level + w * end_phase.noise_level
                
                signal = amp_t * np.sin(2 * np.pi * freq_t * time[t])
                noise = np.random.normal(0, noise_level_t)
                
                data[t, i] = mean_t + std_t * signal + noise
        
        return data, labels

    def generate_recurring_drift(
        self,
        phase1: DataPhase,
        phase2: DataPhase,
        cycle_length: int,
        n_cycles: int,
        start_time: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        all_data = []
        all_labels = []
        phase_indicators = []
        
        current_time = start_time
        
        for cycle in range(n_cycles):
            n1 = cycle_length // 2
            n2 = cycle_length - n1
            
            phase1.n_samples = n1
            data1, labels1 = self.generate_phase_data(phase1, current_time)
            all_data.append(data1)
            all_labels.append(labels1)
            phase_indicators.extend([0] * n1)
            current_time += n1 * 0.1
            
            phase2.n_samples = n2
            data2, labels2 = self.generate_phase_data(phase2, current_time)
            all_data.append(data2)
            all_labels.append(labels2)
            phase_indicators.extend([1] * n2)
            current_time += n2 * 0.1
        
        return (
            np.concatenate(all_data, axis=0),
            np.concatenate(all_labels, axis=0),
            np.array(phase_indicators)
        )

    def generate_all_phases(
        self,
        add_gradual_transitions: bool = False,
        transition_samples: int = 100
    ) -> Dict:
        if len(self.phases) == 0:
            raise ValueError("No phases defined. Use add_phase() to define data phases.")
        
        all_data = []
        all_labels = []
        phase_boundaries = []
        phase_names = []
        
        current_time = 0.0
        current_sample = 0
        
        for i, phase in enumerate(self.phases):
            if add_gradual_transitions and i > 0:
                prev_phase = self.phases[i - 1]
                
                transition_data, transition_labels = self.generate_gradual_drift(
                    start_phase=prev_phase,
                    end_phase=phase,
                    n_samples=transition_samples,
                    start_time=current_time
                )
                
                all_data.append(transition_data)
                all_labels.append(transition_labels)
                phase_boundaries.append({
                    'type': 'transition',
                    'from_phase': prev_phase.name,
                    'to_phase': phase.name,
                    'start_sample': current_sample,
                    'end_sample': current_sample + transition_samples
                })
                
                current_sample += transition_samples
                current_time += transition_samples * 0.1
            
            phase_data, phase_labels = self.generate_phase_data(phase, current_time)
            
            all_data.append(phase_data)
            all_labels.append(phase_labels)
            phase_boundaries.append({
                'type': 'phase',
                'name': phase.name,
                'start_sample': current_sample,
                'end_sample': current_sample + phase.n_samples,
                'anomaly_ratio': phase.anomaly_ratio
            })
            phase_names.append(phase.name)
            
            current_sample += phase.n_samples
            current_time += phase.n_samples * 0.1
        
        return {
            'data': np.concatenate(all_data, axis=0),
            'labels': np.concatenate(all_labels, axis=0),
            'phase_boundaries': phase_boundaries,
            'phase_names': phase_names,
            'n_phases': len(self.phases)
        }

    def generate_simple_drift_scenario(
        self,
        n_samples_per_phase: int = 1000,
        n_phases: int = 3,
        drift_type: str = 'sudden',
        anomaly_ratio: float = 0.05
    ) -> Dict:
        for p in range(n_phases):
            mean_shift = p * 2.0
            std_scale = 1.0 + p * 0.2
            
            self.add_phase(
                name=f'Phase_{p+1}',
                n_samples=n_samples_per_phase,
                mean=np.ones(self.n_features) * mean_shift,
                std=np.ones(self.n_features) * std_scale,
                frequencies=np.random.uniform(0.01 + p * 0.01, 0.1 + p * 0.02, self.n_features),
                amplitudes=np.random.uniform(0.5, 2.0 + p * 0.3, self.n_features),
                noise_level=0.1 + p * 0.02,
                anomaly_ratio=anomaly_ratio if p > 0 else 0.0
            )
        
        if drift_type == 'sudden':
            return self.generate_all_phases(add_gradual_transitions=False)
        elif drift_type == 'gradual':
            return self.generate_all_phases(add_gradual_transitions=True, transition_samples=200)
        else:
            return self.generate_all_phases(add_gradual_transitions=False)

    def split_into_batches(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        batch_size: int = 100,
        shuffle: bool = False
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        n_samples = len(data)
        indices = np.arange(n_samples)
        
        if shuffle:
            np.random.shuffle(indices)
        
        batches = []
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_indices = indices[start:end]
            batches.append((data[batch_indices], labels[batch_indices]))
        
        return batches

    def get_phase_indices(
        self,
        phase_boundaries: List[Dict],
        phase_name: str
    ) -> Tuple[int, int]:
        for boundary in phase_boundaries:
            if boundary['type'] == 'phase' and boundary['name'] == phase_name:
                return boundary['start_sample'], boundary['end_sample']
        
        raise ValueError(f"Phase '{phase_name}' not found")


def create_industrial_sensor_scenario(
    n_features: int = 10,
    n_samples_per_phase: int = 2000,
    random_state: int = 42
) -> ConceptDriftGenerator:
    generator = ConceptDriftGenerator(n_features=n_features, random_state=random_state)
    
    generator.add_phase(
        name='Normal_Operation',
        n_samples=n_samples_per_phase,
        mean=np.zeros(n_features),
        std=np.ones(n_features),
        frequencies=np.random.uniform(0.02, 0.08, n_features),
        amplitudes=np.random.uniform(0.8, 1.5, n_features),
        noise_level=0.08,
        anomaly_ratio=0.0
    )
    
    generator.add_phase(
        name='Gradual_Degradation',
        n_samples=n_samples_per_phase,
        mean=np.ones(n_features) * 0.5,
        std=np.ones(n_features) * 1.3,
        frequencies=np.random.uniform(0.015, 0.06, n_features),
        amplitudes=np.random.uniform(1.2, 2.0, n_features),
        noise_level=0.12,
        anomaly_ratio=0.02
    )
    
    generator.add_phase(
        name='Abnormal_Operation',
        n_samples=n_samples_per_phase,
        mean=np.ones(n_features) * 1.5,
        std=np.ones(n_features) * 1.8,
        frequencies=np.random.uniform(0.01, 0.04, n_features),
        amplitudes=np.random.uniform(1.5, 2.5, n_features),
        noise_level=0.18,
        anomaly_ratio=0.08
    )
    
    generator.add_phase(
        name='Recovery_Phase',
        n_samples=n_samples_per_phase,
        mean=np.ones(n_features) * 0.3,
        std=np.ones(n_features) * 1.1,
        frequencies=np.random.uniform(0.018, 0.07, n_features),
        amplitudes=np.random.uniform(0.9, 1.6, n_features),
        noise_level=0.1,
        anomaly_ratio=0.01
    )
    
    return generator
