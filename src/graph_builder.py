import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from scipy.stats import entropy
from sklearn.metrics import mutual_info_score
import warnings


class GraphBuilder:
    def __init__(
        self,
        n_nodes: int,
        edge_method: str = 'mutual_info',
        threshold: float = 0.1,
        k_neighbors: Optional[int] = None,
        self_loops: bool = True,
        normalize: bool = True
    ):
        self.n_nodes = n_nodes
        self.edge_method = edge_method
        self.threshold = threshold
        self.k_neighbors = k_neighbors
        self.self_loops = self_loops
        self.normalize = normalize
        
        self.adjacency_matrix = None
        self.edge_weights = None
        self.node_features = None

    @staticmethod
    def _compute_mutual_info(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
        try:
            c_xy = np.histogram2d(x, y, bins=bins)[0]
            c_xy = c_xy + 1e-10
            p_xy = c_xy / c_xy.sum()
            p_x = p_xy.sum(axis=1, keepdims=True)
            p_y = p_xy.sum(axis=0, keepdims=True)
            
            mi = np.sum(p_xy * np.log(p_xy / (p_x * p_y + 1e-10) + 1e-10))
            return max(0.0, mi)
        except:
            return 0.0

    @staticmethod
    def _compute_correlation(x: np.ndarray, y: np.ndarray) -> float:
        if np.std(x) < 1e-10 or np.std(y) < 1e-10:
            return 0.0
        corr = np.corrcoef(x, y)[0, 1]
        return abs(corr) if not np.isnan(corr) else 0.0

    @staticmethod
    def _compute_physical_coupling(
        x: np.ndarray, 
        y: np.ndarray,
        coupling_strength: Optional[float] = None
    ) -> float:
        if coupling_strength is not None:
            return coupling_strength
        
        cross_corr = np.correlate(x - np.mean(x), y - np.mean(y), mode='valid')
        if len(cross_corr) > 0:
            max_corr = np.max(np.abs(cross_corr))
            norm_factor = np.std(x) * np.std(y) * len(x)
            if norm_factor > 1e-10:
                return max_corr / norm_factor
        return 0.0

    def build_from_data(
        self,
        data: np.ndarray,
        edge_method: Optional[str] = None,
        threshold: Optional[float] = None,
        k_neighbors: Optional[int] = None,
        physical_couplings: Optional[Dict[Tuple[int, int], float]] = None
    ) -> np.ndarray:
        if data.ndim == 3:
            data = np.transpose(data, (1, 0, 2))
            data = data.reshape(data.shape[0], -1)
        
        if data.shape[0] != self.n_nodes:
            if data.shape[1] == self.n_nodes:
                data = data.T
            else:
                raise ValueError(
                    f"Data shape {data.shape} does not match n_nodes={self.n_nodes}"
                )
        
        method = edge_method if edge_method else self.edge_method
        thresh = threshold if threshold else self.threshold
        k = k_neighbors if k_neighbors else self.k_neighbors
        
        adj_matrix = np.zeros((self.n_nodes, self.n_nodes))
        weight_matrix = np.zeros((self.n_nodes, self.n_nodes))
        
        for i in range(self.n_nodes):
            for j in range(i, self.n_nodes):
                if i == j:
                    if self.self_loops:
                        weight_matrix[i, j] = 1.0
                        adj_matrix[i, j] = 1.0
                    continue
                
                if physical_couplings and (i, j) in physical_couplings:
                    weight = physical_couplings[(i, j)]
                elif physical_couplings and (j, i) in physical_couplings:
                    weight = physical_couplings[(j, i)]
                elif method == 'mutual_info':
                    weight = self._compute_mutual_info(data[i], data[j])
                elif method == 'correlation':
                    weight = self._compute_correlation(data[i], data[j])
                elif method == 'physical':
                    weight = self._compute_physical_coupling(data[i], data[j])
                else:
                    weight = self._compute_correlation(data[i], data[j])
                
                weight_matrix[i, j] = weight
                weight_matrix[j, i] = weight
                
                if k is None:
                    if weight >= thresh:
                        adj_matrix[i, j] = 1.0
                        adj_matrix[j, i] = 1.0
        
        if k is not None:
            for i in range(self.n_nodes):
                neighbors = np.argsort(weight_matrix[i])[::-1]
                count = 0
                for j in neighbors:
                    if i == j and self.self_loops:
                        adj_matrix[i, j] = 1.0
                        count += 1
                    elif i != j:
                        adj_matrix[i, j] = 1.0
                        count += 1
                    if count >= k:
                        break
        
        self.adjacency_matrix = adj_matrix
        self.edge_weights = weight_matrix
        
        if self.normalize:
            self.edge_weights = self._normalize_weights(self.edge_weights)
        
        return self.adjacency_matrix

    def _normalize_weights(self, weights: np.ndarray) -> np.ndarray:
        row_sums = np.sum(weights, axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return weights / row_sums

    def get_degree_matrix(self, normalized: bool = False) -> np.ndarray:
        if self.adjacency_matrix is None:
            raise RuntimeError("Graph not built yet. Call build_from_data() first.")
        
        degrees = np.sum(self.adjacency_matrix, axis=1)
        degree_matrix = np.diag(degrees)
        
        if normalized:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                inv_sqrt_degree = np.diag(1.0 / np.sqrt(degrees + 1e-10))
            return inv_sqrt_degree
        
        return degree_matrix

    def get_laplacian(self, normalized: bool = True) -> np.ndarray:
        if self.adjacency_matrix is None:
            raise RuntimeError("Graph not built yet. Call build_from_data() first.")
        
        degree_matrix = self.get_degree_matrix(normalized=False)
        
        if normalized:
            inv_sqrt_degree = self.get_degree_matrix(normalized=True)
            laplacian = np.eye(self.n_nodes) - inv_sqrt_degree @ self.adjacency_matrix @ inv_sqrt_degree
        else:
            laplacian = degree_matrix - self.adjacency_matrix
        
        return laplacian

    def get_adjacency_with_features(
        self,
        node_features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.adjacency_matrix is None:
            raise RuntimeError("Graph not built yet. Call build_from_data() first.")
        
        self.node_features = node_features
        return self.adjacency_matrix, node_features

    def update_adjacency(
        self,
        new_adjacency: np.ndarray,
        new_weights: Optional[np.ndarray] = None
    ):
        if new_adjacency.shape != (self.n_nodes, self.n_nodes):
            raise ValueError(
                f"Adjacency shape {new_adjacency.shape} does not match "
                f"expected ({self.n_nodes}, {self.n_nodes})"
            )
        
        self.adjacency_matrix = new_adjacency
        if new_weights is not None:
            self.edge_weights = new_weights
            if self.normalize:
                self.edge_weights = self._normalize_weights(self.edge_weights)

    @staticmethod
    def build_knn_graph(
        data: np.ndarray,
        k: int,
        metric: str = 'euclidean'
    ) -> np.ndarray:
        n_samples = data.shape[0]
        adj_matrix = np.zeros((n_samples, n_samples))
        
        if metric == 'euclidean':
            from scipy.spatial.distance import cdist
            distances = cdist(data, data, metric='euclidean')
        elif metric == 'cosine':
            from scipy.spatial.distance import cdist
            distances = cdist(data, data, metric='cosine')
        else:
            from scipy.spatial.distance import cdist
            distances = cdist(data, data, metric=metric)
        
        for i in range(n_samples):
            neighbors = np.argsort(distances[i])[1:k+1]
            adj_matrix[i, neighbors] = 1.0
        
        adj_matrix = (adj_matrix + adj_matrix.T) / 2
        adj_matrix[adj_matrix > 0] = 1.0
        
        return adj_matrix


class DynamicGraphBuilder(GraphBuilder):
    def __init__(
        self,
        n_nodes: int,
        edge_method: str = 'mutual_info',
        threshold: float = 0.1,
        update_rate: float = 0.1,
        **kwargs
    ):
        super().__init__(n_nodes, edge_method, threshold, **kwargs)
        self.update_rate = update_rate
        self.history_adjacency = []
        self.history_weights = []
        
        self.initial_adjacency = None
        self.initial_weights = None
        self.initial_physical_connections = None

    def build_initial_graph(
        self,
        data: np.ndarray,
        physical_connections: Optional[Dict[Tuple[int, int], float]] = None,
        edge_method: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.initial_physical_connections = physical_connections
        
        adjacency = self.build_from_data(
            data, 
            edge_method=edge_method,
            physical_couplings=physical_connections
        )
        
        self.initial_adjacency = self.adjacency_matrix.copy()
        self.initial_weights = self.edge_weights.copy()
        
        return self.initial_adjacency, self.initial_weights

    def update_graph(
        self,
        new_data: np.ndarray,
        edge_method: Optional[str] = None,
        preserve_physical_connections: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.adjacency_matrix is not None:
            self.history_adjacency.append(self.adjacency_matrix.copy())
            self.history_weights.append(self.edge_weights.copy())
        
        new_adj = self.build_from_data(new_data, edge_method=edge_method)
        new_weights = self.edge_weights.copy()
        
        if preserve_physical_connections and self.initial_physical_connections is not None:
            for (i, j), weight in self.initial_physical_connections.items():
                if 0 <= i < self.n_nodes and 0 <= j < self.n_nodes:
                    new_adj[i, j] = 1.0
                    new_adj[j, i] = 1.0
                    new_weights[i, j] = weight
                    new_weights[j, i] = weight
        
        if self.initial_adjacency is not None and preserve_physical_connections:
            residual_mask = (self.initial_adjacency > 0)
            new_adj = np.maximum(new_adj, self.initial_adjacency * residual_mask)
            
            for i in range(self.n_nodes):
                for j in range(self.n_nodes):
                    if residual_mask[i, j] and self.initial_weights[i, j] > new_weights[i, j]:
                        new_weights[i, j] = self.initial_weights[i, j]
        
        if self.normalize:
            new_weights = self._normalize_weights(new_weights)
        
        self.adjacency_matrix = new_adj
        self.edge_weights = new_weights
        
        return self.adjacency_matrix, self.edge_weights

    def get_initial_physical_adjacency(self) -> Optional[np.ndarray]:
        if self.initial_adjacency is None:
            return None
        
        physical_adj = np.zeros_like(self.initial_adjacency)
        if self.initial_physical_connections:
            for (i, j) in self.initial_physical_connections.keys():
                if 0 <= i < self.n_nodes and 0 <= j < self.n_nodes:
                    physical_adj[i, j] = 1.0
                    physical_adj[j, i] = 1.0
        
        return physical_adj

    def detect_graph_changes(
        self,
        threshold: float = 0.1
    ) -> Dict:
        if len(self.history_adjacency) < 2:
            return {'change_detected': False, 'magnitude': 0.0}
        
        old_adj = self.history_adjacency[-2]
        new_adj = self.history_adjacency[-1]
        
        change_magnitude = np.sum(np.abs(old_adj - new_adj)) / (self.n_nodes ** 2)
        
        return {
            'change_detected': change_magnitude > threshold,
            'magnitude': change_magnitude,
            'threshold': threshold
        }


def compute_pairwise_mutual_info(
    data: np.ndarray,
    bins: int = 10
) -> np.ndarray:
    if data.ndim == 2:
        n_nodes = data.shape[1]
        mi_matrix = np.zeros((n_nodes, n_nodes))
        
        for i in range(n_nodes):
            for j in range(i, n_nodes):
                mi = GraphBuilder._compute_mutual_info(data[:, i], data[:, j], bins)
                mi_matrix[i, j] = mi
                mi_matrix[j, i] = mi
        
        return mi_matrix
    else:
        raise ValueError("Expected 2D data array")


def build_sensor_graph(
    sensor_data: np.ndarray,
    method: str = 'mutual_info',
    threshold: float = 0.1,
    k_neighbors: Optional[int] = None,
    physical_connections: Optional[Dict[Tuple[int, int], float]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    if sensor_data.ndim == 3:
        n_nodes = sensor_data.shape[2]
    else:
        n_nodes = sensor_data.shape[1]
    
    builder = GraphBuilder(
        n_nodes=n_nodes,
        edge_method=method,
        threshold=threshold,
        k_neighbors=k_neighbors
    )
    
    adjacency = builder.build_from_data(
        sensor_data,
        physical_couplings=physical_connections
    )
    
    return adjacency, builder.edge_weights
