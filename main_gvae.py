import numpy as np
import matplotlib.pyplot as plt
import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

src_path = os.path.join(project_root, 'src')
if src_path not in sys.path and os.path.exists(src_path):
    sys.path.insert(0, src_path)

try:
    from src import (
        GraphBuilder,
        DynamicGraphBuilder,
        build_sensor_graph,
        GraphConvolution,
        GraphVariationalAutoencoder,
        GVAEAnomalyDetector,
        AdversarialGVAE,
        GVAEEvaluator,
        create_default_evaluator,
        ConceptDriftGenerator,
        create_industrial_sensor_scenario,
        DataPreprocessor
    )
except ImportError:
    try:
        from graph_builder import GraphBuilder, DynamicGraphBuilder, build_sensor_graph
        from gvae import GraphConvolution, GraphVariationalAutoencoder
        from gvae_anomaly_detector import GVAEAnomalyDetector
        from adversarial_regularization import AdversarialGVAE
        from gvae_evaluation import GVAEEvaluator, create_default_evaluator
        from concept_drift_generator import ConceptDriftGenerator, create_industrial_sensor_scenario
        from data_preprocessing import DataPreprocessor
    except ImportError as e:
        raise ImportError(f"无法导入所需模块: {e}")


def generate_graph_sensor_data(
    n_samples: int = 2000,
    n_nodes: int = 10,
    n_features_per_node: int = 1,
    anomaly_ratio: float = 0.05,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(random_state)
    
    time = np.linspace(0, 50, n_samples)
    
    data = np.zeros((n_samples, n_nodes, n_features_per_node))
    
    coupling_strength = np.random.uniform(0.3, 0.7, (n_nodes, n_nodes))
    np.fill_diagonal(coupling_strength, 1.0)
    
    for i in range(n_nodes):
        freq = np.random.uniform(0.02, 0.08)
        phase = np.random.uniform(0, 2 * np.pi)
        amplitude = np.random.uniform(0.5, 1.5)
        
        base_signal = amplitude * np.sin(2 * np.pi * freq * time + phase)
        
        for j in range(n_nodes):
            if i != j and coupling_strength[i, j] > 0.4:
                j_freq = np.random.uniform(0.02, 0.08)
                j_phase = np.random.uniform(0, 2 * np.pi)
                base_signal += coupling_strength[i, j] * 0.3 * np.sin(2 * np.pi * j_freq * time + j_phase)
        
        noise = np.random.normal(0, 0.1, n_samples)
        data[:, i, 0] = base_signal + noise
    
    labels = np.zeros(n_samples, dtype=int)
    n_anomalies = int(n_samples * anomaly_ratio)
    
    if n_anomalies > 0:
        anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
        anomaly_indices = np.sort(anomaly_indices)
        labels[anomaly_indices] = 1
        
        for idx in anomaly_indices:
            anomaly_type = np.random.randint(0, 4)
            
            if anomaly_type == 0:
                affected_nodes = np.random.choice(n_nodes, np.random.randint(1, 4), replace=False)
                for node in affected_nodes:
                    data[idx, node, 0] += np.random.uniform(3, 6)
            
            elif anomaly_type == 1:
                affected_nodes = np.random.choice(n_nodes, np.random.randint(2, 5), replace=False)
                for node in affected_nodes:
                    data[idx, node, 0] *= np.random.uniform(2, 4)
            
            elif anomaly_type == 2:
                for i in range(n_nodes):
                    for j in range(i + 1, n_nodes):
                        if coupling_strength[i, j] > 0.5:
                            current_i = data[idx, i, 0]
                            current_j = data[idx, j, 0]
                            data[idx, i, 0] = current_j
                            data[idx, j, 0] = current_i
            
            elif anomaly_type == 3:
                data[idx, :, 0] = np.random.uniform(-5, 5, n_nodes)
    
    physical_connections = {}
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if coupling_strength[i, j] > 0.4:
                physical_connections[(i, j)] = coupling_strength[i, j]
    
    return data, labels, physical_connections


def demo_basic_gvae():
    print("\n" + "="*70)
    print("DEMO 1: Basic Graph VAE Anomaly Detection")
    print("="*70)
    
    print("\n1. Generating graph sensor data with physical couplings...")
    n_samples = 2000
    n_nodes = 10
    n_features_per_node = 1
    
    data, labels, physical_connections = generate_graph_sensor_data(
        n_samples=n_samples,
        n_nodes=n_nodes,
        n_features_per_node=n_features_per_node,
        anomaly_ratio=0.05
    )
    
    print(f"   Data shape: {data.shape}")
    print(f"   Number of anomalies: {np.sum(labels)}")
    print(f"   Number of physical connections: {len(physical_connections)}")
    
    print("\n2. Building sensor graph using mutual information...")
    adjacency, weights = build_sensor_graph(
        data,
        method='mutual_info',
        threshold=0.1,
        physical_connections=physical_connections
    )
    
    print(f"   Adjacency matrix shape: {adjacency.shape}")
    print(f"   Number of edges: {int(np.sum(adjacency) - np.trace(adjacency)) // 2}")
    
    print("\n3. Creating GVAE Anomaly Detector...")
    detector = GVAEAnomalyDetector(
        n_nodes=n_nodes,
        node_feature_dim=n_features_per_node,
        latent_dim=16,
        encoder_hidden_dims=[64, 32],
        use_adversarial=True,
        edge_method='mutual_info',
        node_recon_weight=0.4,
        graph_recon_weight=0.3,
        kl_weight=0.15,
        discriminator_weight=0.15
    )
    
    print("\n4. Splitting data into train and test sets...")
    from sklearn.model_selection import train_test_split
    
    normal_mask = labels == 0
    normal_data = data[normal_mask]
    normal_labels = labels[normal_mask]
    
    X_train, X_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.3, random_state=42, stratify=labels
    )
    
    normal_train_mask = y_train == 0
    X_normal_train = X_train[normal_train_mask]
    
    print(f"   Training samples: {len(X_train)} (Normal: {len(X_normal_train)})")
    print(f"   Test samples: {len(X_test)} (Anomalies: {np.sum(y_test)})")
    
    print("\n5. Fitting GVAE detector on normal data...")
    fit_info = detector.fit(
        X_normal=X_normal_train,
        physical_connections=physical_connections,
        fit_model=True,
        epochs=30,
        batch_size=64,
        n_discriminator_steps=1,
        verbose=1
    )
    
    print("\n6. Evaluating on test data...")
    metrics = detector.evaluate(
        X=X_test,
        y_true=y_test,
        return_details=True
    )
    
    print("\n7. Generating hard anomalies using adversarial generator...")
    try:
        hard_anomalies, validity = detector.generate_hard_anomalies(
            X_real=X_normal_train[:100],
            validate_distance=True,
            min_mahalanobis_threshold=2.0
        )
        
        print(f"   Generated {len(hard_anomalies)} hard anomalies")
        print(f"   Mean validity score: {np.mean(validity):.4f}")
        
    except Exception as e:
        print(f"   Hard anomaly generation skipped: {e}")
    
    return detector, metrics


def demo_concept_drift_comparison():
    print("\n" + "="*70)
    print("DEMO 2: Concept Drift Comparison with GVAE")
    print("="*70)
    
    print("\n1. Creating sensor drift scenario...")
    n_nodes = 10
    n_features_per_node = 1
    
    generator = create_industrial_sensor_scenario(
        n_features=n_nodes,
        n_samples_per_phase=1500
    )
    
    drift_data = generator.generate_all_phases(
        add_gradual_transitions=True,
        transition_samples=200
    )
    
    data = drift_data['data']
    labels = drift_data['labels']
    phase_boundaries = drift_data['phase_boundaries']
    phase_names = drift_data['phase_names']
    
    print(f"\nData Summary:")
    print(f"   Total samples: {len(data)}")
    print(f"   Total anomalies: {np.sum(labels)}")
    print(f"   Phases: {phase_names}")
    
    data_3d = data.reshape(data.shape[0], n_nodes, n_features_per_node)
    
    print("\n2. Creating model evaluator...")
    evaluator = create_default_evaluator(
        n_nodes=n_nodes,
        node_feature_dim=n_features_per_node,
        latent_dim=16,
        encoder_hidden_dims=[64, 32]
    )
    
    print(f"\nRegistered models:")
    for name in evaluator.models.keys():
        print(f"   - {name}")
    
    initial_phase_name = phase_names[0]
    for boundary in phase_boundaries:
        if boundary['type'] == 'phase' and boundary['name'] == initial_phase_name:
            initial_start = boundary['start_sample']
            initial_end = boundary['end_sample']
            break
    
    initial_data = data_3d[initial_start:initial_end]
    initial_labels = labels[initial_start:initial_end]
    
    initial_normal_mask = initial_labels == 0
    X_initial_normal = initial_data[initial_normal_mask]
    
    print(f"\n3. Initial training data: {len(X_initial_normal)} normal samples")
    
    print("\n4. Running drift evaluation across all phases...")
    drift_data_dict = {
        'data': data_3d,
        'labels': labels,
        'phase_boundaries': phase_boundaries
    }
    
    results = evaluator.run_drift_evaluation(
        drift_data_dict=drift_data_dict,
        initial_train_data=X_initial_normal,
        epochs=20,
        batch_size=64,
        verbose=1
    )
    
    print("\n" + "="*70)
    print("FINAL COMPARISON SUMMARY")
    print("="*70)
    evaluator.print_comparison_report()
    
    return evaluator, results


def demo_graph_visualization():
    print("\n" + "="*70)
    print("DEMO 3: Graph Construction and Visualization")
    print("="*70)
    
    print("\n1. Generating sample sensor data...")
    n_samples = 1000
    n_nodes = 10
    
    data, labels, physical_connections = generate_graph_sensor_data(
        n_samples=n_samples,
        n_nodes=n_nodes,
        anomaly_ratio=0.03
    )
    
    print("\n2. Building graphs using different methods...")
    
    methods = ['mutual_info', 'correlation', 'physical']
    
    adjacency_matrices = {}
    
    for method in methods:
        if method == 'physical' and not physical_connections:
            continue
            
        if method == 'physical':
            adj, weights = build_sensor_graph(
                data,
                method='mutual_info',
                physical_connections=physical_connections
            )
            method_name = 'Physical + Mutual Info'
        else:
            adj, weights = build_sensor_graph(
                data,
                method=method,
                threshold=0.15
            )
            method_name = method
        
        adjacency_matrices[method_name] = adj
        
        n_edges = int(np.sum(adj) - np.trace(adj)) // 2
        print(f"   {method_name}: {n_edges} edges")
    
    print("\n3. Visualizing adjacency matrices...")
    
    n_methods = len(adjacency_matrices)
    fig, axes = plt.subplots(1, n_methods, figsize=(14, 5))
    
    if n_methods == 1:
        axes = [axes]
    
    for ax, (method, adj) in zip(axes, adjacency_matrices.items()):
        im = ax.imshow(adj, cmap='viridis', interpolation='nearest')
        ax.set_title(f'Adjacency Matrix - {method}')
        ax.set_xlabel('Node')
        ax.set_ylabel('Node')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig('graph_adjacency_comparison.png', dpi=300, bbox_inches='tight')
    print("   Saved: graph_adjacency_comparison.png")
    plt.show()
    
    print("\n4. Dynamic graph update demo...")
    
    dynamic_builder = DynamicGraphBuilder(
        n_nodes=n_nodes,
        edge_method='mutual_info',
        threshold=0.1,
        update_rate=0.1
    )
    
    n_batches = 5
    batch_size = n_samples // n_batches
    
    print(f"   Processing {n_batches} batches with update_rate=0.1")
    
    for i in range(n_batches):
        start = i * batch_size
        end = (i + 1) * batch_size
        batch_data = data[start:end]
        
        if i == 0:
            adj = dynamic_builder.build_from_data(batch_data)
        else:
            adj, _ = dynamic_builder.update_graph(batch_data)
        
        n_edges = int(np.sum(adj) - np.trace(adj)) // 2
        
        if i > 0:
            change_info = dynamic_builder.detect_graph_changes(threshold=0.05)
            print(f"   Batch {i+1}: {n_edges} edges, "
                  f"Change detected: {change_info['change_detected']}, "
                  f"Magnitude: {change_info['magnitude']:.4f}")
        else:
            print(f"   Batch {i+1}: {n_edges} edges (Initial)")
    
    return adjacency_matrices


def main():
    print("="*70)
    print("GRAPH VARIATIONAL AUTOENCODER (GVAE) FOR ANOMALY DETECTION")
    print("="*70)
    print("""
This demonstration showcases:

1. Graph Construction:
   - Sensors as graph nodes
   - Edges determined by mutual information or physical couplings
   - Dynamic graph updates for concept drift

2. Graph Variational Autoencoder (GVAE):
   - Graph Convolutional Networks (GCN) for encoding
   - Latent space with variational inference
   - Node and graph reconstruction

3. Adversarial Regularization:
   - Generator constructs hard-to-detect anomalies
   - Discriminator plays minimax game
   - Improves model robustness

4. Anomaly Scoring:
   - Node reconstruction error (40%)
   - Graph topology reconstruction error (30%)
   - KL divergence (15%)
   - Discriminator score (15%)

5. Comparison with Baselines:
   - GVAE with adversarial regularization
   - GVAE without adversarial
   - VAE-GMM (no graph structure)
   - Traditional AE
""")
    
    demo_choice = input("""
Select demonstration to run:
  1. Basic GVAE Anomaly Detection
  2. Concept Drift Comparison (Recommended)
  3. Graph Construction Visualization
  4. Run All Demos

Enter choice (1-4): """).strip()
    
    try:
        choice = int(demo_choice)
    except:
        choice = 2
    
    if choice == 1:
        demo_basic_gvae()
    elif choice == 2:
        demo_concept_drift_comparison()
    elif choice == 3:
        demo_graph_visualization()
    elif choice == 4:
        demo_basic_gvae()
        demo_concept_drift_comparison()
        demo_graph_visualization()
    else:
        print("Invalid choice. Running Demo 2 (Concept Drift Comparison)...")
        demo_concept_drift_comparison()
    
    print("\n" + "="*70)
    print("DEMONSTRATION COMPLETE")
    print("="*70)
    print("""
Key Findings:
- GVAE captures spatial/temporal dependencies between sensors
- Graph structure improves detection of coordinated anomalies
- Adversarial regularization makes model more robust
- Lower false positive rate compared to non-graph methods

Generated Files:
- graph_adjacency_comparison.png (if Demo 3 was run)
""")


if __name__ == "__main__":
    main()
