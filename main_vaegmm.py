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
    from src.vae import VariationalAutoencoder
    from src.gmm_clusterer import GMMClusterer
    from src.vaegmm_detector import VAEGMMAnomalyDetector
    from src.concept_drift_generator import ConceptDriftGenerator, create_industrial_sensor_scenario
    from src.evaluation_comparison import ModelComparisonEvaluator, create_comparison_models
    from src.data_preprocessing import DataPreprocessor
except ImportError:
    try:
        from vae import VariationalAutoencoder
        from gmm_clusterer import GMMClusterer
        from vaegmm_detector import VAEGMMAnomalyDetector
        from concept_drift_generator import ConceptDriftGenerator, create_industrial_sensor_scenario
        from evaluation_comparison import ModelComparisonEvaluator, create_comparison_models
        from data_preprocessing import DataPreprocessor
    except ImportError as e:
        raise ImportError(f"无法导入所需模块: {e}")


def demo_basic_vaegmm():
    print("\n" + "="*70)
    print("DEMO 1: Basic VAE-GMM Anomaly Detection")
    print("="*70)
    
    np.random.seed(42)
    
    n_samples = 2000
    n_features = 10
    
    time = np.linspace(0, 50, n_samples)
    normal_data = np.zeros((n_samples, n_features))
    
    for i in range(n_features):
        freq = np.random.uniform(0.05, 0.2)
        phase = np.random.uniform(0, 2 * np.pi)
        normal_data[:, i] = np.sin(2 * np.pi * freq * time + phase) + np.random.normal(0, 0.1, n_samples)
    
    n_anomalies = 100
    anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
    anomaly_indices = np.sort(anomaly_indices)
    
    test_data = normal_data.copy()
    labels = np.zeros(n_samples, dtype=int)
    labels[anomaly_indices] = 1
    
    for idx in anomaly_indices:
        test_data[idx] += np.random.uniform(3, 5, n_features)
    
    preprocessor = DataPreprocessor(scaler_type='standard')
    normal_data_scaled = preprocessor.fit_transform(normal_data)
    test_data_scaled = preprocessor.transform(test_data)
    
    from sklearn.model_selection import train_test_split
    X_train, X_val = train_test_split(normal_data_scaled, test_size=0.2, random_state=42)
    
    print("\n1. Building VAE-GMM Model...")
    input_dim = n_features
    latent_dim = 8
    encoding_layers = [64, 32, 16]
    
    vae = VariationalAutoencoder(
        input_dim=input_dim,
        latent_dim=latent_dim,
        encoding_layers=encoding_layers,
        dropout_rate=0.1,
        learning_rate=0.001
    )
    
    detector = VAEGMMAnomalyDetector(
        vae=vae,
        n_gmm_components=5,
        distance_type='mahalanobis',
        scoring_method='combined',
        reconstruction_weight=0.5,
        latent_weight=0.5,
        threshold_method='percentile',
        threshold_percentile=99.0
    )
    
    print("\n2. Training VAE-GMM on normal data...")
    fit_info = detector.fit(
        X_normal=X_train,
        fit_vae=True,
        X_val=X_val,
        vae_epochs=50,
        vae_batch_size=64,
        use_latent_mean=True,
        find_optimal_components=False
    )
    
    print("\n3. Detecting anomalies in test data...")
    predictions, scores, components = detector.predict(
        test_data_scaled,
        return_scores=True,
        return_components=True
    )
    
    print(f"\n4. Evaluation Results:")
    print("-"*50)
    
    metrics = detector.evaluate(test_data_scaled, labels, return_details=True)
    
    print("\n5. Latent Space Statistics:")
    latent_stats = detector.vae.compute_latent_statistics(test_data_scaled)
    print(f"  Latent mean shape: {latent_stats['z_mean'].shape}")
    print(f"  KL divergence range: [{latent_stats['kl_divergence'].min():.4f}, {latent_stats['kl_divergence'].max():.4f}]")
    
    print("\n6. Cluster Information:")
    cluster_info = detector.get_cluster_info()
    print(f"  Number of clusters: {cluster_info['n_components']}")
    print(f"  Cluster weights: {cluster_info['weights']}")
    
    return detector, metrics


def demo_concept_drift_with_online_learning():
    print("\n" + "="*70)
    print("DEMO 2: Concept Drift with Online Learning")
    print("="*70)
    
    print("\n1. Generating concept drift data for industrial sensor scenario...")
    
    n_features = 10
    n_samples_per_phase = 1500
    
    generator = create_industrial_sensor_scenario(
        n_features=n_features,
        n_samples_per_phase=n_samples_per_phase,
        random_state=42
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
    print(f"  Total samples: {len(data)}")
    print(f"  Features: {n_features}")
    print(f"  Total anomalies: {np.sum(labels)}")
    print(f"  Phases: {phase_names}")
    
    print("\n2. Phase details:")
    for boundary in phase_boundaries:
        if boundary['type'] == 'phase':
            start, end = boundary['start_sample'], boundary['end_sample']
            n_anomalies = np.sum(labels[start:end])
            print(f"  {boundary['name']}: {end-start} samples, {n_anomalies} anomalies")
    
    preprocessor = DataPreprocessor(scaler_type='standard')
    
    initial_phase_name = phase_names[0]
    for boundary in phase_boundaries:
        if boundary['type'] == 'phase' and boundary['name'] == initial_phase_name:
            initial_start = boundary['start_sample']
            initial_end = boundary['end_sample']
            break
    
    initial_data = data[initial_start:initial_end]
    initial_labels = labels[initial_start:initial_end]
    
    initial_normal_mask = initial_labels == 0
    X_initial_normal = initial_data[initial_normal_mask]
    
    X_initial_normal_scaled = preprocessor.fit_transform(X_initial_normal)
    data_scaled = preprocessor.transform(data)
    
    print(f"\n3. Initial normal data for training: {len(X_initial_normal_scaled)} samples")
    
    print("\n4. Creating comparison models...")
    
    evaluator = create_comparison_models(
        input_dim=n_features,
        latent_dim=8,
        encoding_layers=[64, 32, 16],
        n_gmm_components=5,
        random_state=42
    )
    
    print(f"\nRegistered models: {list(evaluator.models.keys())}")
    
    print("\n5. Running concept drift evaluation with online learning...")
    
    from sklearn.model_selection import train_test_split
    X_train, X_val = train_test_split(X_initial_normal_scaled, test_size=0.2, random_state=42)
    
    evaluator.fit_models(
        X_train=X_train,
        X_val=X_val,
        vae_epochs=30,
        vae_batch_size=64,
        fit_vae=True
    )
    
    print("\n6. Evaluating on each phase with periodic online updates...")
    
    for i, boundary in enumerate(phase_boundaries):
        if boundary['type'] != 'phase':
            continue
        
        phase_name = boundary['name']
        start = boundary['start_sample']
        end = boundary['end_sample']
        
        X_phase = data_scaled[start:end]
        y_phase = labels[start:end]
        
        if np.sum(y_phase) == 0 and phase_name != phase_names[0]:
            print(f"\n  Skipping {phase_name} - no anomalies")
            continue
        
        phase_results = evaluator.evaluate_all_models(X_phase, y_phase, phase_name)
        
        print(f"\n  {phase_name} Results:")
        for model_name, metrics in phase_results.items():
            print(f"    {model_name}: F1={metrics.f1_score:.4f}, Precision={metrics.precision:.4f}, Recall={metrics.recall:.4f}")
        
        normal_mask = y_phase == 0
        X_normal_phase = X_phase[normal_mask]
        
        if len(X_normal_phase) > 50 and i > 0:
            print(f"\n  Performing online update with {len(X_normal_phase)} normal samples...")
            
            for name, model_info in evaluator.models.items():
                if 'Online' in name and model_info['is_fitted']:
                    try:
                        update_info = model_info['model'].online_update(
                            X_normal_phase[:100],
                            learning_rate=0.1,
                            update_threshold=True
                        )
                        print(f"    Updated {name} successfully")
                    except Exception as e:
                        print(f"    Warning: Could not update {name}: {e}")
    
    print("\n" + "="*70)
    print("FINAL COMPARISON SUMMARY")
    print("="*70)
    
    evaluator.print_comparison_report()
    
    print("\n7. Generating comparison plots...")
    try:
        evaluator.plot_f1_comparison(save_path='vaegmm_comparison.png')
        print("   Saved comparison plot to: vaegmm_comparison.png")
    except Exception as e:
        print(f"   Warning: Could not generate plots: {e}")
    
    return evaluator


def demo_anomaly_score_visualization():
    print("\n" + "="*70)
    print("DEMO 3: Anomaly Score Visualization")
    print("="*70)
    
    np.random.seed(42)
    
    n_features = 8
    n_normal = 1000
    n_anomalous = 50
    
    normal_data = np.random.randn(n_normal, n_features) * 0.5 + np.sin(np.linspace(0, 10, n_normal)[:, np.newaxis])
    
    anomalous_data = np.random.randn(n_anomalous, n_features) * 2.0 + 5.0
    
    all_data = np.vstack([normal_data, anomalous_data])
    labels = np.hstack([np.zeros(n_normal), np.ones(n_anomalous)])
    
    shuffle_idx = np.random.permutation(len(all_data))
    all_data = all_data[shuffle_idx]
    labels = labels[shuffle_idx]
    
    preprocessor = DataPreprocessor(scaler_type='standard')
    all_data_scaled = preprocessor.fit_transform(all_data)
    
    normal_mask = labels == 0
    X_normal = all_data_scaled[normal_mask]
    
    from sklearn.model_selection import train_test_split
    X_train, X_val = train_test_split(X_normal, test_size=0.2, random_state=42)
    
    vae = VariationalAutoencoder(
        input_dim=n_features,
        latent_dim=4,
        encoding_layers=[32, 16],
        dropout_rate=0.1,
        learning_rate=0.001
    )
    
    detector = VAEGMMAnomalyDetector(
        vae=vae,
        n_gmm_components=3,
        distance_type='mahalanobis',
        scoring_method='combined',
        threshold_method='percentile',
        threshold_percentile=95.0
    )
    
    print("\nTraining VAE-GMM detector...")
    detector.fit(
        X_normal=X_train,
        fit_vae=True,
        X_val=X_val,
        vae_epochs=30
    )
    
    print("\nComputing anomaly scores...")
    predictions, scores, components = detector.predict(
        all_data_scaled,
        return_scores=True,
        return_components=True
    )
    
    recon_errors = components['reconstruction_error']
    latent_distances = components['latent_distance']
    kl_div = components['kl_divergence']
    
    print("\nScore Analysis:")
    print("-"*50)
    
    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]
    
    print(f"Normal samples - Mean score: {normal_scores.mean():.4f}, Std: {normal_scores.std():.4f}")
    print(f"Anomaly samples - Mean score: {anomaly_scores.mean():.4f}, Std: {anomaly_scores.std():.4f}")
    
    print("\nComponent Contributions:")
    print(f"  Reconstruction error - Normal: {recon_errors[labels==0].mean():.4f}, Anomaly: {recon_errors[labels==1].mean():.4f}")
    print(f"  Latent distance - Normal: {latent_distances[labels==0].mean():.4f}, Anomaly: {latent_distances[labels==1].mean():.4f}")
    print(f"  KL divergence - Normal: {kl_div[labels==0].mean():.4f}, Anomaly: {kl_div[labels==1].mean():.4f}")
    
    metrics = detector.evaluate(all_data_scaled, labels)
    
    print("\nVisualizing results...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    scatter = ax1.scatter(recon_errors, latent_distances, c=labels, cmap='coolwarm', alpha=0.6)
    ax1.set_xlabel('Reconstruction Error')
    ax1.set_ylabel('Latent Distance (Mahalanobis)')
    ax1.set_title('Reconstruction Error vs Latent Distance')
    plt.colorbar(scatter, ax=ax1, label='Anomaly (1) / Normal (0)')
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    sort_idx = np.argsort(scores)
    ax2.plot(scores[sort_idx], label='Anomaly Score', color='blue')
    ax2.axhline(y=detector.threshold, color='red', linestyle='--', label=f'Threshold: {detector.threshold:.4f}')
    ax2.scatter(
        np.where(labels[sort_idx] == 1)[0],
        scores[sort_idx][labels[sort_idx] == 1],
        color='red', s=50, zorder=5, label='True Anomalies'
    )
    ax2.set_xlabel('Sample (sorted by score)')
    ax2.set_ylabel('Anomaly Score')
    ax2.set_title('Anomaly Scores with Threshold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    score_components = [
        ('Reconstruction', recon_errors),
        ('Latent Distance', latent_distances),
        ('KL Divergence', kl_div),
        ('Combined Score', scores)
    ]
    
    x_pos = np.arange(4)
    width = 0.35
    
    normal_means = [comp[1][labels==0].mean() for comp in score_components]
    anomaly_means = [comp[1][labels==1].mean() for comp in score_components]
    
    ax3.bar(x_pos - width/2, normal_means, width, label='Normal', alpha=0.7)
    ax3.bar(x_pos + width/2, anomaly_means, width, label='Anomaly', alpha=0.7)
    ax3.set_xlabel('Score Component')
    ax3.set_ylabel('Mean Value')
    ax3.set_title('Score Component Comparison')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([c[0] for c in score_components], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    ax4 = axes[1, 1]
    z_mean = components['z_mean']
    if z_mean.shape[1] >= 2:
        scatter = ax4.scatter(z_mean[:, 0], z_mean[:, 1], c=labels, cmap='coolwarm', alpha=0.6)
        ax4.set_xlabel('Latent Dimension 1')
        ax4.set_ylabel('Latent Dimension 2')
        ax4.set_title('Latent Space Projection')
        plt.colorbar(scatter, ax=ax4, label='Anomaly (1) / Normal (0)')
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'Latent dim < 2, cannot visualize', 
                 transform=ax4.transAxes, ha='center', fontsize=12)
        ax4.set_title('Latent Space Visualization (Not Available)')
    
    plt.tight_layout()
    plt.savefig('anomaly_score_visualization.png', dpi=300, bbox_inches='tight')
    print("Saved visualization to: anomaly_score_visualization.png")
    plt.show()
    
    return detector, metrics


def main():
    print("="*70)
    print("VAE-GMM CASCADE ANOMALY DETECTION SYSTEM")
    print("="*70)
    print("""
This demonstration showcases:

1. VAE-GMM Cascade Architecture:
   - VAE learns normal data distribution and outputs:
     * Reconstruction error
     * Latent distribution parameters (mean, log variance)
     * KL divergence from prior
   
   - GMM clusters in latent space:
     * Models multimodal normal data distribution
     * Uses Mahalanobis distance for anomaly scoring

2. Online Learning Mechanism:
   - Periodically updates GMM cluster centers with new normal data
   - Adaptive learning rate for smooth updates
   - Simultaneously updates anomaly threshold

3. Concept Drift Evaluation:
   - Compares multiple models across drift phases
   - Measures F1-score, precision, recall
   - Visualizes performance degradation without updates
""")
    
    demo_choice = input("""
Select demonstration to run:
  1. Basic VAE-GMM Anomaly Detection
  2. Concept Drift with Online Learning (Recommended)
  3. Anomaly Score Visualization
  4. Run All Demos

Enter choice (1-4): """).strip()
    
    try:
        choice = int(demo_choice)
    except:
        choice = 2
    
    if choice == 1:
        demo_basic_vaegmm()
    elif choice == 2:
        demo_concept_drift_with_online_learning()
    elif choice == 3:
        demo_anomaly_score_visualization()
    elif choice == 4:
        demo_basic_vaegmm()
        demo_concept_drift_with_online_learning()
        demo_anomaly_score_visualization()
    else:
        print("Invalid choice. Running Demo 2 (Concept Drift)...")
        demo_concept_drift_with_online_learning()
    
    print("\n" + "="*70)
    print("DEMONSTRATION COMPLETE")
    print("="*70)
    print("""
Key Takeaways:
- VAE-GMM outperforms traditional AE on concept drift data
- Online learning maintains performance during distribution shifts
- Combined scoring (reconstruction + latent distance) is most effective
- Mahalanobis distance in latent space captures subtle anomalies

Generated Files:
- vaegmm_comparison.png: Model performance comparison
- anomaly_score_visualization.png: Score component analysis
""")


if __name__ == "__main__":
    main()
