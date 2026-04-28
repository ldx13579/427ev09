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
    from src import DataPreprocessor, StackedAutoencoder, AnomalyDetector, Trainer
except ImportError:
    try:
        from data_preprocessing import DataPreprocessor
        from autoencoder import StackedAutoencoder
        from anomaly_detector import AnomalyDetector
        from train import Trainer
    except ImportError as e:
        raise ImportError(
            f"无法导入所需模块。请确保在项目根目录运行脚本，或src包存在于Python路径中。\n"
            f"当前工作目录: {os.getcwd()}\n"
            f"项目根目录: {project_root}\n"
            f"错误信息: {e}"
        )


def generate_synthetic_sensor_data(
    n_samples: int = 10000,
    n_features: int = 10,
    anomaly_ratio: float = 0.05,
    random_state: int = 42
):
    np.random.seed(random_state)
    
    time = np.linspace(0, 100, n_samples)
    normal_data = np.zeros((n_samples, n_features))
    
    for i in range(n_features):
        freq = np.random.uniform(0.1, 1.0)
        phase = np.random.uniform(0, 2 * np.pi)
        amplitude = np.random.uniform(0.5, 2.0)
        noise = np.random.normal(0, 0.1, n_samples)
        normal_data[:, i] = amplitude * np.sin(2 * np.pi * freq * time + phase) + noise
    
    n_anomalies = int(n_samples * anomaly_ratio)
    anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
    anomaly_indices = np.sort(anomaly_indices)
    
    labels = np.zeros(n_samples, dtype=int)
    labels[anomaly_indices] = 1
    
    anomalous_data = normal_data.copy()
    
    for idx in anomaly_indices:
        anomaly_type = np.random.randint(0, 4)
        
        if anomaly_type == 0:
            anomalous_data[idx] += np.random.uniform(3, 5, n_features)
        elif anomaly_type == 1:
            anomalous_data[idx] -= np.random.uniform(3, 5, n_features)
        elif anomaly_type == 2:
            anomalous_data[idx] *= np.random.uniform(3, 5, n_features)
        elif anomaly_type == 3:
            anomalous_data[idx] = np.random.uniform(-5, 5, n_features)
    
    return normal_data, anomalous_data, labels, anomaly_indices


def main():
    print("=" * 70)
    print("基于堆叠式自编码器的工业传感器异常检测系统")
    print("=" * 70)
    print()
    
    print("步骤1: 生成模拟工业传感器数据")
    print("-" * 50)
    n_samples = 10000
    n_features = 10
    
    normal_data, anomalous_data, labels, anomaly_indices = generate_synthetic_sensor_data(
        n_samples=n_samples,
        n_features=n_features,
        anomaly_ratio=0.05
    )
    
    print(f"正常数据形状: {normal_data.shape}")
    print(f"异常数据形状: {anomalous_data.shape}")
    print(f"异常样本数量: {np.sum(labels)}")
    print(f"异常比例: {np.sum(labels)/len(labels)*100:.2f}%")
    print()
    
    print("步骤2: 数据预处理")
    print("-" * 50)
    preprocessor = DataPreprocessor(scaler_type='standard')
    
    normal_scaled = preprocessor.fit_transform(normal_data)
    anomalous_scaled = preprocessor.transform(anomalous_data)
    
    from sklearn.model_selection import train_test_split
    train_data, val_data = train_test_split(
        normal_scaled, 
        test_size=0.2, 
        random_state=42
    )
    
    print(f"训练集形状: {train_data.shape}")
    print(f"验证集形状: {val_data.shape}")
    print()
    
    print("步骤3: 构建堆叠式自编码器模型")
    print("-" * 50)
    input_dim = n_features
    encoding_layers = [64, 32, 16, 8]
    
    autoencoder = StackedAutoencoder(
        input_dim=input_dim,
        encoding_layers=encoding_layers,
        activation='relu',
        output_activation='linear',
        dropout_rate=0.1,
        learning_rate=0.001
    )
    
    autoencoder.summary()
    print()
    
    print("步骤4: 训练模型")
    print("-" * 50)
    trainer = Trainer(
        model=autoencoder,
        epochs=100,
        batch_size=64,
        patience=15,
        min_delta=1e-5,
        reduce_lr_factor=0.5,
        reduce_lr_patience=5
    )
    
    history = trainer.train(
        x_train=train_data,
        x_val=val_data,
        verbose=1
    )
    print()
    
    print("步骤5: 评估模型性能")
    print("-" * 50)
    metrics = trainer.evaluate(val_data)
    print()
    
    print("步骤6: 训练异常检测器并设定动态阈值")
    print("-" * 50)
    detector = AnomalyDetector(
        model=autoencoder,
        threshold_method='mean_3std',
        std_multiplier=3.0
    )
    
    detector.fit(train_data, error_type='mse')
    print()
    
    print("步骤7: 进行异常检测")
    print("-" * 50)
    predictions, scores = detector.predict(
        anomalous_scaled, 
        error_type='mse', 
        return_scores=True
    )
    
    print(f"检测到的异常数量: {np.sum(predictions)}")
    print()
    
    print("步骤8: 评估检测性能")
    print("-" * 50)
    evaluation_metrics = detector.evaluate(
        data=anomalous_scaled,
        labels=labels,
        error_type='mse'
    )
    print()
    
    print("步骤9: 可视化结果")
    print("-" * 50)
    
    print("绘制训练历史...")
    trainer.plot_training_history(save_path='training_history.png')
    
    print("\n绘制误差分布...")
    detector.plot_error_distribution(
        test_scores=scores,
        test_labels=labels,
        save_path='error_distribution.png'
    )
    
    print("\n绘制异常分数时序图...")
    detector.plot_anomaly_scores(
        scores=scores,
        labels=labels,
        save_path='anomaly_scores.png'
    )
    
    print("\n绘制重构示例...")
    sample_indices = np.random.choice(len(val_data), 5, replace=False)
    original_samples = val_data[sample_indices]
    reconstructed_samples = autoencoder.reconstruct(original_samples)
    
    fig, axes = plt.subplots(5, 2, figsize=(15, 12))
    fig.suptitle('Original vs Reconstructed Samples (Normal Data)', fontsize=16)
    
    for i, (orig, recon) in enumerate(zip(original_samples, reconstructed_samples)):
        axes[i, 0].plot(orig, 'b-', label='Original')
        axes[i, 0].set_title(f'Sample {i+1} - Original')
        axes[i, 0].set_ylabel('Value')
        axes[i, 0].legend()
        axes[i, 0].grid(True, alpha=0.3)
        
        axes[i, 1].plot(recon, 'r-', label='Reconstructed')
        axes[i, 1].set_title(f'Sample {i+1} - Reconstructed')
        axes[i, 1].set_ylabel('Value')
        axes[i, 1].legend()
        axes[i, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('reconstruction_examples.png', dpi=300, bbox_inches='tight')
    print("重构示例图已保存为: reconstruction_examples.png")
    plt.show()
    
    print()
    print("=" * 70)
    print("异常检测流程完成！")
    print("=" * 70)
    print("\n关键参数和结果:")
    print(f"  阈值方法: 均值 + {detector.std_multiplier}倍标准差")
    print(f"  设定阈值: {detector.threshold:.6f}")
    print(f"  检测准确率: {evaluation_metrics['accuracy']:.4f}")
    print(f"  精确率: {evaluation_metrics['precision']:.4f}")
    print(f"  召回率: {evaluation_metrics['recall']:.4f}")
    print(f"  F1分数: {evaluation_metrics['f1_score']:.4f}")
    print(f"  误报率: {evaluation_metrics['false_positive_rate']:.4f}")
    print()
    print("生成的可视化文件:")
    print("  - training_history.png: 训练历史曲线")
    print("  - error_distribution.png: 重构误差分布图")
    print("  - anomaly_scores.png: 异常分数时序图")
    print("  - reconstruction_examples.png: 重构示例图")
    print()
    print("使用提示:")
    print("  1. 可以通过修改 threshold_method 参数尝试不同的阈值设定方法")
    print("  2. 支持的阈值方法: 'mean_3std', 'mean_2std', 'percentile', 'adaptive', 'custom'")
    print("  3. 可以通过 update_threshold() 方法动态调整阈值")
    print("  4. 对于实际数据，替换 generate_synthetic_sensor_data() 为实际数据加载逻辑")


if __name__ == "__main__":
    main()
