import tensorflow as tf
import numpy as np
import pandas as pd
import pickle
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import warnings
warnings.filterwarnings('ignore')

class FraudModelTester:
    """欺诈检测模型测试类"""
    
    def __init__(self, model_path=None, weights_path=None):
        self.model = None
        self.preprocessor = None
        self.test_data = None
        self.test_labels = None
        self.model_name = None  # 新增属性
        
        if model_path and os.path.exists(model_path):
            self.model_name = os.path.basename(model_path)  # 记录模型文件名
            self.load_model(model_path)
        elif weights_path and os.path.exists(weights_path):
            self.model_name = os.path.basename(weights_path)  # 记录权重文件名
            self.load_model_weights(weights_path)
    
    def load_model(self, model_path):
        """加载完整模型"""
        try:
            self.model = tf.keras.models.load_model(model_path)
            print(f"Model loaded successfully from: {model_path}")
            self.model.summary()
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def load_model_weights(self, weights_path):
        """加载模型权重"""
        try:
            with open(weights_path, 'rb') as f:
                weights = pickle.load(f)
            
            # 创建模型架构
            self.model = self.create_model_architecture()
            self.model.set_weights(weights)
            print(f"Model weights loaded successfully from: {weights_path}")
            
        except Exception as e:
            print(f"Error loading model weights: {e}")
    
    def create_model_architecture(self, feature_dim=10):
        """创建模型架构（与训练时保持一致）"""
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation='relu', input_shape=(feature_dim,)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        return model
    
    def load_test_data(self, file_path):
        """加载测试数据"""
        try:
            if file_path.endswith('.xlsx'):
                df = pd.read_excel(file_path)
            elif file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            else:
                raise ValueError("Unsupported file format. Use .xlsx or .csv")
            
            print(f"Test data loaded: {df.shape}")
            print(f"Columns: {df.columns.tolist()}")
            
            # 数据清洗
            df = self.clean_data(df)
            
            # 分离特征和标签
            target_cols = ['isFraud', 'isFlaggedFraud']
            available_target = [col for col in target_cols if col in df.columns]
            
            if not available_target:
                raise ValueError(f"No target column found. Expected one of: {target_cols}")
            
            target_col = available_target[0]
            
            # 删除不需要的列
            cols_to_drop = ['nameOrig', 'nameDest'] + available_target
            X = df.drop([col for col in cols_to_drop if col in df.columns], axis=1)
            y = df[target_col]
            
            # 创建预处理器
            self.preprocessor = self.create_preprocessor(X)
            
            # 预处理数据
            self.test_data = self.preprocessor.fit_transform(X)
            self.test_labels = y.values
            
            print(f"Test data preprocessed: {self.test_data.shape}")
            print(f"Target distribution: {np.bincount(self.test_labels)}")
            
            return True
            
        except Exception as e:
            print(f"Error loading test data: {e}")
            return False
    
    def clean_data(self, df):
        """数据清洗"""
        # 处理缺失值
        df = df.dropna()
        
        # 处理异常值
        balance_cols = ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
        for col in balance_cols:
            if col in df.columns:
                df[col] = df[col].clip(lower=0)
        
        # 处理异常金额
        if 'amount' in df.columns:
            df = df[df['amount'] > 0]
        
        return df
    
    def create_preprocessor(self, df):
        """创建特征预处理器"""
        categorical_features = ['type']
        numerical_features = [
            'step', 'amount', 'oldbalanceOrg', 'newbalanceOrig',
            'oldbalanceDest', 'newbalanceDest'
        ]
        
        # 检查特征是否存在
        available_categorical = [col for col in categorical_features if col in df.columns]
        available_numerical = [col for col in numerical_features if col in df.columns]
        
        transformers = []
        if available_numerical:
            transformers.append(('num', StandardScaler(), available_numerical))
        if available_categorical:
            transformers.append(('cat', OneHotEncoder(drop='first', sparse_output=False), available_categorical))
        
        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='drop'
        )
        return preprocessor
    
    def generate_synthetic_test_data(self, n_samples=500):
        """生成合成测试数据"""
        print("Generating synthetic test data...")
        
        # 生成特征（与训练时保持一致）
        X = np.random.rand(n_samples, 10)
        
        # 生成不平衡的标签
        fraud_ratio = 0.15  # 测试集中稍高的欺诈比例
        y = np.random.choice([0, 1], size=n_samples, p=[1-fraud_ratio, fraud_ratio])
        
        self.test_data = X
        self.test_labels = y
        
        print(f"Synthetic test data generated: {X.shape}")
        print(f"Target distribution: {np.bincount(y)}")
        
        return True
    
    def evaluate_model(self, threshold=0.5):
        """评估模型性能"""
        if self.model is None:
            print("No model loaded!")
            return None
        
        if self.test_data is None:
            print("No test data available!")
            return None
        
        # 预测
        predictions_prob = self.model.predict(self.test_data, verbose=0)
        predictions = (predictions_prob > threshold).astype(int).flatten()
        
        # 计算基本指标
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        accuracy = accuracy_score(self.test_labels, predictions)
        precision = precision_score(self.test_labels, predictions, zero_division=0)
        recall = recall_score(self.test_labels, predictions, zero_division=0)
        f1 = f1_score(self.test_labels, predictions, zero_division=0)
        
        # 计算AUC
        try:
            auc = roc_auc_score(self.test_labels, predictions_prob.flatten())
        except:
            auc = 0.0
        
        results = {
            'model_name': self.model_name,  # 新增：附加模型名称
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'predictions': predictions,
            'predictions_prob': predictions_prob.flatten()
        }
        
        # 打印结果
        print("\n=== Model Evaluation Results ===")
        print(f"Model Name: {self.model_name}")  # 新增显示
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"AUC:       {auc:.4f}")
        
        # 分类报告
        print("\n=== Classification Report ===")
        print(classification_report(self.test_labels, predictions, 
                                  target_names=['Normal', 'Fraud']))
        
        return results
    
    def plot_confusion_matrix(self, predictions):
        """绘制混淆矩阵"""
        cm = confusion_matrix(self.test_labels, predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Fraud'],
                   yticklabels=['Normal', 'Fraud'])
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.show()
        
        return cm
    
    def plot_roc_curve(self, predictions_prob):
        """绘制ROC曲线"""
        fpr, tpr, thresholds = roc_curve(self.test_labels, predictions_prob)
        auc = roc_auc_score(self.test_labels, predictions_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC Curve (AUC = {auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
    def plot_prediction_distribution(self, predictions_prob):
        """绘制预测概率分布"""
        plt.figure(figsize=(12, 5))
        
        # 正常交易的预测概率分布
        plt.subplot(1, 2, 1)
        normal_probs = predictions_prob[self.test_labels == 0]
        plt.hist(normal_probs, bins=30, alpha=0.7, color='blue', 
                label=f'Normal (n={len(normal_probs)})')
        plt.xlabel('Prediction Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Distribution - Normal Transactions')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 欺诈交易的预测概率分布
        plt.subplot(1, 2, 2)
        fraud_probs = predictions_prob[self.test_labels == 1]
        plt.hist(fraud_probs, bins=30, alpha=0.7, color='red',
                label=f'Fraud (n={len(fraud_probs)})')
        plt.xlabel('Prediction Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Distribution - Fraud Transactions')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def threshold_analysis(self, predictions_prob):
        """阈值分析"""
        thresholds = np.arange(0.1, 1.0, 0.05)
        metrics = []
        
        for threshold in thresholds:
            preds = (predictions_prob > threshold).astype(int)
            
            from sklearn.metrics import precision_score, recall_score, f1_score
            precision = precision_score(self.test_labels, preds, zero_division=0)
            recall = recall_score(self.test_labels, preds, zero_division=0)
            f1 = f1_score(self.test_labels, preds, zero_division=0)
            
            metrics.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            })
        
        # 转换为DataFrame便于分析
        df_metrics = pd.DataFrame(metrics)
        
        # 绘制阈值分析图
        plt.figure(figsize=(10, 6))
        plt.plot(df_metrics['threshold'], df_metrics['precision'], 'b-', label='Precision')
        plt.plot(df_metrics['threshold'], df_metrics['recall'], 'r-', label='Recall')
        plt.plot(df_metrics['threshold'], df_metrics['f1_score'], 'g-', label='F1-Score')
        plt.xlabel('Threshold')
        plt.ylabel('Score')
        plt.title('Threshold Analysis')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        
        # 找到最佳阈值
        best_f1_idx = df_metrics['f1_score'].idxmax()
        best_threshold = df_metrics.loc[best_f1_idx, 'threshold']
        best_f1 = df_metrics.loc[best_f1_idx, 'f1_score']
        
        print(f"\nBest threshold for F1-Score: {best_threshold:.3f} (F1 = {best_f1:.4f})")
        
        return df_metrics, best_threshold
    
    def save_results(self, results, output_dir='test_results'):
        """保存测试结果"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存评估结果
        results_file = os.path.join(output_dir, f'evaluation_results_{timestamp}.json')
        
        # 将numpy数组转换为列表以便JSON序列化
        json_results = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                json_results[key] = value.tolist()
            else:
                json_results[key] = value
        
        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"Results saved to: {results_file}")
        return results_file

def load_training_metrics(metrics_file):
    """加载训练指标"""
    try:
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        return metrics
    except Exception as e:
        print(f"Error loading metrics: {e}")
        return None

def plot_training_history(metrics):
    """绘制训练历史"""
    if not metrics:
        print("No metrics available")
        return
    
    df = pd.DataFrame(metrics)
    
    plt.figure(figsize=(15, 10))
    
    # 准确率
    plt.subplot(2, 3, 1)
    plt.plot(df['round'], df['accuracy'], 'b-', label='Accuracy')
    plt.xlabel('Round')
    plt.ylabel('Accuracy')
    plt.title('Training Accuracy')
    plt.grid(True)
    plt.legend()
    
    # 精确率
    plt.subplot(2, 3, 2)
    plt.plot(df['round'], df['precision'], 'r-', label='Precision')
    plt.xlabel('Round')
    plt.ylabel('Precision')
    plt.title('Training Precision')
    plt.grid(True)
    plt.legend()
    
    # 召回率
    plt.subplot(2, 3, 3)
    plt.plot(df['round'], df['recall'], 'g-', label='Recall')
    plt.xlabel('Round')
    plt.ylabel('Recall')
    plt.title('Training Recall')
    plt.grid(True)
    plt.legend()
    
    # F1分数
    plt.subplot(2, 3, 4)
    plt.plot(df['round'], df['f1_score'], 'm-', label='F1-Score')
    plt.xlabel('Round')
    plt.ylabel('F1-Score')
    plt.title('Training F1-Score')
    plt.grid(True)
    plt.legend()
    
    # 损失
    plt.subplot(2, 3, 5)
    plt.plot(df['round'], df['loss'], 'orange', label='Loss')
    plt.xlabel('Round')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.grid(True)
    plt.legend()
    
    # 参与客户端数量
    plt.subplot(2, 3, 6)
    plt.plot(df['round'], df['num_clients'], 'purple', label='Clients')
    plt.xlabel('Round')
    plt.ylabel('Number of Clients')
    plt.title('Participating Clients')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.show()

def main():
    """主测试函数"""
    print("=== Fraud Detection Model Testing ===")
    
    # 查找模型文件
    model_dir = 'models'
    model_files = []
    weights_files = []
    
    if os.path.exists(model_dir):
        for file in os.listdir(model_dir):
            if file.endswith('.h5') and 'final' in file:
                model_files.append(os.path.join(model_dir, file))
            elif file.endswith('.pkl') and 'weights' in file:
                weights_files.append(os.path.join(model_dir, file))
    
    # 选择模型
    model_path = None
    weights_path = None
    
    if model_files:
        model_path = sorted(model_files)[-1]  # 选择最新的模型
        print(f"Found model: {model_path}")
    elif weights_files:
        weights_path = sorted(weights_files)[-1]  # 选择最新的权重
        print(f"Found weights: {weights_path}")
    else:
        print("No trained model found. Creating a fresh model for testing...")
    
    # 创建测试器
    tester = FraudModelTester(model_path=model_path, weights_path=weights_path)
    
    # 加载测试数据
    test_data_path = input("Enter test data path (or press Enter to use synthetic data): ").strip()
    
    if test_data_path and os.path.exists(test_data_path):
        success = tester.load_test_data(test_data_path)
    else:
        print("Using synthetic test data...")
        success = tester.generate_synthetic_test_data()
    
    if not success:
        print("Failed to load test data!")
        return
    
    # 评估模型
    print("\nEvaluating model...")
    results = tester.evaluate_model()
    
    if results is None:
        print("Evaluation failed!")
        return
    
    # 可视化结果
    print("\nGenerating visualizations...")
    
    try:
        # 混淆矩阵
        cm = tester.plot_confusion_matrix(results['predictions'])
        
        # ROC曲线
        tester.plot_roc_curve(results['predictions_prob'])
        
        # 预测分布
        tester.plot_prediction_distribution(results['predictions_prob'])
        
        # 阈值分析
        threshold_df, best_threshold = tester.threshold_analysis(results['predictions_prob'])
        
        # 重新评估使用最佳阈值
        print(f"\nRe-evaluating with best threshold ({best_threshold:.3f})...")
        best_results = tester.evaluate_model(threshold=best_threshold)
        
    except Exception as e:
        print(f"Error in visualization: {e}")
    
    # 保存结果
    tester.save_results(results)
    
    # 加载并显示训练历史（如果有）
    metrics_files = []
    if os.path.exists(model_dir):
        for file in os.listdir(model_dir):
            if file.startswith('training_metrics') and file.endswith('.json'):
                metrics_files.append(os.path.join(model_dir, file))
    
    if metrics_files:
        latest_metrics = sorted(metrics_files)[-1]
        print(f"\nLoading training history from: {latest_metrics}")
        training_metrics = load_training_metrics(latest_metrics)
        if training_metrics:
            plot_training_history(training_metrics)
    
    print("\n=== Testing Completed ===")

if __name__ == "__main__":
    main()