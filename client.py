import flwr as fl
import tensorflow as tf
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from typing import List, Tuple, Dict
import sys
import warnings
import os
import pickle
import json
from paillier import PaillierEncryption
# 导入 TensorFlow Addons 以使用 Focal Loss
import tensorflow_addons as tfa

warnings.filterwarnings('ignore')

class EncryptedFraudDetectionClient(fl.client.NumPyClient):
    def __init__(self, client_id: str, paillier_public_key: dict = None):
        self.client_id = client_id
        self.preprocessor = None
        self.feature_dim = None
        
        # 初始化同态加密
        self.paillier = PaillierEncryption(key_size=512)  # 使用较小密钥以提高速度
        self.paillier_public_key = paillier_public_key
        if paillier_public_key:
            self.paillier.public_key = paillier_public_key
        
        # 加载和预处理数据
        self.x_train, self.y_train, self.x_val, self.y_val = self.load_and_preprocess_data()
        
        # 创建模型（在数据预处理后，确保特征维度正确）
        self.model = self.create_model()
        
    def create_model(self) -> tf.keras.Model:
        """创建欺诈检测模型"""
        if self.feature_dim is None:
            raise ValueError("Feature dimension not set. Please load and preprocess data first.")
            
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation='relu', input_shape=(self.feature_dim,)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        # 使用 Focal Loss 替代 binary_crossentropy 以处理类别不平衡
        focal_loss = tfa.losses.SigmoidFocalCrossEntropy(alpha=0.75, gamma=3.5)
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss=focal_loss,
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        )
        return model
    
    def create_preprocessor(self, df):
        """创建特征预处理器"""
        print(f"Available columns: {df.columns.tolist()}")
        
        categorical_features = ['type']
        numerical_features = [
            'step', 'amount', 'oldbalanceOrg', 'newbalanceOrig',
            'oldbalanceDest', 'newbalanceDest'
        ]
        
        available_categorical = [col for col in categorical_features if col in df.columns]
        available_numerical = [col for col in numerical_features if col in df.columns]
        
        print(f"Using categorical features: {available_categorical}")
        print(f"Using numerical features: {available_numerical}")
        
        transformers = []
        if available_numerical:
            transformers.append(('num', StandardScaler(), available_numerical))
        if available_categorical:
            transformers.append(('cat', OneHotEncoder(drop='first', sparse_output=False), available_categorical))
        
        if not transformers:
            raise ValueError("No valid features found for preprocessing")
            
        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='drop'
        )
        return preprocessor
    
    def load_and_preprocess_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """加载和预处理金融交易数据"""
        try:
            file_path_xlsx = f"{self.client_id}.xlsx"
            file_path_csv = f"{self.client_id}.csv"

            if os.path.exists(file_path_xlsx):
                df = pd.read_excel(file_path_xlsx)
            elif os.path.exists(file_path_csv):
                df = pd.read_csv(file_path_csv)
            else:
                print(f"Warning: File {file_path_xlsx} or {file_path_csv} not found. Using synthetic data.")
                return self.generate_synthetic_data()
                
            print(f"Client {self.client_id} loaded data: {df.shape}")
            print(f"Columns: {df.columns.tolist()}")
            
            df = self.clean_data(df)
            
            target_col = 'isFraud'
            if target_col not in df.columns:
                raise ValueError("Column 'isFraud' not found in dataset.")
            
            cols_to_drop = ['nameOrig', 'nameDest', target_col]
            X = df.drop([col for col in cols_to_drop if col in df.columns], axis=1)
            y = df[target_col]
            
            print(f"Features shape: {X.shape}, Target distribution: {y.value_counts().to_dict()}")
            
            self.preprocessor = self.create_preprocessor(X)
            
            x_train, x_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            x_train_processed = self.preprocessor.fit_transform(x_train)
            x_val_processed = self.preprocessor.transform(x_val)
            
            self.feature_dim = x_train_processed.shape[1]
            print(f"Feature dimension after preprocessing: {self.feature_dim}")
            
            return x_train_processed, y_train.values, x_val_processed, y_val.values
            
        except Exception as e:
            print(f"Error loading data: {e}")
            print("Using synthetic data as fallback.")
            return self.generate_synthetic_data()
    
    def clean_data(self, df):
        """数据清洗"""
        df = df.dropna()
        
        balance_cols = ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
        for col in balance_cols:
            if col in df.columns:
                df[col] = df[col].clip(lower=0)
        
        if 'amount' in df.columns:
            df = df[df['amount'] > 0]
        
        return df
    
    def generate_synthetic_data(self):
        """生成合成数据作为备用"""
        print("Generating synthetic fraud detection data...")
        
        n_samples = 1000
        n_features = 10
        
        X = np.random.rand(n_samples, n_features)
        fraud_ratio = 0.1
        y = np.random.choice([0, 1], size=n_samples, p=[1-fraud_ratio, fraud_ratio])
        
        self.feature_dim = n_features
        
        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    def calculate_class_weights(self, y):
        """计算类别权重处理不平衡数据"""
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(y)
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=y
        )
        return dict(zip(classes, class_weights))
    
    def encrypt_parameters(self, parameters: List[np.ndarray]) -> List[List[int]]:
        """加密模型参数"""
        if not self.paillier_public_key:
            print("Warning: No public key available for encryption")
            return parameters
        
        encrypted_params = []
        print(f"Encrypting {len(parameters)} parameter arrays...")
        
        for i, param_array in enumerate(parameters):
            # 展平参数数组
            flat_params = param_array.flatten().astype(float)
            
            # 加密参数
            encrypted_flat = self.paillier.encrypt_vector(flat_params.tolist())
            encrypted_params.append(encrypted_flat)
            
            print(f"Encrypted parameter array {i+1}/{len(parameters)} (shape: {param_array.shape})")
        
        return encrypted_params
    
    def serialize_encrypted_params(self, encrypted_params: List[List[int]], shapes: List[tuple]) -> List[np.ndarray]:
        """序列化加密参数为纯数值类型"""
        try:
            # 将形状信息转换为一维数组
            shape_info = []
            for shape in shapes:
                shape_info.extend(list(shape))
                shape_info.append(-1)  # 使用-1作为分隔符
        
            # 创建形状元数据数组
            metadata = np.array([len(shapes), len(shape_info)], dtype=np.int64)
            shape_array = np.array(shape_info, dtype=np.int64)
        
            # 将加密参数转换为数值数组
            param_arrays = []
            for encrypted_layer in encrypted_params:
                # 将大整数转换为字节，然后转换为int64数组
                layer_bytes = []
                for value in encrypted_layer:
                    # 将每个加密值转换为字节
                    value_bytes = value.to_bytes((value.bit_length() + 7) // 8, byteorder='big')
                    layer_bytes.extend(value_bytes)
                param_arrays.append(np.frombuffer(bytes(layer_bytes), dtype=np.int64))
        
            # 返回序列化后的参数列表
            serialized = [metadata, shape_array] + param_arrays
            
            # 验证序列化结果
            if not all(isinstance(arr, np.ndarray) for arr in serialized):
                print("Warning: Invalid serialization result")
                return None
                
            return serialized
            
        except Exception as e:
            print(f"Error serializing encrypted parameters: {e}")
            return None

    def deserialize_encrypted_params(self, parameters: List[np.ndarray]) -> Tuple[List[List[int]], List[tuple]]:
        """反序列化加密参数"""
        try:
            if not isinstance(parameters, list) or len(parameters) < 2:
                raise ValueError("Invalid parameters format")
            
            # 解析元数据
            num_shapes = int(parameters[0][0])
            shape_len = int(parameters[0][1])
        
            # 解析形状信息
            shape_array = parameters[1][:shape_len]
            shapes = []
            current_shape = []
        
            for value in shape_array:
                if value == -1:
                    if current_shape:
                        shapes.append(tuple(current_shape))
                        current_shape = []
                else:
                    current_shape.append(int(value))
        
            # 解析加密参数
            encrypted_params = []
            for param_array in parameters[2:]:
                # 将int64数组转换回大整数
                encrypted_layer = []
                for value_bytes in param_array.tobytes():
                    value = int.from_bytes(bytes([value_bytes]), byteorder='big')
                    encrypted_layer.append(value)
                encrypted_params.append(encrypted_layer)
        
            # 验证结果
            if not encrypted_params or not shapes:
                raise ValueError("Failed to restore parameters")
            
            return encrypted_params, shapes
        
        except Exception as e:
            print(f"Error deserializing encrypted parameters: {e}")
            return None, None

    def get_parameters(self, config: Dict[str, fl.common.Scalar]) -> List[np.ndarray]:
        """获取模型参数"""
        raw_parameters = self.model.get_weights()
    
        if config.get("encrypt_params", False) and self.paillier_public_key:
            print("Encrypting parameters before sending...")
            # 记录原始形状
            shapes = [param.shape for param in raw_parameters]
            # 加密参数
            encrypted_params = self.encrypt_parameters(raw_parameters)
            # 序列化加密参数
            return self.serialize_encrypted_params(encrypted_params, shapes)
    
        return raw_parameters

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """设置模型参数"""
        try:
            # 检查是否是加密格式
            if len(parameters) > 2 and len(parameters[0]) == 2:
                print("Received encrypted parameters")
                # 反序列化参数
                encrypted_params, shapes = self.deserialize_encrypted_params(parameters)
                if encrypted_params is None:
                    raise ValueError("Failed to deserialize encrypted parameters")
                
                print(f"Restored {len(encrypted_params)} encrypted layers")
                print(f"Parameter shapes: {shapes}")
                return
        
            # 如果是普通参数，直接设置
            self.model.set_weights(parameters)
        
        except Exception as e:
            print(f"Error setting parameters: {e}")
            print("Using existing model parameters")
    
    def fit(self, parameters, config: Dict[str, fl.common.Scalar]) -> Tuple[List[np.ndarray], int, Dict[str, fl.common.Scalar]]:
        """训练模型"""
        try:
            self.set_parameters(parameters)
            
            local_epochs = int(config.get("local_epochs", 5))
            batch_size = int(config.get("batch_size", 32))
            learning_rate = float(config.get("learning_rate", 0.001))
            
            self.model.optimizer.learning_rate = learning_rate
            
            class_weights = self.calculate_class_weights(self.y_train)
            
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor='val_loss', 
                    patience=3, 
                    restore_best_weights=True
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss', 
                    factor=0.5, 
                    patience=2, 
                    min_lr=1e-6
                )
            ]
            
            history = self.model.fit(
                self.x_train, self.y_train,
                batch_size=batch_size,
                epochs=local_epochs,
                validation_data=(self.x_val, self.y_val),
                class_weight=class_weights, 
                callbacks=callbacks,
                verbose=1
            )
            
            val_predictions = (self.model.predict(self.x_val) > 0.5).astype(int)
            val_accuracy = np.mean(val_predictions.flatten() == self.y_val)
            
            metrics = {
                "accuracy": float(history.history["accuracy"][-1]),  # 确保是标量
                "val_accuracy": float(val_accuracy),
                "loss": float(history.history["loss"][-1]),
                "val_loss": float(history.history["val_loss"][-1])
            }
            
            # 获取更新后的参数
            updated_params = self.get_parameters(config)
            
            # 确保返回值符合要求的格式
            if updated_params is None:
                # 如果加密序列化失败，返回未加密的参数
                updated_params = self.model.get_weights()
                print("Warning: Falling back to unencrypted parameters")
                
            return updated_params, len(self.x_train), metrics
            
        except Exception as e:
            print(f"Error in fit method: {e}")
            # 发生错误时返回一个有效的元组
            return self.model.get_weights(), len(self.x_train), {
                "accuracy": 0.0,
                "val_accuracy": 0.0,
                "loss": float('inf'),
                "val_loss": float('inf')
            }
    
    def evaluate(self, parameters, config: Dict[str, fl.common.Scalar]) -> Tuple[float, int, Dict[str, fl.common.Scalar]]:
        """评估模型"""
        self.set_parameters(parameters)
        
        results = self.model.evaluate(self.x_val, self.y_val, verbose=0)
        loss = results[0]
        accuracy = results[1]
        
        predictions = (self.model.predict(self.x_val, verbose=0) > 0.5).astype(int)
        
        from sklearn.metrics import precision_score, recall_score, f1_score
        precision = precision_score(self.y_val, predictions.flatten(), zero_division=0)
        recall = recall_score(self.y_val, predictions.flatten(), zero_division=0)
        f1 = f1_score(self.y_val, predictions.flatten(), zero_division=0)
        
        print(f"Client {self.client_id} evaluation:")
        print(f"  Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }
        
        return loss, len(self.x_val), metrics


def load_public_key():
    """从文件加载公钥"""
    try:
        with open('public_key.pkl', 'rb') as f:
            public_key = pickle.load(f)
        print("Public key loaded successfully")
        return public_key
    except FileNotFoundError:
        print("Public key file not found. Running without encryption.")
        return None
    except Exception as e:
        print(f"Error loading public key: {e}")
        return None


def main():
    if len(sys.argv) != 2:
        print("Usage: python encrypted_fraud_client.py <client_id>")
        print("Example: python encrypted_fraud_client.py client_001")
        sys.exit(1)
    
    client_id = sys.argv[1]
    print(f"Starting encrypted fraud detection client {client_id}")
    
    # 加载公钥
    public_key = load_public_key()
    
    try:
        # 创建加密客户端实例
        client = EncryptedFraudDetectionClient(client_id, public_key)
        
        # 连接到服务器
        fl.client.start_numpy_client(
            server_address="localhost:8080",
            client=client
        )
    except Exception as e:
        print(f"Error starting client: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()