import flwr as fl
import tensorflow as tf
from typing import List, Tuple, Dict, Optional, Union
import numpy as np
from flwr.common import Metrics, NDArrays, Scalar, Parameters
import os
from datetime import datetime
import json
import pickle
import traceback  
from paillier import PaillierEncryption
import warnings

warnings.filterwarnings('ignore')

class EncryptedFraudDetectionStrategy(fl.server.strategy.FedAvg):
    """支持同态加密的联邦学习策略"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 初始化同态加密
        self.paillier = PaillierEncryption(key_size=512)
        self.public_key, self.private_key = self.paillier.generate_keypair()
        
        # 保存公钥到文件，供客户端使用
        self.save_public_key()
        
        # 训练记录
        self.round_metrics = []
        self.best_accuracy = 0.0
        self.best_model_weights = None
        self.encrypted_mode = True  # 是否启用加密模式
        
        print("=== 同态加密服务器初始化 ===")
        print(f"公钥已生成并保存，n的位数: {self.public_key['n'].bit_length()}")
        print(f"加密模式: {'启用' if self.encrypted_mode else '禁用'}")
        
    def save_public_key(self):
        """保存公钥到文件"""
        try:
            with open('public_key.pkl', 'wb') as f:
                pickle.dump(self.public_key, f)
            print("公钥已保存到 public_key.pkl")
        except Exception as e:
            print(f"保存公钥失败: {e}")
    
    def decrypt_parameters(self, encrypted_params_dict: dict) -> NDArrays:
        """解密客户端参数"""
        try:
            encrypted_params = encrypted_params_dict['encrypted_params']
            param_shapes = encrypted_params_dict['param_shapes']
            client_id = encrypted_params_dict.get('client_id', 'unknown')
            
            print(f"正在解密来自客户端 {client_id} 的参数...")
            
            decrypted_params = []
            for i, (encrypted_flat, shape) in enumerate(zip(encrypted_params, param_shapes)):
                # 解密扁平化的参数
                decrypted_flat = self.paillier.decrypt_vector(
                    encrypted_flat, self.public_key, self.private_key
                )
                
                # 重塑为原始形状
                decrypted_array = np.array(decrypted_flat).reshape(shape)
                decrypted_params.append(decrypted_array)
                
                print(f"已解密参数 {i+1}/{len(encrypted_params)} (形状: {shape})")
            
            return decrypted_params
            
        except Exception as e:
            print(f"解密参数时出错: {e}")
            return None
    
    def encrypt_aggregated_parameters(self, parameters: NDArrays) -> dict:
        """加密聚合后的参数"""
        try:
            print("正在加密聚合后的参数...")
            
            encrypted_params = []
            param_shapes = []
            
            for i, param_array in enumerate(parameters):
                # 记录形状
                param_shapes.append(param_array.shape)
                
                # 展平并转换为浮点数列表
                flat_params = param_array.flatten().astype(float).tolist()
                
                # 加密
                encrypted_flat = self.paillier.encrypt_vector(flat_params, self.public_key)
                encrypted_params.append(encrypted_flat)
                
                print(f"已加密参数 {i+1}/{len(parameters)} (形状: {param_array.shape})")
            
            return {
                'encrypted_params': encrypted_params,
                'param_shapes': param_shapes,
                'encrypted': True
            }
            
        except Exception as e:
            print(f"加密聚合参数时出错: {e}")
            return None
    
    def homomorphic_aggregate(self, encrypted_params_list: List[dict]) -> dict:
        """同态聚合"""
        try:
            print(f"正在进行同态聚合，客户端数量: {len(encrypted_params_list)}")
            
            if not encrypted_params_list:
                return None
                
            # 获取形状信息
            first_client = encrypted_params_list[0]
            param_shapes = first_client['param_shapes']
            
            # 初始化聚合结果
            aggregated_params = []
            
            # 对每一层参数进行聚合
            for layer_idx in range(len(first_client['encrypted_params'])):
                # 收集所有客户端的当前层参数
                layer_params = []
                for client_dict in encrypted_params_list:
                    # 将字符串转回加密数值
                    encrypted_layer = [
                        int(x) for x in client_dict['encrypted_params'][layer_idx]
                    ]
                    layer_params.append(encrypted_layer)
                
                # 同态加法
                sum_layer = self.paillier.aggregate_encrypted_vectors(
                    layer_params,
                    self.public_key
                )
                
                # 计算平均值（使用精确的除法）
                num_clients = len(encrypted_params_list)
                scale = self.paillier.scale_factor
                inv_scale = int((scale * 1.0) / num_clients)
                
                averaged_layer = [
                    self.paillier.homomorphic_scalar_mult(
                        val, 
                        inv_scale,
                        self.public_key
                    )
                    for val in sum_layer
                ]
                
                aggregated_params.append(averaged_layer)
            
            return {
                'encrypted_params': aggregated_params,
                'param_shapes': param_shapes,
                'encrypted': True
            }
            
        except Exception as e:
            print(f"同态聚合时出错: {e}")
            return None
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """聚合训练结果（支持同态加密）"""
        
        if not results:
            return None, {}
        
        print(f"\n=== 第 {server_round} 轮参数聚合 ===")
        
        # 分离加密和非加密的参数
        encrypted_results = []
        normal_results = []
        
        for client_proxy, fit_res in results:
            params = fl.common.parameters_to_ndarrays(fit_res.parameters)
            
            # 检查是否是加密格式
            if len(params) > 2 and len(params[0]) == 2:
                # 解析形状信息
                num_shapes = int(params[0][0])
                shape_len = int(params[0][1])
                shape_array = params[1][:shape_len]
                
                # 重构原始形状
                shapes = []
                idx = 0
                for _ in range(num_shapes):
                    dim = []
                    while idx < shape_len and shape_array[idx] != -1:
                        dim.append(int(shape_array[idx]))
                        idx += 1
                    shapes.append(tuple(dim))
                    idx += 1
                
                # 提取加密参数
                encrypted_params = params[2:]
                
                # 转换回加密格式
                encrypted_data = {
                    'encrypted_params': [param.tolist() for param in encrypted_params],
                    'param_shapes': shapes
                }
                encrypted_results.append((client_proxy, fit_res, encrypted_data))
            else:
                normal_results.append((client_proxy, fit_res))
        
        print(f"加密参数客户端: {len(encrypted_results)}")
        print(f"普通参数客户端: {len(normal_results)}")
        
        # 处理加密参数
        if encrypted_results and self.encrypted_mode:
            print(f"Round {server_round}: 开始处理加密参数...")
            
            try:
                encrypted_params_list = []
                for client_proxy, fit_res, encrypted_dict in encrypted_results:
                    # 验证加密数据的完整性
                    if self.validate_encrypted_params(encrypted_dict):
                        encrypted_params_list.append(encrypted_dict)
                    else:
                        print(f"Warning: 客户端参数验证失败，跳过")
                
                if len(encrypted_params_list) >= 2:
                    print("尝试同态聚合...")
                    result = self.homomorphic_aggregate(encrypted_params_list)
                    if result:
                        print("同态聚合成功！")
                        return fl.common.ndarrays_to_parameters(result), {}
                
            except Exception as e:
                print(f"加密聚合失败: {e}")
                traceback.print_exc()
        
        # 如果加密聚合失败，使用普通聚合
        print("使用普通聚合方案...")
        return super().aggregate_fit(server_round, results, failures)
        
    def decrypt_parameters(self, encrypted_params_dict: dict) -> NDArrays:
        """解密客户端参数"""
        try:
            encrypted_params = encrypted_params_dict['encrypted_params']
            param_shapes = encrypted_params_dict['param_shapes']
            client_id = encrypted_params_dict.get('client_id', 'unknown')
            
            print(f"正在解密来自客户端 {client_id} 的参数...")
            
            decrypted_params = []
            for i, (encrypted_flat, shape) in enumerate(zip(encrypted_params, param_shapes)):
                # 解密扁平化的参数
                decrypted_flat = self.paillier.decrypt_vector(
                    encrypted_flat, self.public_key, self.private_key
                )
                
                # 重塑为原始形状
                decrypted_array = np.array(decrypted_flat).reshape(shape)
                decrypted_params.append(decrypted_array)
                
                print(f"已解密参数 {i+1}/{len(encrypted_params)} (形状: {shape})")
            
            return decrypted_params
            
        except Exception as e:
            print(f"解密参数时出错: {e}")
            return None
    
    def encrypt_aggregated_parameters(self, parameters: NDArrays) -> dict:
        """加密聚合后的参数"""
        try:
            print("正在加密聚合后的参数...")
            
            encrypted_params = []
            param_shapes = []
            
            for i, param_array in enumerate(parameters):
                # 记录形状
                param_shapes.append(param_array.shape)
                
                # 展平并转换为浮点数列表
                flat_params = param_array.flatten().astype(float).tolist()
                
                # 加密
                encrypted_flat = self.paillier.encrypt_vector(flat_params, self.public_key)
                encrypted_params.append(encrypted_flat)
                
                print(f"已加密参数 {i+1}/{len(parameters)} (形状: {param_array.shape})")
            
            return {
                'encrypted_params': encrypted_params,
                'param_shapes': param_shapes,
                'encrypted': True
            }
            
        except Exception as e:
            print(f"加密聚合参数时出错: {e}")
            return None
    
    def homomorphic_aggregate(self, encrypted_params_list: List[dict]) -> dict:
        """同态聚合"""
        try:
            print(f"正在进行同态聚合，客户端数量: {len(encrypted_params_list)}")
            
            if not encrypted_params_list:
                return None
                
            # 获取形状信息
            first_client = encrypted_params_list[0]
            param_shapes = first_client['param_shapes']
            
            # 初始化聚合结果
            aggregated_params = []
            
            # 对每一层参数进行聚合
            for layer_idx in range(len(first_client['encrypted_params'])):
                # 收集所有客户端的当前层参数
                layer_params = []
                for client_dict in encrypted_params_list:
                    # 将字符串转回加密数值
                    encrypted_layer = [
                        int(x) for x in client_dict['encrypted_params'][layer_idx]
                    ]
                    layer_params.append(encrypted_layer)
                
                # 同态加法
                sum_layer = self.paillier.aggregate_encrypted_vectors(
                    layer_params,
                    self.public_key
                )
                
                # 计算平均值（使用精确的除法）
                num_clients = len(encrypted_params_list)
                scale = self.paillier.scale_factor
                inv_scale = int((scale * 1.0) / num_clients)
                
                averaged_layer = [
                    self.paillier.homomorphic_scalar_mult(
                        val, 
                        inv_scale,
                        self.public_key
                    )
                    for val in sum_layer
                ]
                
                aggregated_params.append(averaged_layer)
            
            return {
                'encrypted_params': aggregated_params,
                'param_shapes': param_shapes,
                'encrypted': True
            }
            
        except Exception as e:
            print(f"同态聚合时出错: {e}")
            return None
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """聚合训练结果（支持同态加密）"""
        
        if not results:
            return None, {}
        
        print(f"\n=== 第 {server_round} 轮参数聚合 ===")
        
        # 分离加密和非加密的参数
        encrypted_results = []
        normal_results = []
        
        for client_proxy, fit_res in results:
            params = fl.common.parameters_to_ndarrays(fit_res.parameters)
            
            # 检查是否是加密格式
            if len(params) > 2 and len(params[0]) == 2:
                # 解析形状信息
                num_shapes = int(params[0][0])
                shape_len = int(params[0][1])
                shape_array = params[1][:shape_len]
                
                # 重构原始形状
                shapes = []
                idx = 0
                for _ in range(num_shapes):
                    dim = []
                    while idx < shape_len and shape_array[idx] != -1:
                        dim.append(int(shape_array[idx]))
                        idx += 1
                    shapes.append(tuple(dim))
                    idx += 1
                
                # 提取加密参数
                encrypted_params = params[2:]
                
                # 转换回加密格式
                encrypted_data = {
                    'encrypted_params': [param.tolist() for param in encrypted_params],
                    'param_shapes': shapes
                }
                encrypted_results.append((client_proxy, fit_res, encrypted_data))
            else:
                normal_results.append((client_proxy, fit_res))
        
        print(f"加密参数客户端: {len(encrypted_results)}")
        print(f"普通参数客户端: {len(normal_results)}")
        
        # 处理加密参数
        if encrypted_results and self.encrypted_mode:
            print(f"Round {server_round}: 开始处理加密参数...")
            
            try:
                encrypted_params_list = []
                for client_proxy, fit_res, encrypted_dict in encrypted_results:
                    # 验证加密数据的完整性
                    if self.validate_encrypted_params(encrypted_dict):
                        encrypted_params_list.append(encrypted_dict)
                    else:
                        print(f"Warning: 客户端参数验证失败，跳过")
                
                if len(encrypted_params_list) >= 2:
                    print("尝试同态聚合...")
                    result = self.homomorphic_aggregate(encrypted_params_list)
                    if result:
                        print("同态聚合成功！")
                        return fl.common.ndarrays_to_parameters(result), {}
                
            except Exception as e:
                print(f"加密聚合失败: {e}")
                traceback.print_exc()
        
        # 如果加密聚合失败，使用普通聚合
        print("使用普通聚合方案...")
        return super().aggregate_fit(server_round, results, failures)
        
    def weighted_average_weights(self, weights_list: List[NDArrays]) -> NDArrays:
        """计算权重的加权平均"""
        if not weights_list:
            return None
        
        # 简单平均（可以根据需要添加权重）
        num_layers = len(weights_list[0])
        averaged_weights = []
        
        for layer_idx in range(num_layers):
            layer_weights = [weights[layer_idx] for weights in weights_list]
            averaged_layer = np.mean(layer_weights, axis=0)
            averaged_weights.append(averaged_layer)
        
        return averaged_weights
    
    def calculate_aggregated_metrics(self, results) -> Dict[str, Scalar]:
        """计算聚合指标"""
        if not results:
            return {}
        
        total_examples = 0
        weighted_metrics = {}
        
        for client_proxy, fit_res in results:
            num_examples = fit_res.num_examples
            total_examples += num_examples
            
            for key, value in fit_res.metrics.items():
                if key not in weighted_metrics:
                    weighted_metrics[key] = 0
                weighted_metrics[key] += value * num_examples
        
        # 计算加权平均
        if total_examples > 0:
            for key in weighted_metrics:
                weighted_metrics[key] /= total_examples
        
        return weighted_metrics
    
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes]],
        failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """聚合评估结果"""
        
        if not results:
            return None, {}
        
        # 提取指标
        accuracies = []
        precisions = []
        recalls = []
        f1_scores = []
        losses = []
        total_samples = 0
        
        for client_proxy, evaluate_res in results:
            metrics = evaluate_res.metrics
            num_examples = evaluate_res.num_examples
            
            accuracies.append(metrics.get("accuracy", 0) * num_examples)
            precisions.append(metrics.get("precision", 0) * num_examples)
            recalls.append(metrics.get("recall", 0) * num_examples)
            f1_scores.append(metrics.get("f1_score", 0) * num_examples)
            losses.append(evaluate_res.loss * num_examples)
            total_samples += num_examples
        
        # 计算加权平均
        if total_samples > 0:
            avg_accuracy = sum(accuracies) / total_samples
            avg_precision = sum(precisions) / total_samples
            avg_recall = sum(recalls) / total_samples
            avg_f1 = sum(f1_scores) / total_samples
            avg_loss = sum(losses) / total_samples
        else:
            avg_accuracy = avg_precision = avg_recall = avg_f1 = avg_loss = 0
        
        # 记录最佳模型
        if avg_accuracy > self.best_accuracy:
            self.best_accuracy = avg_accuracy
            if hasattr(self, 'current_weights') and self.current_weights:
                self.best_model_weights = [w.copy() for w in self.current_weights]
        
        # 记录当前轮次指标
        round_metric = {
            "round": server_round,
            "accuracy": avg_accuracy,
            "precision": avg_precision,
            "recall": avg_recall,
            "f1_score": avg_f1,
            "loss": avg_loss,
            "num_clients": len(results),
            "encrypted_mode": self.encrypted_mode
        }
        self.round_metrics.append(round_metric)
        
        print(f"\n=== 第 {server_round} 轮评估结果 ===")
        print(f"平均准确率: {avg_accuracy:.4f}")
        print(f"平均精确率: {avg_precision:.4f}")
        print(f"平均召回率: {avg_recall:.4f}")
        print(f"平均F1分数: {avg_f1:.4f}")
        print(f"平均损失: {avg_loss:.4f}")
        print(f"参与客户端: {len(results)}")
        print(f"历史最佳准确率: {self.best_accuracy:.4f}")
        print(f"加密模式: {'启用' if self.encrypted_mode else '禁用'}")
        
        aggregated_metrics = {
            "accuracy": avg_accuracy,
            "precision": avg_precision,
            "recall": avg_recall,
            "f1_score": avg_f1,
            "num_clients": len(results),
            "encrypted": self.encrypted_mode
        }
        
        return avg_loss, aggregated_metrics


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """计算加权平均指标"""
    if not metrics:
        return {}
    
    total_examples = sum(num_examples for num_examples, _ in metrics)
    
    if total_examples == 0:
        return {}
    
    weighted_metrics = {}
    for key in metrics[0][1].keys():
        weighted_sum = sum(num_examples * m[key] for num_examples, m in metrics if key in m)
        weighted_metrics[key] = weighted_sum / total_examples
    
    return weighted_metrics


def create_initial_model(feature_dim=10):
    """创建初始欺诈检测模型"""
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


def save_training_progress(strategy: EncryptedFraudDetectionStrategy, model_dir: str):
    """保存训练进度和指标"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 保存训练指标
    metrics_file = os.path.join(model_dir, f'encrypted_training_metrics_{timestamp}.json')
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(strategy.round_metrics, f, indent=2, ensure_ascii=False)
    
    print(f"训练指标已保存到: {metrics_file}")
    
    # 保存最佳模型权重
    if strategy.best_model_weights is not None:
        weights_file = os.path.join(model_dir, f'best_encrypted_model_weights_{timestamp}.pkl')
        with open(weights_file, 'wb') as f:
            pickle.dump(strategy.best_model_weights, f)
        print(f"最佳模型权重已保存到: {weights_file}")
    
    # 保存加密密钥
    keys_file = os.path.join(model_dir, f'encryption_keys_{timestamp}.pkl')
    with open(keys_file, 'wb') as f:
        pickle.dump({
            'public_key': strategy.public_key,
            'private_key': strategy.private_key
        }, f)
    print(f"加密密钥已保存到: {keys_file}")
    
    return metrics_file


def get_on_fit_config_fn():
    """创建训练配置函数"""
    def fit_config(server_round: int) -> Dict[str, Scalar]:
        """返回每轮训练的配置"""
        config = {
            "server_round": server_round,
            "local_epochs": 4,  # 本地训练轮数
            "batch_size": 64,
            "learning_rate": 0.001,
            "encrypt_params": True  # 启用参数加密
        }
        
        # 动态调整学习率
        if server_round > 35:
            config["learning_rate"] = 0.0001
        elif server_round > 25:
            config["learning_rate"] = 0.0002
        elif server_round > 15:
            config["learning_rate"] = 0.0005
            
        return config
    
    return fit_config


def get_on_evaluate_config_fn():
    """创建评估配置函数"""
    def evaluate_config(server_round: int) -> Dict[str, Scalar]:
        return {
            "server_round": server_round,
            "encrypt_params": True
        }
    
    return evaluate_config


def main():
    print("=== 启动支持同态加密的欺诈检测联邦学习服务器 ===")
    
    # 创建模型保存目录
    model_dir = 'encrypted_models'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    # 保存初始模型
    print("正在保存初始模型...")
    initial_model = create_initial_model()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    initial_model_path = os.path.join(model_dir, f'encrypted_fraud_detection_initial_{timestamp}.h5')
    initial_model.save(initial_model_path)
    print(f"初始模型已保存到: {initial_model_path}")
    
    # 创建支持同态加密的策略
    strategy = EncryptedFraudDetectionStrategy(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=5,  # 最少5个客户端用于测试
        min_evaluate_clients=5,
        min_available_clients=5,
        evaluate_metrics_aggregation_fn=weighted_average,
        on_fit_config_fn=get_on_fit_config_fn(),
        on_evaluate_config_fn=get_on_evaluate_config_fn(),
        initial_parameters=fl.common.ndarrays_to_parameters(initial_model.get_weights()),
    )
    
    print("\n=== 联邦学习配置 ===")
    print(f"服务器地址: 0.0.0.0:8080")
    print(f"训练轮数: 40")
    print(f"最少客户端数: 5")
    print(f"初始模型: {os.path.basename(initial_model_path)}")
    print(f"同态加密: 启用 (密钥长度: 512位)")
    print(f"公钥文件: public_key.pkl")
    print("=" * 50)
    
    try:
        # 启动Flower服务器
        history = fl.server.start_server(
            server_address="0.0.0.0:8080",
            config=fl.server.ServerConfig(num_rounds=40), # 设置训练轮数
            strategy=strategy,
        )
        
        print("\n=== 训练完成！ ===")
        
        # 保存训练进度和最终模型
        metrics_file = save_training_progress(strategy, model_dir)
        
        # 创建并保存最终模型
        if strategy.best_model_weights is not None:
            final_model = create_initial_model()
            final_model.set_weights(strategy.best_model_weights)
            
            final_model_path = os.path.join(model_dir, f'encrypted_fraud_detection_final_{timestamp}.h5')
            final_model.save(final_model_path)
            print(f"最终模型已保存到: {final_model_path}")
            
            # 保存训练摘要
            summary_file = os.path.join(model_dir, f'encrypted_training_summary_{timestamp}.txt')
            with open(summary_file, 'w', encoding='utf-8') as f:
                f.write(f"同态加密欺诈检测联邦学习摘要\n")
                f.write(f"=" * 60 + "\n")
                f.write(f"训练完成时间: {datetime.now()}\n")
                f.write(f"总训练轮数: 20\n")
                f.write(f"最佳准确率: {strategy.best_accuracy:.4f}\n")
                f.write(f"同态加密: 启用\n")
                f.write(f"密钥长度: 512位\n")
                f.write(f"初始模型: {os.path.basename(initial_model_path)}\n")
                f.write(f"最终模型: {os.path.basename(final_model_path)}\n")
                f.write(f"训练指标: {os.path.basename(metrics_file)}\n")
                f.write(f"有效训练轮数: {len(strategy.round_metrics)}\n")
                
                if strategy.round_metrics:
                    f.write(f"\n最终轮次指标:\n")
                    final_metrics = strategy.round_metrics[-1]
                    for key, value in final_metrics.items():
                        f.write(f"  {key}: {value}\n")
            
            print(f"训练摘要已保存到: {summary_file}")
        
        print(f"\n历史最佳准确率: {strategy.best_accuracy:.4f}")
        print("同态加密联邦学习服务器成功运行完成！")
        
    except Exception as e:
        print(f"联邦学习过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 清理临时文件（可选）
        if os.path.exists('public_key.pkl'):
            print("公钥文件将保留供后续使用")


if __name__ == "__main__":
    main()