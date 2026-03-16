# 同态加密联邦学习框架

本项目实现了一个结合 **Paillier 同态加密** 的联邦学习框架。系统采用 Flower 框架进行分布式模型训练，在保护数据隐私的同时实现安全的参数聚合。

> 示例数据集来源：[CiferAI/Cifer-Fraud-Detection-Dataset-AF](https://huggingface.co/datasets/CiferAI/Cifer-Fraud-Detection-Dataset-AF)

## 项目特点

- **联邦学习架构**：允许多个客户端在本地数据上训练模型，无需共享原始数据
- **同态加密保护**：使用 Paillier 加密算法对模型参数进行加密，服务器可在密文状态下进行参数聚合
- **动态学习率调度**：根据训练轮次自动调整学习率
- **完善的评估体系**：包含准确率、精确率、召回率、F1分数、AUC 等多项指标

## 项目结构

```
Federated-Learning-Homomorphic-Encryption/
├── paillier.py                    # Paillier同态加密算法实现
├── server.py                      # 联邦学习服务器
├── client.py                      # 联邦学习客户端
├── test.py                        # 模型测试与评估脚本
├── start.bat                      # 启动脚本
├── requirements.txt               # Python依赖列表
├── .gitignore                     # Git忽略文件配置
├── README.md                      # 项目说明文档
├── LICENSE                        # MIT开源许可证
│
├── 001.csv ~ 005.csv              # 客户端训练数据文件（示例）
├── test.csv                       # 测试数据集（示例）
├── public_key.pkl                 # Paillier公钥文件
│
├── models/                        # 保存的模型文件目录
├── encrypted_models/              # 加密训练保存的模型和指标
└── test_results/                  # 测试结果输出
```

## 技术架构

### 1. 同态加密模块 (paillier.py)

实现了完整的 Paillier 同态加密算法：

- **密钥生成**：生成 512 位公钥和私钥
- **加密/解密**：支持整数和浮点向量的加密解密
- **同态运算**：
  - 同态加法：`E(a) * E(b) = E(a + b)`
  - 同态标量乘法：`E(a)^k = E(k * a)`
- **向量操作**：支持加密向量的聚合运算

### 2. 联邦学习服务器 (server.py)

- 基于 FedAvg 策略的自定义聚合策略
- 支持加密参数的同态聚合
- 自动保存公钥供客户端使用
- 记录训练指标并保存最佳模型

### 3. 联邦学习客户端 (client.py)

- 自动加载本地数据并进行预处理
- 使用服务器公钥加密模型参数
- 包含早停和学习率调度机制

### 4. 模型架构（示例）

```python
model = tf.keras.Sequential([
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])
```

## 同态加密流程

```
┌──────────────────────────────────────────────────────────────┐
│                        服务器                                 │
│  1. 生成 Paillier 密钥对                                     │
│  2. 保存公钥到 public_key.pkl                                │
│  3. 接收加密参数                                              │
│  4. 同态聚合: E(w1) + E(w2) + ... → E(w_avg)                 │
│  5. 分发聚合参数                                              │
└──────────────────────────────────────────────────────────────┘
                              │
                    公钥分发
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│                        客户端                                 │
│  1. 加载公钥                                                  │
│  2. 本地训练模型                                              │
│  3. 加密模型参数: w → E(w)                                    │
│  4. 发送加密参数到服务器                                      │
│  5. 接收聚合参数并更新本地模型                                │
└──────────────────────────────────────────────────────────────┘
```

## 环境要求

- Python 3.8+
- TensorFlow 2.x
- Flower (flwr)
- scikit-learn
- pandas
- numpy
- tensorflow-addons

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动系统

Windows:
```bash
start.bat
```

或手动启动：

```bash
# 终端1：启动服务器
python server.py

# 终端2-6：启动客户端
python client.py 001
python client.py 002
python client.py 003
python client.py 004
python client.py 005
```

### 测试模型

```bash
python test.py
```

## 训练配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| num_rounds | 40 | 训练轮数 |
| local_epochs | 4 | 本地训练轮数 |
| batch_size | 64 | 批次大小 |
| learning_rate | 0.001 | 初始学习率 |
| min_fit_clients | 5 | 最少训练客户端数 |
| key_size | 512 | Paillier密钥位数 |

### 动态学习率调整

- 1-15 轮：learning_rate = 0.001
- 16-25 轮：learning_rate = 0.0005
- 26-35 轮：learning_rate = 0.0002
- 36+ 轮：learning_rate = 0.0001

## 模型评估指标

- **Accuracy**: 准确率
- **Precision**: 精确率
- **Recall**: 召回率
- **F1-Score**: 精确率和召回率的调和平均
- **AUC**: ROC曲线下面积

## 输出文件

训练完成后会在相应目录生成：

- `encrypted_training_metrics_*.json`: 训练指标记录
- `best_encrypted_model_weights_*.pkl`: 最佳模型权重
- `encryption_keys_*.pkl`: 加密密钥
- `encrypted_fraud_detection_final_*.h5`: 最终模型
- `encrypted_training_summary_*.txt`: 训练摘要

## 注意事项

1. **密钥安全**：私钥文件应妥善保管，避免泄露
2. **数据准备**：每个客户端需要准备对应的数据文件
3. **计算开销**：同态加密会增加计算和通信开销

## 参考资料

- [Flower 联邦学习框架](https://flower.dev/)
- [Paillier 同态加密算法](https://en.wikipedia.org/wiki/Paillier_cryptosystem)
- [TensorFlow/Keras](https://www.tensorflow.org/)

## 许可证

本项目采用 [MIT License](LICENSE) 开源许可证。
