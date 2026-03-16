import random
import math
from typing import List, Tuple
import numpy as np

class PaillierEncryption:
    """Paillier同态加密算法实现"""
    
    def __init__(self, key_size: int = 1024):
        self.key_size = key_size
        self.scale_factor = 1000000  # 浮点转定点缩放因子
        self.public_key = None
        self.private_key = None
        
    def generate_prime(self, bits: int) -> int:
        """生成指定位数的大素数"""
        while True:
            p = random.getrandbits(bits)
            p |= (1 << bits - 1) | 1  # 设置最高位和最低位为1
            if self.is_prime(p):
                return p
    
    def is_prime(self, n: int, k: int = 5) -> bool:
        """Miller-Rabin素数测试"""
        if n < 2:
            return False
        if n == 2 or n == 3:
            return True
        if n % 2 == 0:
            return False
        
        # 写成 n-1 = d * 2^r 的形式
        r = 0
        d = n - 1
        while d % 2 == 0:
            r += 1
            d //= 2
        
        # Miller-Rabin测试
        for _ in range(k):
            a = random.randrange(2, n - 1)
            x = pow(a, d, n)
            if x == 1 or x == n - 1:
                continue
            for _ in range(r - 1):
                x = pow(x, 2, n)
                if x == n - 1:
                    break
            else:
                return False
        return True
    
    def gcd(self, a: int, b: int) -> int:
        """计算最大公约数"""
        while b:
            a, b = b, a % b
        return a
    
    def lcm(self, a: int, b: int) -> int:
        """计算最小公倍数"""
        return a * b // self.gcd(a, b)
    
    def mod_inverse(self, a: int, m: int) -> int:
        """计算模逆"""
        def extended_gcd(a, b):
            if a == 0:
                return b, 0, 1
            gcd, x1, y1 = extended_gcd(b % a, a)
            x = y1 - (b // a) * x1
            y = x1
            return gcd, x, y
        
        gcd, x, _ = extended_gcd(a % m, m)
        if gcd != 1:
            raise ValueError("模逆不存在")
        return (x % m + m) % m
    
    def generate_keypair(self) -> Tuple[dict, dict]:
        """生成Paillier密钥对"""
        # 生成两个大素数
        p = self.generate_prime(self.key_size // 2)
        q = self.generate_prime(self.key_size // 2)
        
        # 计算n = p * q
        n = p * q
        n_sq = n * n
        
        # 计算λ = lcm(p-1, q-1)
        lambda_val = self.lcm(p - 1, q - 1)
        
        # 设置g = n + 1
        g = n + 1
        
        # 计算μ = (L(g^λ mod n^2))^{-1} mod n
        # 其中 L(x) = (x-1)/n
        g_lambda = pow(g, lambda_val, n_sq)
        L_val = (g_lambda - 1) // n
        mu = self.mod_inverse(L_val, n)
        
        # 公钥
        public_key = {
            'n': n,
            'g': g,
            'n_sq': n_sq
        }
        
        # 私钥
        private_key = {
            'lambda': lambda_val,
            'mu': mu
        }
        
        self.public_key = public_key
        self.private_key = private_key
        
        return public_key, private_key
    
    def encrypt(self, plaintext: int, public_key: dict = None) -> int:
        """Paillier加密"""
        if public_key is None:
            public_key = self.public_key
        
        n = public_key['n']
        g = public_key['g']
        n_sq = public_key['n_sq']
        
        # 选择随机数r
        r = random.randrange(1, n)
        while self.gcd(r, n) != 1:
            r = random.randrange(1, n)
        
        # 计算密文 c = g^m * r^n mod n^2
        c = (pow(g, plaintext, n_sq) * pow(r, n, n_sq)) % n_sq
        
        return c
    
    def decrypt(self, ciphertext: int, public_key: dict = None, private_key: dict = None) -> int:
        """Paillier解密"""
        if public_key is None:
            public_key = self.public_key
        if private_key is None:
            private_key = self.private_key
        
        n = public_key['n']
        n_sq = public_key['n_sq']
        lambda_val = private_key['lambda']
        mu = private_key['mu']
        
        # 计算 m = L(c^λ mod n^2) * μ mod n
        c_lambda = pow(ciphertext, lambda_val, n_sq)
        L_val = (c_lambda - 1) // n
        plaintext = (L_val * mu) % n
        
        return plaintext
    
    def homomorphic_add(self, cipher1: int, cipher2: int, public_key: dict = None) -> int:
        """同态加法：E(a) * E(b) = E(a + b)"""
        if public_key is None:
            public_key = self.public_key
        
        n_sq = public_key['n_sq']
        return (cipher1 * cipher2) % n_sq
    
    def homomorphic_scalar_mult(self, ciphertext: int, scalar: int, public_key: dict = None) -> int:
        """同态标量乘法：E(a)^k = E(k*a)"""
        if public_key is None:
            public_key = self.public_key
        
        n_sq = public_key['n_sq']
        return pow(ciphertext, scalar, n_sq)
    
    def float_to_fixed(self, value: float) -> int:
        """将浮点数转换为定点数"""
        scaled = int(value * self.scale_factor)
        # 处理负数：使用模运算表示
        if scaled < 0:
            return self.public_key['n'] + scaled
        return scaled
    
    def fixed_to_float(self, value: int) -> float:
        """将定点数转换为浮点数"""
        n = self.public_key['n']
        # 处理负数
        if value > n // 2:
            value = value - n
        return value / self.scale_factor
    
    def encrypt_vector(self, vector: List[float], public_key: dict = None) -> List[int]:
        """加密浮点向量"""
        encrypted_vector = []
        for value in vector:
            fixed_value = self.float_to_fixed(value)
            encrypted_value = self.encrypt(fixed_value, public_key)
            encrypted_vector.append(encrypted_value)
        return encrypted_vector
    
    def decrypt_vector(self, encrypted_vector: List[int], 
                      public_key: dict = None, private_key: dict = None) -> List[float]:
        """解密向量"""
        decrypted_vector = []
        for encrypted_value in encrypted_vector:
            fixed_value = self.decrypt(encrypted_value, public_key, private_key)
            float_value = self.fixed_to_float(fixed_value)
            decrypted_vector.append(float_value)
        return decrypted_vector
    
    def aggregate_encrypted_vectors(self, encrypted_vectors: List[List[int]], 
                                  public_key: dict = None) -> List[int]:
        """聚合多个加密向量（同态加法）"""
        if not encrypted_vectors:
            return []
        
        if public_key is None:
            public_key = self.public_key
        
        # 初始化结果向量
        aggregated = encrypted_vectors[0][:]
        
        # 逐个聚合
        for i in range(1, len(encrypted_vectors)):
            for j in range(len(aggregated)):
                aggregated[j] = self.homomorphic_add(
                    aggregated[j], encrypted_vectors[i][j], public_key
                )
        
        return aggregated


def demo_paillier_encryption():
    """演示Paillier同态加密"""
    print("=== Paillier同态加密演示 ===")
    
    # 创建加密实例
    paillier = PaillierEncryption(key_size=512)  # 使用较小的密钥以加快演示
    
    # 生成密钥对
    public_key, private_key = paillier.generate_keypair()
    print(f"密钥生成完成，n的位数: {public_key['n'].bit_length()}")
    
    # 测试整数加密
    print("\n=== 整数加密测试 ===")
    plaintext1 = 15
    plaintext2 = 25
    
    cipher1 = paillier.encrypt(plaintext1)
    cipher2 = paillier.encrypt(plaintext2)
    
    print(f"明文1: {plaintext1}")
    print(f"明文2: {plaintext2}")
    print(f"密文1: {cipher1}")
    print(f"密文2: {cipher2}")
    
    # 同态加法
    cipher_sum = paillier.homomorphic_add(cipher1, cipher2)
    decrypted_sum = paillier.decrypt(cipher_sum)
    
    print(f"同态加法结果: {decrypted_sum}")
    print(f"验证: {plaintext1} + {plaintext2} = {plaintext1 + plaintext2}")
    
    # 测试浮点向量加密
    print("\n=== 浮点向量加密测试 ===")
    vector = [0.12, -0.25, 0.37, -0.48]
    print(f"原始向量: {vector}")
    
    encrypted_vector = paillier.encrypt_vector(vector)
    print(f"加密向量长度: {len(encrypted_vector)}")
    
    decrypted_vector = paillier.decrypt_vector(encrypted_vector)
    print(f"解密向量: {decrypted_vector}")
    
    # 测试向量聚合
    print("\n=== 向量聚合测试 ===")
    vector1 = [0.1, 0.2, 0.3]
    vector2 = [0.4, 0.5, 0.6]
    
    encrypted_vec1 = paillier.encrypt_vector(vector1)
    encrypted_vec2 = paillier.encrypt_vector(vector2)
    
    aggregated_encrypted = paillier.aggregate_encrypted_vectors([encrypted_vec1, encrypted_vec2])
    aggregated_decrypted = paillier.decrypt_vector(aggregated_encrypted)
    
    expected = [v1 + v2 for v1, v2 in zip(vector1, vector2)]
    
    print(f"向量1: {vector1}")
    print(f"向量2: {vector2}")
    print(f"聚合结果: {aggregated_decrypted}")
    print(f"预期结果: {expected}")
    
    return paillier


if __name__ == "__main__":
    demo_paillier_encryption()