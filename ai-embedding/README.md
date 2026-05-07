# AI Embedding

使用 `sentence-transformers` 进行句子向量化（Sentence Embedding）的示例项目。

## 安装

### 1. 创建虚拟环境

```bash
python -m venv .venv
```

### 2. 激活虚拟环境

**Linux / macOS:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 3. 安装依赖

```bash
pip install sentence-transformers
```

> 如果在中国大陆环境下，下载 Hugging Face 模型可能需要配置代理：
>
> ```bash
> export HTTP_PROXY=127.0.0.1:7890
> export HTTPS_PROXY=127.0.0.1:7890
> ```

## 使用

### 运行示例脚本

```bash
python test_embedding.py
```

### 输出示例

```
Vector shape: (384,)
Vector dtype: float32
First 10 values: [ ... ]
```

### 在代码中使用

```python
from sentence_transformers import SentenceTransformer

# 加载模型（首次运行会自动下载）
model = SentenceTransformer('all-MiniLM-L6-v2')

# 编码文本为向量
vector = model.encode("设备轴承温度异常")

print(f"Vector shape: {vector.shape}")
print(f"Vector dtype: {vector.dtype}")
print(f"First 10 values: {vector[:10]}")
```

## 说明

- **模型**: `all-MiniLM-L6-v2`，输出 384 维向量
- **用途**: 将文本转换为向量，可用于语义搜索、文本分类、相似度计算等
- **GPU**: 如果有 NVIDIA GPU，`sentence-transformers` 会自动使用 CUDA 加速
