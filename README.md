# Qwen Image Edit 2509 API Server

基于 Qwen2-VL 的图像编辑 API 服务，专为 **8GB 显卡**优化部署。

## 特性

- 🚀 **8GB 显卡优化**：使用 GPTQ-Int4 量化模型，显存占用约 4-5GB
- 🎨 **图像编辑**：基于文本指令进行图像编辑和理解
- 🔥 **高性能 API**：基于 FastAPI 构建的异步 API 服务
- 📦 **易于部署**：支持 Docker 和本地部署
- 📊 **监控接口**：提供健康检查和 GPU 内存监控

## 系统要求

### 硬件要求
- **GPU**: NVIDIA GPU，至少 8GB 显存（推荐 RTX 3060 12GB / RTX 4060 8GB 或更高）
- **RAM**: 至少 16GB 系统内存
- **存储**: 至少 20GB 可用空间（用于模型缓存）

### 软件要求
- Python 3.8+
- CUDA 11.8+ 或 12.x
- Linux / Windows (WSL2)

## 快速开始

### 1. 克隆项目

```bash
git clone <repository-url>
cd qwen-image-edit-2509-8g-api-server
```

### 2. 创建虚拟环境

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置（可选）

复制配置文件并根据需要修改：

```bash
cp .env.example .env
```

编辑 `config.yaml` 或 `.env` 文件来调整配置。

### 5. 启动服务

#### 方式一：直接启动

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

#### 方式二：使用启动脚本

```bash
chmod +x start.sh
./start.sh
```

#### 方式三：使用 Docker

```bash
docker build -t qwen-image-edit-api .
docker run -d --gpus all -p 8000:8000 qwen-image-edit-api
```

### 6. 访问 API 文档

启动后访问：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## API 使用

### 健康检查

```bash
curl http://localhost:8000/health
```

响应示例：
```json
{
  "status": "healthy",
  "model_loaded": true,
  "gpu_available": true,
  "gpu_memory_allocated": 4.23,
  "gpu_memory_reserved": 4.50
}
```

### 图像编辑（URL 方式）

```bash
curl -X POST "http://localhost:8000/v1/edit" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "请描述这张图片的内容",
    "image_url": "https://example.com/image.jpg",
    "max_new_tokens": 1024,
    "temperature": 0.7,
    "top_p": 0.9
  }'
```

### 图像编辑（上传方式）

```bash
curl -X POST "http://localhost:8000/v1/edit/upload" \
  -F "file=@/path/to/image.jpg" \
  -F "prompt=请描述这张图片" \
  -F "max_new_tokens=1024" \
  -F "temperature=0.7" \
  -F "top_p=0.9"
```

### Python 客户端示例

```python
import requests

# 使用 URL
response = requests.post(
    "http://localhost:8000/v1/edit",
    json={
        "prompt": "请将这张图片调亮一些",
        "image_url": "https://example.com/image.jpg",
        "max_new_tokens": 1024
    }
)

result = response.json()
print(result["result"])

# 使用文件上传
with open("image.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/v1/edit/upload",
        files={"file": f},
        data={
            "prompt": "请描述这张图片",
            "max_new_tokens": 1024
        }
    )

result = response.json()
print(result["result"])
```

## 配置说明

### config.yaml

```yaml
# 模型配置
model_name: "Qwen/Qwen2-VL-7B-Instruct-GPTQ-Int4"  # 推荐 8GB 显卡使用
# model_name: "Qwen/Qwen2-VL-2B-Instruct"  # 备选，更小的模型

# API 配置
api_host: "0.0.0.0"
api_port: 8000

# 性能配置
max_workers: 1  # 8GB 显卡建议使用单 worker
```

### 模型选择

根据您的显卡配置选择合适的模型：

| 模型 | 显存占用 | 性能 | 推荐显卡 |
|------|---------|------|----------|
| Qwen2-VL-7B-Instruct-GPTQ-Int4 | ~4-5GB | 高 | 8GB+ |
| Qwen2-VL-2B-Instruct | ~2-3GB | 中 | 6GB+ |

## 性能优化建议

1. **使用量化模型**：GPTQ-Int4 量化可以大幅降低显存占用
2. **单 Worker 模式**：8GB 显卡建议使用单 worker，避免显存不足
3. **调整 max_pixels**：降低 max_pixels 可以减少显存占用
4. **清理缓存**：定期调用 `/v1/clear-cache` 清理 GPU 缓存

## API 端点

| 端点 | 方法 | 描述 |
|------|------|------|
| `/` | GET | 根端点，显示 API 信息 |
| `/health` | GET | 健康检查，显示模型和 GPU 状态 |
| `/model/info` | GET | 获取模型信息 |
| `/v1/edit` | POST | 图像编辑（URL 方式） |
| `/v1/edit/upload` | POST | 图像编辑（文件上传） |
| `/v1/clear-cache` | POST | 清理 GPU 缓存 |

## 故障排除

### 显存不足 (Out of Memory)

1. 使用更小的模型：`Qwen2-VL-2B-Instruct`
2. 降低 `max_pixels` 参数
3. 确保只运行单个 worker
4. 关闭其他占用 GPU 的程序

### 模型加载失败

1. 检查网络连接（模型会从 Hugging Face 下载）
2. 检查磁盘空间是否充足
3. 验证 CUDA 是否正确安装：`nvidia-smi`

### API 响应慢

1. 首次请求会较慢（模型预热）
2. 考虑使用更小的模型
3. 降低 `max_new_tokens` 参数

## 项目结构

```
.
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI 应用
│   ├── model.py         # 模型加载和推理
│   ├── schemas.py       # 数据模型
│   └── config.py        # 配置管理
├── config.yaml          # 配置文件
├── requirements.txt     # 依赖列表
├── Dockerfile          # Docker 配置
├── start.sh            # 启动脚本
└── README.md           # 本文件
```

## 开发

### 运行测试

```bash
pytest tests/
```

### 代码格式化

```bash
black app/
flake8 app/
```

## 许可证

本项目采用 MIT 许可证。

## 致谢

- [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL) - 阿里云通义千问视觉语言模型
- [FastAPI](https://fastapi.tiangolo.com/) - 现代化的 Python Web 框架
- [Transformers](https://huggingface.co/transformers/) - Hugging Face 的模型库

## 联系方式

如有问题或建议，请提交 Issue。
