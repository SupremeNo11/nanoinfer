# nanoinfer
大语言模型结构、推理引擎构建、性能推理优化

- 开发计划：[docs/PLAN.md](docs/PLAN.md)
- 使用手册（uv）：[docs/USAGE.md](docs/USAGE.md)

## 快速开始

```bash
# 安装依赖（Python 3.12 由 uv 自动管理）
uv sync --all-extras                      
# 下载 Qwen3-0.6B 权重
uv run python scripts/download_model.py  
# 程序执行 
uv run python -m nanoinfer --model models/Qwen3-0.6B --prompt "你好"        
```
