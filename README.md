# Novel Character Extraction with LangExtract

使用 LangExtract 和自定义 OpenAI 兼容 API 提供商从中文小说中提取角色和别名。

## 功能特性

- 支持多种 OpenAI 兼容 API（默认 llm.xk-devops.com，也支持 DeepSeek、Kimi、通义千问等）
- 提取小说中的角色及其别名
- 自动分类角色（主要/次要/提及）
- 生成交互式 HTML 可视化

## 快速开始

```bash
# 1. 激活 conda 环境
eval "$(/opt/anaconda3/bin/conda shell.zsh hook)"
conda activate learn-llm

# 2. 运行提取（使用默认配置）
python extract_characters.py --visualize

# 3. 查看结果
# results/ 目录下会生成 JSONL、JSON 和 HTML 文件
```

## 配置

默认配置已内置，可通过环境变量覆盖：

```bash
# 默认 API 配置（已内置）
export OPENAI_API_KEY="sk-AkM0OqNgE92AU7uzxhsauQ"
export OPENAI_BASE_URL="http://llm.xk-devops.com"
export ANALYSIS_LLM_MODEL="claude-sonnet-4-5-thinking"

# 可选模型
# claude-opus-4-5-20251101  - 最强模型
# MiniMax-M2.1               - 快速模型
# claude-sonnet-4-5-thinking - 默认模型
```

## 使用方法

### 1. 基本用法（使用默认配置）

```bash
# 处理所有小说并生成可视化
python extract_characters.py --visualize

# 指定模型
python extract_characters.py --model-id claude-opus-4-5-20251101 --visualize
```

### 2. 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--xiaoshuo-dir` | 小说目录路径 | `xiaoshuo` |
| `--provider` | 提供商 (default/deepseek/kimi/qwen) | `default` |
| `--model-id` | 模型 ID | `claude-sonnet-4-5-thinking` |
| `--api-key` | API Key（覆盖默认） | 内置 key |
| `--output-dir` | 输出目录 | `results` |
| `--visualize` | 生成 HTML 可视化 | - |

### 3. 作为模块使用

```python
from custom_provider import create_default_provider
from extract_characters import process_novel_file

# 使用默认配置创建提供商
provider = create_default_provider()

# 处理单个文件
result = process_novel_file(
    file_path="xiaoshuo/001.txt",
    provider=provider,
    output_dir="results"
)
```

## 自定义提供商

### 使用默认提供商（推荐）

```python
from custom_provider import create_default_provider

# 使用默认配置
provider = create_default_provider()

# 覆盖模型
provider = create_default_provider(model_id="claude-opus-4-5-20251101")

# 覆盖 API key
provider = create_default_provider(api_key="your-api-key")
```

### 使用其他提供商

```python
from custom_provider import (
    create_deepseek_provider,
    create_kimi_provider,
    create_qwen_provider,
    OpenAICompatibleLanguageModel,
)

# DeepSeek
provider = create_deepseek_provider(api_key="your-key")

# Kimi
provider = create_kimi_provider(api_key="your-key")

# 通义千问
provider = create_qwen_provider(api_key="your-key")

# 完全自定义
provider = OpenAICompatibleLanguageModel(
    model_id="your-model",
    base_url="https://your-api.com/v1",
    api_key="your-key",
)
```

## 输出格式

### JSONL 格式
- `filename_characters.jsonl` - 用于 langextract 可视化

### JSON 格式
- `filename_characters.json` - 易读的 JSON 格式

### HTML 可视化
- `visualization.html` - 交互式可视化（使用 `--visualize` 参数）

## 示例输出

```json
{
  "document": {
    "text": "小说文本...",
    "metadata": {}
  },
  "extractions": [
    {
      "extraction_class": "主要角色",
      "extraction_text": "江临川",
      "attributes": {
        "gender": "男",
        "title": "丈夫/总裁",
        "aliases": "江总;老公",
        "description": "男主角，已婚，出轨乔如烟"
      },
      "spans": [[0, 3]]
    }
  ]
}
```

## 支持的提供商

| 提供商 | 参数值 | 默认模型 | 说明 |
|--------|--------|----------|------|
| 默认 | `default` | `claude-sonnet-4-5-thinking` | llm.xk-devops.com |
| DeepSeek | `deepseek` | `deepseek-chat` | 需设置 DEEPSEEK_API_KEY |
| Kimi | `kimi` | `moonshot-v1-8k` | 需设置 KIMI_API_KEY |
| 通义千问 | `qwen` | `qwen-plus` | 需设置 QWEN_API_KEY |
