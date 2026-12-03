# LangChain v1.x 示例项目

本项目基于 Python 3.12，通过 DeepSeek 模型演示 LangChain 的常见用法，包括：

- 单轮对话与多轮对话
- 流式输出
- 使用 `create_agent` 创建支持工具调用的智能体
- 使用 Pydantic 校验结构化输出

## 1. 创建并激活 Conda 环境

```bash
conda create -n langchain-env python=3.12 -y
conda activate langchain-env
```

环境名称与当前项目在 PyCharm 中配置的解释器名称一致。如果使用其他环境名称，请同步修改 PyCharm 的项目解释器配置。

## 2. 安装依赖

本项目使用 LangChain v1.x API。请在已激活的 Conda 环境中使用 `pip` 安装依赖：

```bash
python -m pip install --upgrade pip
python -m pip install "langchain>=1,<2" langchain-deepseek python-dotenv "pydantic>=2,<3"
```

安装完成后，可以验证主要依赖是否能够正常导入：

```bash
python -c "from langchain.chat_models import init_chat_model; from langchain.agents import create_agent; from langchain.tools import tool; from dotenv import load_dotenv; from pydantic import BaseModel, Field; print('所有依赖导入成功')"
```

## 3. 配置 DeepSeek 凭据

如果项目根目录下还没有 `.env` 文件，请创建一个，并添加以下内容：

```dotenv
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

将 `your_deepseek_api_key` 替换为自己的 API Key。请妥善保管真实的 `.env` 文件，不要将其提交到版本控制系统。

示例脚本通过以下代码加载环境变量：

```python
from dotenv import load_dotenv

load_dotenv(override=True)
```

其中，`override=True` 表示 `.env` 中的配置会覆盖当前进程环境中已有的同名变量。

## 4. 核心依赖导入

加载环境变量并初始化聊天模型：

```python
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv(override=True)
model = init_chat_model("deepseek:deepseek-chat", temperature=0.7)
```

导入示例中使用的其他 API：

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import Optional
```

## 5. 运行示例

请先激活 Conda 环境，再在项目根目录下执行以下命令。

### `main_demo1.py`：对话、流式输出与工具调用

该脚本包含四个示例函数。在 `if __name__ == '__main__':` 代码块中取消注释需要运行的函数，然后执行：

```bash
python main_demo1.py
```

| 函数 | 示例内容 |
| --- | --- |
| `print_hi()` | 单次模型调用，以及响应内容和元数据 |
| `print_hi22()` | 通过追加消息构建两轮对话 |
| `print_hi33()` | 使用 `model.stream()` 实现流式输出 |
| `print_hi44()` | 创建智能体并调用模拟的 `get_stock_price` 工具 |

默认运行 `print_hi44()`。股票价格工具返回的是写死的模拟数据，仅用于演示，不会查询实时行情。该脚本当前使用的模型名称为 `deepseek-flash`。

普通的非流式请求示例：

```python
response = model.invoke("用一句话解释什么是 Agent")
print(response.content)
```

流式输出示例：

```python
for chunk in model.stream("写一段简短的商品文案"):
    print(chunk.text, end="", flush=True)
```

### `main_demo2.py`：食品配料结构化分析

```bash
python main_demo2.py
```

该示例将 `ChatPromptTemplate` 与 `model.with_structured_output(...)` 结合使用，让模型分析食品配料表，并返回经过 Pydantic 校验的 `FoodAnalysis` 对象。

由于启用了 `include_raw=True`，返回结果是一个包含以下字段的字典：

- `parsed`：校验成功时返回 `FoodAnalysis` 实例，解析失败时返回 `None`
- `parsing_error`：解析或校验失败时的错误信息
- `raw`：模型的原始响应

解析成功后，示例会将结构化结果格式化为 JSON 并打印。

### `main_demo3.py`：入门模板

```bash
python main_demo3.py
```

该脚本目前仅加载环境变量并打印分隔符，可以作为编写其他示例的起点。

## 6. 常见问题

- **出现 `ModuleNotFoundError: No module named 'langchain'`**：确认已激活 `langchain-env` 环境，并在该环境中安装依赖。
- **模型提供方初始化失败**：确认已安装 `langchain-deepseek`，并检查 `DEEPSEEK_API_KEY` 是否配置正确。
- **修改 `.env` 后没有生效**：重新启动 Python 进程，并确认命令是在项目根目录下执行的。
- **结构化输出返回 `parsed=None`**：按照 `main_demo2.py` 中的示例检查 `parsing_error` 和 `raw`。
- **需要确认当前 Python 解释器**：执行 `python --version` 和 `python -c "import sys; print(sys.executable)"`。

## 项目结构

```text
langchain_v1x/
├── .env             # 本地 DeepSeek 凭据，请勿提交
├── main_demo1.py    # 对话、多轮对话、流式输出与智能体示例
├── main_demo2.py    # 基于 Pydantic 的结构化输出示例
├── main_demo3.py    # 入门模板
└── README.md
```
