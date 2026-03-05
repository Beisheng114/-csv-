# 知识图谱csv生成工具

基于多LLM提供商的智能知识图谱生成系统，需要自行书写提示词，支持从Word/PDF文档自动提取实体和关系，生成Neo4j兼容的CSV数据。

## 核心特性

- **🔄 多LLM提供商支持**: 支持Deepseek、OpenAI、Azure OpenAI、智谱GLM、通义千问、Ollama等多种大模型
- **⚡ 灵活切换**: 通过配置文件或命令行参数随时切换LLM提供商
- **📄 多格式文档处理**: 支持Word(.docx)和Markdown(.md)文档
- **🤖 AI智能提取**: 使用大模型智能提取实体和关系
- **📊 结构化输出**: 生成标准化的CSV文件和Neo4j导入脚本
- **🔄 批量处理**: 支持大规模文档的批量处理

## 文件结构

```
csv_generate/
├── config.yaml           # 统一配置文件（支持多LLM提供商）
├── llm_client.py         # LLM抽象层（支持多种大模型）
├── md_to_neo4j_csv.py    # 知识图谱生成核心模块
├── word_document_splitter.py  # Word文档分割工具（保留兼容）
├── run.py                # 统一入口脚本
├── KG_README.md          # 知识图谱详细文档
└── WORD_SPLITTER_README.md  # 文档分割详细文档
```

## 安装依赖

```bash
pip install openai pandas PyPDF2 python-docx pyyaml tqdm
```

## 配置

### 1. 配置文件 (config.yaml)

编辑 `config.yaml` 文件设置默认LLM提供商：

```yaml
llm:
  current_provider: "deepseek"  # 当前使用的提供商
  
  providers:
    deepseek:
      api_key: "${DEEPSEEK_API_KEY}"  # 使用环境变量
      base_url: "https://api.deepseek.com"
      model: "deepseek-chat"
      
    openai:
      api_key: "${OPENAI_API_KEY}"
      base_url: "https://api.openai.com/v1"
      model: "gpt-4o"
      
    qwen:
      api_key: "${QWEN_API_KEY}"
      base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
      model: "qwen-max"
      
    ollama:
      base_url: "http://localhost:11434/v1"
      model: "qwen2.5:14b"
```

### 2. 设置环境变量

```bash
# Windows PowerShell
$env:DEEPSEEK_API_KEY="your_api_key"
$env:OPENAI_API_KEY="your_api_key"
$env:QWEN_API_KEY="your_api_key"

# Linux/Mac
export DEEPSEEK_API_KEY="your_api_key"
export OPENAI_API_KEY="your_api_key"
export QWEN_API_KEY="your_api_key"
```

## 使用方法

### 查看支持的LLM提供商

```bash
python run.py --list-providers
```

### 方式一：完整流程（推荐）

从Word文档直接生成知识图谱：

```bash
# 使用默认配置的LLM提供商
python run.py full --input document.docx --book-name "船舶维修手册"

# 指定LLM提供商
python run.py full --input document.docx --book-name "船舶维修手册" --provider openai

# 使用本地Ollama
python run.py full --input document.docx --provider ollama
```

### 方式二：分步执行

**步骤1：分割Word文档**

```bash
python run.py split --input document.docx --output ./split_word
```

**步骤2：生成知识图谱**

```bash
# 处理单个Markdown文件
python run.py kg --input ./split_word/chapter1.md --provider deepseek

# 处理整个目录
python run.py kg --input ./split_word --provider qwen
```

### 方式三：直接使用Python API

```python
from run import DocumentProcessor

# 创建处理器
processor = DocumentProcessor("config.yaml")

# 完整流程
stats = processor.process_docx_to_kg(
    "document.docx",
    output_dir="./kg_output",
    book_name="xxxx",
    provider="deepseek"  # 可选：覆盖配置文件
)

# 或者分步执行
processor.process_docx_to_split_md("document.docx", "./split_word")
processor.process_md_to_kg("./split_word", provider="openai")
```

## 支持的LLM提供商

| 提供商 | 标识符 | 环境变量 | 说明 |
|--------|--------|----------|------|
| Deepseek | `deepseek` | `DEEPSEEK_API_KEY` | 国产大模型，性价比高 |
| OpenAI | `openai` | `OPENAI_API_KEY` | GPT系列模型 |
| Azure OpenAI | `azure_openai` | `AZURE_OPENAI_API_KEY` | Azure部署的OpenAI |
| 智谱GLM | `zhipu` | `ZHIPU_API_KEY` | 国产大模型 |
| 通义千问 | `qwen` | `QWEN_API_KEY` | 阿里云大模型 |
| Ollama | `ollama` | 无需API Key | 本地部署，免费使用 |

## 动态切换LLM

### 方法一：修改配置文件

编辑 `config.yaml`，修改 `current_provider`：

```yaml
llm:
  current_provider: "qwen"  # 切换到通义千问
```

### 方法二：命令行参数

```bash
python run.py kg --input ./data --provider openai
python run.py full --input document.docx --provider ollama
```

### 方法三：代码中切换

```python
from md_to_neo4j_csv import KnowledgeGraphGenerator

generator = KnowledgeGraphGenerator()
# 切换到其他提供商
generator.config.llm_provider = "qwen"
generator.llm_client = create_llm_client("qwen", generator.config.llm_config)
```

## 输出文件

处理完成后，会在输出目录生成以下文件：

- 'xxxxxx.csv'
- `relationships.csv`: 关系数据
- `neo4j_import.cypher`: Neo4j导入脚本

## 导入Neo4j

```bash
# 将CSV文件复制到Neo4j的import目录
docker cp ./kg_output/. neo4j:/var/lib/neo4j/import/

# 在Neo4j Browser中执行 neo4j_import.cypher 脚本
```

## 配置参数说明

### LLM配置

```yaml
llm:
  providers:
    deepseek:
      api_key: "${DEEPSEEK_API_KEY}"  # API密钥（支持环境变量）
      base_url: "https://api.deepseek.com"  # API地址
      model: "deepseek-chat"  # 模型名称
      max_tokens: 8192  # 最大输出token
      temperature: 0.1  # 温度参数
      max_retries: 3  # 最大重试次数
      timeout: 60  # 超时时间（秒）
```

### 文档分割配置

```yaml
document_splitter:
  max_chunk_size: 3000  # 最大分块大小
  min_chunk_size: 500   # 最小分块大小
  overlap_size: 200     # 重叠大小
```

### 处理配置

```yaml
processing:
  batch_size: 10  # 批处理大小
  delay_between_requests: 2  # 请求间隔（秒）
```

## 扩展开发

### 添加新的LLM提供商

在 `llm_client.py` 中添加：

```python
class NewProviderClient(OpenAICompatibleClient):
    pass

LLM_CLIENT_MAP["new_provider"] = NewProviderClient
```

在 `config.yaml` 中添加配置：

```yaml
llm:
  providers:
    new_provider:
      api_key: "${NEW_PROVIDER_API_KEY}"
      base_url: "https://api.new-provider.com/v1"
      model: "model-name"
```

## 故障排除

### API密钥错误
```
错误: 未找到API密钥
解决: 检查环境变量是否正确设置
```

### 网络连接问题
```
错误: API调用超时
解决: 检查网络连接，或增加timeout设置
```

### JSON解析错误
```
错误: JSON解析失败
解决: 系统会自动重试和修复，检查llm_debug目录中的调试文件
```

## 许可证

MIT License
