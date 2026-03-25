```md
# 中文 RAG 知识库问答系统

一个面向中文问答场景的 RAG（Retrieval-Augmented Generation）项目。  
项目基于公开中文阅读理解数据集 **CMRC 2018** 构建知识库，完成了从**文档标准化、中文分块、向量检索、候选重排、抽取式问答、答案选择、API 封装、离线评估**的完整闭环。CMRC 2018 官方说明其数据来自中文维基百科，训练集包含 2,403 篇短文和 10,142 个问题，开发集包含 848 篇短文和 3,219 个问题。:contentReference[oaicite:0]{index=0}

---

## 1. 项目背景

在中文知识问答场景中，单纯依赖生成式模型容易出现以下问题：

- 缺乏可验证证据，容易产生幻觉
- 对专业术语、事实型问答、定义型问答不够稳定
- 难以定位瓶颈，不知道问题出在检索还是回答
- 缺少离线评估，不便持续优化

因此，本项目采用 **RAG** 思路：  
先检索，再基于检索结果回答，从而提升事实型问答的稳定性和可解释性。

---

## 2. 项目目标

本项目的目标是构建一个**中文最小可运行 RAG 系统**，并在此基础上通过实验不断优化：

- 支持输入中文问题，输出中文答案与引用片段
- 支持向量检索与候选重排
- 支持抽取式问答 reader
- 支持 retrieval 与 answer 两层离线评估
- 基于实验结果优化 chunk 粒度、答案选择逻辑与 rerank 模块

---

## 3. 技术架构

当前项目采用如下链路：

```text
用户问题
  -> Dense Retrieval（Qdrant + BGE Embedding）
  -> Rerank（BGE Reranker）
  -> Reader（CMRC 微调模型）
  -> Answer Selection（retrieval + reader 联合打分）
  -> 输出答案 + 引用
```

### 核心模块

* **文档层**：将 CMRC 2018 中的 context 去重后构造成知识库文档
* **切分层**：对中文文档做 chunk 切分
* **检索层**：使用向量化检索获取 top-k 候选
* **重排层**：对候选 chunk 做 rerank
* **阅读器层**：用抽取式问答模型从 chunk 中抽取答案
* **答案层**：基于 retrieval score 与 reader score 做最终答案选择
* **评估层**：分别评估 retrieval 与 answer

---

## 4. 数据集

### 4.1 知识库与评估来源：CMRC 2018

本项目使用 **CMRC 2018** 作为公开中文数据来源：

* 将 `context` 去重后作为知识库文档
* 将 `validation` 集作为离线评估集
* 用 `question` 作为 query，`answers` 作为 gold answer

CMRC 2018 官方说明其数据来源于中文维基百科，训练集包含 10,142 个问题，开发集包含 3,219 个问题。([Hugging Face][1])

---

## 5. 模型选型

### 5.1 Embedding 模型

项目使用：

```text
BAAI/bge-small-zh-v1.5
```

BGE 官方模型卡推荐使用 `bge-small-zh-v1.5` 作为中文 embedding 模型，并说明检索场景下 query 端可加 instruction 前缀。([Hugging Face][2])

### 5.2 Reranker 模型

项目使用：

```text
BAAI/bge-reranker-base
```

BGE 官方模型卡说明该模型是一个 cross-encoder reranker，输入 `(query, passage)`，直接输出相关性分数；它相较 embedding 模型更准确，但效率更低，因此更适合作为第二阶段精排器。([Hugging Face][1])

### 5.3 Reader 模型

项目使用：

```text
real-jiakai/bert-base-chinese-finetuned-cmrc2018
```

作为中文抽取式问答 reader，在检索到的 chunk 中抽取最终答案。

---

## 6. 当前最佳配置（Best Checkpoint）

当前通过实验得到的最佳配置如下：

* **Embedding**：`BAAI/bge-small-zh-v1.5`
* **Reranker**：`BAAI/bge-reranker-base`
* **Reader**：`real-jiakai/bert-base-chinese-finetuned-cmrc2018`
* **chunk_size**：`800`
* **overlap**：`150`
* **rerank 用法**：只用于候选重排，不直接参与最终融合分数
* **final_score**：

```python
final_score = 0.65 * retrieval_norm + 0.35 * reader_norm
```

---

## 7. 当前最佳实验结果

### 7.1 Retrieval Evaluation

* **Recall@1 = 0.9192**
* **Recall@3 = 0.9500**
* **Recall@5 = 0.9593**

### 7.2 Answer Evaluation

* **Exact Match = 0.5399**
* **F1 = 0.7311**

### 7.3 实验结论

* 检索层已经较强，正确文档大多数情况下可被召回
* 当前系统主要瓶颈不在 retrieval，而在 answer 层
* 增大 chunk 粒度对 answer 层提升明显
* fallback 策略对定义类、列举类、原因类问题有帮助
* rerank 作为候选排序器有效，但直接参与最终融合分数无净收益

---

## 8. 项目结构

```text
RAG_Enterprise/
├── app/
│   ├── api/
│   │   └── main.py                 # FastAPI 接口
│   └── services/
│       ├── chunker.py              # 中文分块逻辑
│       ├── embeddings.py           # Embedding 服务
│       ├── qdrant_store.py         # Qdrant 向量库封装
│       ├── retrieve_dense.py       # Dense retrieval
│       ├── reranker.py             # Reranker 服务
│       ├── reader.py               # 抽取式问答 reader
│       ├── answer_service.py       # 最终答案选择逻辑
│       └── eval_utils.py           # EM/F1 等评估工具
├── scripts/
│   ├── inspect_cmrc.py             # 检查原始数据字段
│   ├── prepare_cmrc_documents.py   # 生成知识库文档
│   ├── prepare_eval_dataset.py     # 生成评估集
│   ├── build_chunks.py             # 文档切分
│   ├── bootstrap_qdrant.py         # 构建向量索引
│   ├── run_retrieval_eval.py       # 检索评估
│   ├── run_answer_eval.py          # 回答评估
│   └── test_reranker.py            # 测试 rerank 效果
├── data/
│   ├── raw/
│   └── processed/
│       ├── normalized_documents.jsonl
│       ├── chunks.jsonl
│       ├── eval_dataset.jsonl
│       └── bad_cases_answer_eval.json
├── docs/
│   ├── experiment_log.md
│   ├── best_checkpoint.md
│   └── bad_case_analysis.md
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 9. 环境与依赖

### 9.1 Python 环境

建议使用 Python 3.10。

### 9.2 主要依赖

* fastapi
* uvicorn
* datasets
* pandas
* orjson
* qdrant-client
* sentence-transformers
* transformers
* torch
* python-dotenv
* tqdm

---

## 10. 安装与运行

### 10.1 安装依赖

```bash
pip install -r requirements.txt
```

---

### 10.2 启动 Qdrant / Redis

项目使用 Docker 启动 Qdrant 与 Redis。
Qdrant 官方 quickstart 推荐用 Docker 本地启动。([Hugging Face][3])

示例 `docker-compose.yml`：

```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.11.3
    container_name: qdrant_local
    ports:
      - "6335:6333"
      - "6336:6334"
    volumes:
      - ./qdrant_storage:/qdrant/storage

  redis:
    image: redis:7-alpine
    container_name: redis_local
```

启动：

```bash
docker compose up -d
docker ps
```

如果宿主机 `6333` 或 `6379` 端口冲突，可按需改为高位端口。

---

### 10.3 准备数据

先检查 CMRC 字段：

```bash
python scripts/inspect_cmrc.py
```

生成知识库文档：

```bash
python scripts/prepare_cmrc_documents.py
```

生成评估集：

```bash
python scripts/prepare_eval_dataset.py
```

---

### 10.4 构建 chunk

```bash
python scripts/build_chunks.py
```

---

### 10.5 构建 Qdrant 索引

```bash
python scripts/bootstrap_qdrant.py
```

---

### 10.6 启动 API

由于部分 Windows 环境下 `8000` 端口可能受限，推荐使用 `18000` 端口：

```bash
uvicorn app.api.main:app --reload --host 127.0.0.1 --port 18000
```

打开：

```text
http://127.0.0.1:18000/docs
```

---

## 11. 评估方式

### 11.1 检索评估

```bash
python scripts/run_retrieval_eval.py
```

评估指标：

* Recall@1
* Recall@3
* Recall@5

### 11.2 回答评估

```bash
python scripts/run_answer_eval.py
```

评估指标：

* Exact Match (EM)
* F1

---

## 12. 关键实验与结论

### 12.1 Chunk 实验

实验对比表明，相比小粒度 chunk，较大的中文 chunk 更利于抽取式 reader 获取完整上下文。
最终采用：

```text
chunk_size = 800
overlap = 150
```

### 12.2 Final Score 权重实验

实验尝试了多组 `retrieval_norm / reader_norm` 权重，结果表明：

```python
final_score = 0.65 * retrieval_norm + 0.35 * reader_norm
```

效果最佳。

### 12.3 Fallback 实验

加入定义类、列举类、原因类 fallback 后，answer 层指标得到提升，说明“检索正确但 reader 抽不稳”是重要瓶颈。

### 12.4 Rerank 实验

接入 `BAAI/bge-reranker-base` 后，作为候选重排器能带来小幅稳定提升；但将 `rerank_score` 直接参与最终融合后无净收益，因此当前仅将其用于前置候选重排。([Hugging Face][1])

---

## 13. 项目亮点

* 完成中文 RAG 系统完整闭环，而非单点 demo
* 将系统评估拆成 retrieval 与 answer 两层，便于定位瓶颈
* 基于实验结果持续调优，而不是只堆模型或规则
* 对 bad case 做分类分析，明确系统主要失败类型
* 接入 rerank 并验证其在中文 QA 场景中的真实收益

---

## 14. 当前瓶颈

当前系统主要问题集中在：

1. **定义类 / 列举类问题**
   抽取式 reader 容易只抽局部 span，而不是完整解释句

2. **Reader 对部分问题类型不够稳**
   尤其是需要抽取长短语、规则描述、因果句时

3. **公开数据集与企业真实知识库仍有差距**
   当前使用 CMRC 2018 做原型验证，后续应迁移到更贴近企业场景的中文知识语料

---

## 15. 后续优化方向

后续计划包括：

* 引入 **Hybrid Retrieval（BM25 + Dense）**
* 尝试更强的中文 Reader / 生成式 Reader
* 对 bad case 做更细粒度分类和针对性优化
* 使用更贴近企业场景的中文知识语料（如 FAQ、SOP、工单、手册）
* 增加更完整的 API 与配置管理
* 增加缓存、日志与线上监控

---

```

```