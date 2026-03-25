# Best Checkpoint

## 当前最佳配置
- Embedding: BAAI/bge-small-zh-v1.5
- Reader: real-jiakai/bert-base-chinese-finetuned-cmrc2018
- Reranker: BAAI/bge-reranker-large
- chunk_size: 800
- overlap: 150
- retrieval: dense retrieval + qdrant
- rerank: enabled, for candidate reordering and final score
- final_score = 0.45 * retrieval_norm + 0.25 * reader_norm + 0.30 * rerank_norm

## 当前最佳指标
- Retrieval Recall@1: 0.9152
- Retrieval Recall@3: 0.9512
- Retrieval Recall@5: 0.9587
- Answer EM: 0.5402
- Answer F1: 0.7287

## 备注
- rerank 作为候选重排器有效
- 增大 chunk 对 answer 层帮助明显