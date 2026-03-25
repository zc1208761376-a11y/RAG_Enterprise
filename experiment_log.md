# 实验记录

## 实验 0：Baseline
### 配置
- chunk_size = 300
- overlap = 60
- dense retrieval only
- reader: real-jiakai/bert-base-chinese-finetuned-cmrc2018
- final_score = retrieval + reader baseline

### 结果
- Answer EM: 0.5157
- Answer F1: 0.6827

### 结论
- baseline 可跑通，但 answer 层仍有较大提升空间。

---

## 实验 1：只让 top3 进入 reader
### 结果
- Answer EM: 0.5039
- Answer F1: 0.6702

### 结论
- 负优化。
- 说明第 4/5 个 chunk 中仍可能包含对 reader 更友好的答案片段。
- 保留 top5 reader 更合理。

---

## 实验 2：增大 chunk
### 配置
- chunk_size = 450
- overlap = 80

### 结果
- Retrieval Recall@1: 0.9192
- Retrieval Recall@3: 0.9500
- Retrieval Recall@5: 0.9593
- Answer EM: 0.5322
- Answer F1: 0.6983

### 结论
- 检索基本稳定
- answer 层提升明显
- 说明更完整上下文有利于 reader 抽取答案

---

## 实验 3：进一步增大 chunk
### 配置
- chunk_size = 800
- overlap = 150

### 结果
- Answer EM / F1 继续提升

### 结论
- 中文抽取式问答在当前任务上更依赖较完整上下文。

---

## 实验 4：联合打分权重实验
### 候选方案
- 0.80 / 0.20
- 0.75 / 0.25
- 0.65 / 0.35

### 最优结果
- final_score = 0.65 * retrieval_norm + 0.35 * reader_norm

### 结论
- retrieval 很强，但 reader 仍然需要保留足够权重
- 过度偏向 retrieval 会伤害最终答案质量

---

## 实验 5：fallback 策略
### 做法
- 增加定义类 / 列举类 / 原因类 fallback
- 增加低 reader_score 惩罚

### 结果
- Answer EM: 0.5396
- Answer F1: 0.7290

### 结论
- 通用 fallback 对 answer 层提升明显
- 主要改善了“检索正确但 reader 抽不稳”的问题

---

## 实验 6：rerank 接入
### 做法
- dense retrieval top-k
- BAAI/bge-reranker-base 做候选重排
- rerank 只作为前置排序器，不直接进入 final_score

### 结果
- Answer EM: 0.5399
- Answer F1: 0.7311

### 结论
- rerank 带来小幅稳定正向收益
- rerank 作为候选排序器有效

---

## 实验 7：rerank_score 纳入 final_score
### 结果
- Answer EM: 0.5402
- Answer F1: 0.7287

### 结论
- F1 下降
- rerank 更适合作为前置排序器，而不适合直接参与最终融合分数