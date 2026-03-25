from app.services.retrieve_dense import DenseRetriever
from app.services.reader import ChineseReader
from typing import List, Dict
from app.services.reranker import RerankerService
import re


class AnswerService:
    def __init__(self):
        self.retriever = DenseRetriever()
        self.reader = ChineseReader()
        self.reranker = RerankerService()

    # =========================
    # 问题类型判断
    # =========================
    def _is_definition_question(self, question: str) -> bool:
        keywords = [
            "是什么", "指什么", "是什么意思", "是什么东西",
            "是什么方法", "是什么形式", "是什么类型", "是指什么"
        ]
        return any(k in question for k in keywords)

    def _is_list_question(self, question: str) -> bool:
        keywords = [
            "哪些", "哪几", "有哪些", "有什么", "包括哪些", "包括什么",
            "设有哪些", "分为哪些", "由哪些", "包含哪些", "列举"
        ]
        return any(k in question for k in keywords)

    def _is_reason_question(self, question: str) -> bool:
        keywords = ["为什么", "为何", "原因", "是什么原因", "原因是什么"]
        return any(k in question for k in keywords)

    # =========================
    # 基础工具函数
    # =========================
    def _normalize_scores(self, values: List[float]) -> List[float]:
        """
        对一组分数做 min-max 归一化。
        如果所有值都相同，就统一返回 1.0，避免除零。
        """
        if not values:
            return []

        min_v = min(values)
        max_v = max(values)

        if abs(max_v - min_v) < 1e-12:
            return [1.0 for _ in values]

        return [(v - min_v) / (max_v - min_v) for v in values]

    def _clean_answer(self, answer: str) -> str:
        if not answer:
            return ""

        answer = answer.strip()
        answer = " ".join(answer.split())
        answer = answer.strip("，。；：、“”‘’\"'（）()[]【】 \n\t")
        return answer

    def _is_bad_answer(self, answer: str) -> bool:
        if not answer:
            return True

        stripped = answer.strip()
        if not stripped:
            return True

        if len(stripped) == 1:
            return True

        bad_tokens = {"的", "是", "了", "在", "和", "与", "及", "并", "或", "其", "该"}
        if stripped in bad_tokens:
            return True

        return False

    def _is_too_short_answer(self, answer: str) -> bool:
        answer = self._clean_answer(answer)
        return len(answer) < 6

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'[。！？；\n]', text)
        return [s.strip() for s in sentences if s.strip()]

    def _question_keywords(self, question: str) -> List[str]:
        """
        粗糙提取问题里的关键词，用于句级 fallback 打分。
        这里只做轻量规则，不依赖额外分词器。
        """
        question = re.sub(r"[？?，。；：、“”‘’\"'（）()【】\s]", "", question)
        stop_phrases = [
            "是什么", "指什么", "是什么意思", "是什么东西", "为什么", "为何",
            "原因是什么", "有哪些", "哪几", "有什么", "包括哪些", "包括什么",
            "设有哪些", "谁", "哪里", "哪儿", "哪一年", "什么时候", "多少", "几个"
        ]
        for sp in stop_phrases:
            question = question.replace(sp, "")
        # 保留长度>=2的小片段，避免全是虚词
        chunks = re.findall(r'[\u4e00-\u9fffA-Za-z0-9]{2,}', question)
        return chunks

    def _sentence_match_score(self, sentence: str, question: str) -> float:
        """
        给 fallback 句子做一个轻量打分：
        - 与问题关键词重合越多越好
        - 包含定义/因果/列举提示词加分
        """
        score = 0.0
        q_keywords = self._question_keywords(question)

        for kw in q_keywords:
            if kw in sentence:
                score += 1.0

        # 定义类提示
        if "是" in sentence or "指" in sentence:
            score += 0.5

        # 原因类提示
        if "因为" in sentence or "由于" in sentence or "原因" in sentence or "因此" in sentence:
            score += 0.5

        # 列举类提示
        if "、" in sentence or "以及" in sentence or "包括" in sentence:
            score += 0.3

        # 太短或太长都稍微降一点
        if len(sentence) < 4:
            score -= 0.5
        if len(sentence) > 120:
            score -= 0.2

        return score

    def _best_sentence(self, question: str, chunk_text: str) -> str:
        sentences = self._split_sentences(chunk_text)
        if not sentences:
            return ""

        scored = [(s, self._sentence_match_score(s, question)) for s in sentences]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[0][0].strip()

    def _extract_definition_sentence(self, question: str, chunk_text: str) -> str:
        sentences = self._split_sentences(chunk_text)
        if not sentences:
            return ""

        # 优先找更像定义句的句子
        candidates = []
        for sent in sentences:
            score = 0.0
            if "是" in sent:
                score += 1.0
            if "指" in sent:
                score += 1.0
            # 命中问题关键词加分
            score += self._sentence_match_score(sent, question)
            candidates.append((sent, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0].strip()

    def _extract_list_sentence(self, question: str, chunk_text: str) -> str:
        sentences = self._split_sentences(chunk_text)
        if not sentences:
            return ""

        candidates = []
        for sent in sentences:
            score = self._sentence_match_score(sent, question)
            if "、" in sent:
                score += 1.0
            if "包括" in sent or "有" in sent or "设有" in sent:
                score += 0.8
            candidates.append((sent, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0].strip()

    def _extract_reason_sentence(self, question: str, chunk_text: str) -> str:
        sentences = self._split_sentences(chunk_text)
        if not sentences:
            return ""

        candidates = []
        for sent in sentences:
            score = self._sentence_match_score(sent, question)
            if "因为" in sent or "由于" in sent:
                score += 1.0
            if "原因" in sent:
                score += 1.0
            if "导致" in sent or "使得" in sent:
                score += 0.5
            candidates.append((sent, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0].strip()

    def _extract_fallback_answer(self, question: str, chunk_text: str) -> str:
        """
        通用 fallback：
        1. 定义类 -> 定义句
        2. 列举类 -> 列举句
        3. 原因类 -> 原因句
        4. 否则 -> 最匹配句
        """
        if self._is_definition_question(question):
            return self._extract_definition_sentence(question, chunk_text)

        if self._is_list_question(question):
            return self._extract_list_sentence(question, chunk_text)

        if self._is_reason_question(question):
            return self._extract_reason_sentence(question, chunk_text)

        return self._best_sentence(question, chunk_text)

    def _build_candidate(self, chunk: Dict, qa_result: Dict) -> Dict:
        return {
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "chunk_text": chunk["text"],
            "retrieval_score": float(chunk["score"]),
            "reader_answer": self._clean_answer(qa_result["answer"]),
            "reader_score": float(qa_result["score"]),
        }

    # =========================
    # 主流程
    # =========================
    def answer(self, question: str, top_k: int = 5):
        dense_top_k = max(top_k, 8)
        reader_top_k = top_k

        chunks = self.retriever.retrieve(question, top_k=dense_top_k)

        if not chunks:
            return {
                "question": question,
                "answer": "未检索到足够依据。",
                "citations": [],
                "retrieved_chunks": []
            }

        # 新增：先 rerank，再送 reader
        chunks = self.reranker.rerank(question, chunks, top_n=reader_top_k)

        # 1. 对每个 chunk 跑 reader
        candidates = []
        for chunk in chunks:
            qa_result = self.reader.answer_from_context(question, chunk["text"])
            candidate = self._build_candidate(chunk, qa_result)
            candidates.append(candidate)

        # 2. 分别归一化 retrieval_score / reader_score
        retrieval_scores = [c["retrieval_score"] for c in candidates]
        reader_scores = [c["reader_score"] for c in candidates]

        retrieval_norms = self._normalize_scores(retrieval_scores)
        reader_norms = self._normalize_scores(reader_scores)

        rerank_scores = [c.get("rerank_score", 0.0) for c in candidates]
        rerank_norms = self._normalize_scores(rerank_scores)

        # 3. 联合打分
        for c, r_norm, rd_norm, rr_norm in zip(candidates, retrieval_norms, reader_norms, rerank_norms):
            c["retrieval_score_norm"] = r_norm
            c["reader_score_norm"] = rd_norm
            c["rerank_score_norm"] = rr_norm

            c["final_score"] = 0.45 * r_norm + 0.25 * rd_norm + 0.30 * rr_norm

            if self._is_bad_answer(c["reader_answer"]):
                c["final_score"] *= 0.5

            if c["reader_score"] < 1e-4:
                c["final_score"] *= 0.8

        # 4. 排序
        ranked = sorted(candidates, key=lambda x: x["final_score"], reverse=True)
        best = ranked[0]

        # 5. 最终答案策略
        final_answer = ""
        use_fallback = False

        # 情况 A：best 看起来足够可靠，优先用 reader answer
        if best["final_score"] >= 0.15 and not self._is_bad_answer(best["reader_answer"]):
            final_answer = best["reader_answer"]
        else:
            use_fallback = True

        # 情况 B：reader 不够可靠，但检索很强，则尝试句级 fallback
        # 这里不局限于定义类，而是统一走问题类型 fallback
        if use_fallback:
            # 只有 top1 检索确实比较强时才尝试 fallback
            if best["retrieval_score_norm"] >= 0.7 or best["retrieval_score"] >= 0.45:
                fallback_answer = self._extract_fallback_answer(question, ranked[0]["chunk_text"])
                fallback_answer = self._clean_answer(fallback_answer)

                if fallback_answer and not self._is_bad_answer(fallback_answer):
                    final_answer = fallback_answer
                else:
                    final_answer = "未检索到足够依据。"
            else:
                final_answer = "未检索到足够依据。"

        # 6. citations
        citations = [
            {
                "chunk_id": x["chunk_id"],
                "doc_id": x["doc_id"],
                "title": x["title"],
                "retrieval_score": x["retrieval_score"],
                "reader_score": x["reader_score"],
                "retrieval_score_norm": x["retrieval_score_norm"],
                "reader_score_norm": x["reader_score_norm"],
                "rerank_score": x.get("rerank_score", None),
                "rerank_score_norm": x.get("rerank_score_norm", None),
                "final_score": x["final_score"]
            }
            for x in ranked
        ]

        return {
            "question": question,
            "answer": final_answer,
            "citations": citations,
            "retrieved_chunks": ranked
        }