from __future__ import annotations

import re
from typing import Dict, List

# 方式 A：句子感知切分（推荐默认）
# - 先按中文句末标点切句
# - 再把句子合并到目标长度附近
# - 用句子级 overlap 保留上下文
# 适合中文百科/问答/RAG 检索
#
# 方式 B：递归分隔符 + 滑窗兜底
# - 依次尝试按段落、句号、分号、逗号切
# - 如果仍然过长，则退化为固定窗口滑窗
# - 更稳健，几乎不会漏切超长文本

SENT_END_RE = re.compile(r"[^。！？!?；;…\n]*[。！？!?；;…]?", re.UNICODE)


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 保留换行，但压缩多余空白
    text = re.sub(r"[\t\f\v]+", " ", text)
    text = re.sub(r"\u3000", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_paragraphs(text: str) -> List[str]:
    text = normalize_text(text)
    parts = [p.strip() for p in text.split("\n") if p.strip()]
    return parts if parts else ([text] if text else [])


def split_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []

    matches = SENT_END_RE.findall(text)
    sentences = [m.strip() for m in matches if m and m.strip()]
    if not sentences:
        return [text]
    return sentences


def sliding_window_chunks(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("chunk_size 必须大于 overlap")

    chunks: List[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start += step
    return chunks


# ----------------------------
# 方式 A：句子感知切分
# ----------------------------
def sentence_aware_chunks(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
    min_chunk_size: int = 200,
) -> List[str]:
    """
    先按句子切，再按目标长度合并。

    设计思路：
    - 你的数据多数是 300~900 字的单段中文文本；
    - 直接按句子合并，比纯字符硬切更利于召回；
    - overlap 通过“上一 chunk 的末尾若干字符”实现，兼顾简洁和稳定。
    """
    text = normalize_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sentences = split_sentences(text)
    chunks: List[str] = []
    current = ""

    for sent in sentences:
        # 单句超长：直接滑窗切开
        if len(sent) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(sliding_window_chunks(sent, chunk_size=chunk_size, overlap=overlap))
            continue

        if not current:
            current = sent
            continue

        if len(current) + len(sent) <= chunk_size:
            current += sent
        else:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap > 0 else ""
            current = (tail + sent).strip()

            # 避免因为 overlap 太大导致新块明显超过 chunk_size
            if len(current) > chunk_size:
                chunks.extend(sliding_window_chunks(current, chunk_size=chunk_size, overlap=overlap))
                current = ""

    if current:
        chunks.append(current.strip())

    # 收尾：把过小尾块并回前一块，减少碎片
    if len(chunks) >= 2 and len(chunks[-1]) < min_chunk_size:
        merged = (chunks[-2] + chunks[-1]).strip()
        if len(merged) <= chunk_size + overlap:
            chunks[-2] = merged
            chunks.pop()

    return [c for c in chunks if c.strip()]


# ----------------------------
# 方式 B：递归分隔符 + 滑窗兜底
# ----------------------------
def recursive_split_text(text: str, chunk_size: int, separators: List[str]) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    if not separators:
        return [text]

    sep = separators[0]
    if sep == "":
        return [text]

    pieces = [p.strip() for p in text.split(sep) if p.strip()]
    if len(pieces) <= 1:
        return recursive_split_text(text, chunk_size=chunk_size, separators=separators[1:])

    restored: List[str] = []
    for i, piece in enumerate(pieces):
        restored.append(piece + (sep if i < len(pieces) - 1 else ""))

    results: List[str] = []
    current = ""
    for piece in restored:
        if len(piece) > chunk_size:
            if current:
                results.append(current.strip())
                current = ""
            results.extend(recursive_split_text(piece, chunk_size=chunk_size, separators=separators[1:]))
            continue

        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current:
                results.append(current.strip())
            current = piece

    if current:
        results.append(current.strip())

    return [r for r in results if r.strip()]



def recursive_chunks(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
    separators: List[str] | None = None,
) -> List[str]:
    """
    递归尝试更自然的切分边界，最终再做滑窗兜底。
    比方式 A 更“稳”，适合你后续担心超长文本或脏数据时使用。
    """
    text = normalize_text(text)
    if not text:
        return []

    if separators is None:
        separators = ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""]

    coarse_chunks = recursive_split_text(text, chunk_size=chunk_size, separators=separators)

    final_chunks: List[str] = []
    for chunk in coarse_chunks:
        if len(chunk) <= chunk_size:
            final_chunks.append(chunk)
        else:
            final_chunks.extend(sliding_window_chunks(chunk, chunk_size=chunk_size, overlap=overlap))

    # 加 overlap：给后一块拼接前一块末尾片段
    if overlap > 0 and len(final_chunks) > 1:
        with_overlap = [final_chunks[0]]
        for prev, curr in zip(final_chunks, final_chunks[1:]):
            prefix = prev[-overlap:] if len(prev) > overlap else prev
            with_overlap.append((prefix + curr).strip())
        final_chunks = with_overlap

    return [c for c in final_chunks if c.strip()]


# ----------------------------
# 统一出口
# ----------------------------
def chunk_text(
    text: str,
    strategy: str = "sentence",
    chunk_size: int = 800,
    overlap: int = 150,
) -> List[str]:
    strategy = (strategy or "sentence").lower()

    if strategy == "sentence":
        return sentence_aware_chunks(text, chunk_size=chunk_size, overlap=overlap)
    if strategy == "recursive":
        return recursive_chunks(text, chunk_size=chunk_size, overlap=overlap)

    raise ValueError(f"不支持的 strategy: {strategy}")



def build_chunks_for_doc(
    doc: Dict,
    chunk_size: int = 800,
    overlap: int = 150,
    strategy: str = "sentence",
) -> List[Dict]:
    text = doc.get("text", "")
    chunk_texts = chunk_text(text, strategy=strategy, chunk_size=chunk_size, overlap=overlap)

    chunks = []
    for i, chunk_text_item in enumerate(chunk_texts):
        chunks.append(
            {
                "chunk_id": f"{doc['doc_id']}_{i:04d}",
                "doc_id": doc["doc_id"],
                "title": doc.get("title", ""),
                "text": chunk_text_item,
                "metadata": {
                    **doc.get("metadata", {}),
                    "chunk_index": i,
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "chunk_strategy": strategy,
                },
            }
        )
    return chunks
