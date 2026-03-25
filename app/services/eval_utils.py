import re
import string

CN_PUNCT = "，。！？；：（）【】《》、“”‘’—…·"

def normalize_zh_answer(text: str) -> str:
    if not text:
        return ""

    text = text.strip().lower()

    # 去空白
    text = re.sub(r"\s+", "", text)

    # 去中英文标点
    all_punct = string.punctuation + CN_PUNCT
    text = "".join(ch for ch in text if ch not in all_punct)

    return text

def exact_match_score(pred: str, gold: str) -> float:
    return 1.0 if normalize_zh_answer(pred) == normalize_zh_answer(gold) else 0.0

def f1_score(pred: str, gold: str) -> float:
    pred_tokens = list(normalize_zh_answer(pred))
    gold_tokens = list(normalize_zh_answer(gold))

    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 0.0

    common = {}
    for t in pred_tokens:
        common[t] = min(pred_tokens.count(t), gold_tokens.count(t))

    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths):
    return max(metric_fn(prediction, gt) for gt in ground_truths)