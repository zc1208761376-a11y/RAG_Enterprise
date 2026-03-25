from transformers import pipeline
import torch

class ChineseReader:
    def __init__(self):
        if torch.cuda.is_available():
            device = 0
            print("ChineseReader 使用 GPU")
        else:
            device = -1
            print("ChineseReader 使用 CPU")

        self.qa = pipeline(
            "question-answering",
            model="real-jiakai/bert-base-chinese-finetuned-cmrc2018",
            tokenizer="real-jiakai/bert-base-chinese-finetuned-cmrc2018",
            device=device
        )

    def answer_from_context(self, question: str, context: str):
        result = self.qa(question=question, context=context)
        return {
            "answer": result["answer"],
            "score": float(result["score"]),
            "start": int(result["start"]),
            "end": int(result["end"])
        }