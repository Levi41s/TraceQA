"""BGE CLS embeddings and joint relevance scores. Offline inference from pinned assets."""

import os
from functools import lru_cache

from weights import ASSETS, MANIFEST, verified


@lru_cache(maxsize=1)
def device():
    import torch

    preference = os.environ.get("TRACEQA_DEVICE", "auto")
    if preference not in ("auto", "cpu", "cuda"):
        raise ValueError("TRACEQA_DEVICE must be auto, cpu or cuda")
    if preference != "cpu" and torch.cuda.is_available():
        if preference == "cuda" or torch.cuda.mem_get_info()[0] >= 1800 * 1024**2:
            return "cuda"
    if preference == "cuda":
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(min(6, torch.get_num_threads()))
    return "cpu"


class BGE:
    def __init__(self, name, rerank=False):
        import torch
        from transformers import (
            AutoModel,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        folder = ASSETS / name
        for file, (size, digest) in MANIFEST[name].items():
            if not verified(folder / file, size, digest):
                raise RuntimeError(f"Missing or corrupt {name}/{file}. Run weights.py")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(folder), local_files_only=True, trust_remote_code=False
        )
        factory = AutoModelForSequenceClassification if rerank else AutoModel
        self.model = factory.from_pretrained(
            str(folder),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            dtype=torch.float16 if device() == "cuda" else torch.float32,
        )
        self.model.eval().to(device())
        self.rerank = rerank

    def _run(self, items, batch_size):
        import torch

        batches = []
        with torch.inference_mode():
            for start in range(0, len(items), batch_size):
                batch = items[start : start + batch_size]
                args = (
                    ([q for q, _ in batch], [t for _, t in batch])
                    if self.rerank
                    else (batch,)
                )
                tokens = self.tokenizer(
                    *args,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device())
                output = self.model(**tokens, return_dict=True)
                if self.rerank:
                    data = output.logits.float().reshape(-1)
                else:
                    data = torch.nn.functional.normalize(
                        output.last_hidden_state[:, 0].float(), dim=1
                    )
                if not torch.isfinite(data).all():
                    raise FloatingPointError("Nonfinite model output")
                batches.append(data.cpu())
        return torch.cat(batches).numpy()

    def encode(self, texts, batch_size=8, **kwargs):
        # This checkpoint's Chinese WordPiece vocabulary contains lower-case acronyms.
        return self._run([text.lower() for text in texts], min(8, batch_size))

    def predict(self, pairs, batch_size=4, **kwargs):
        return self._run(pairs, min(4, batch_size))


@lru_cache(maxsize=1)
def encoder():
    return BGE("bge-small-zh-v1.5")


@lru_cache(maxsize=1)
def cross():
    return BGE("bge-reranker-base", rerank=True)


def runtime():
    import faiss
    import torch
    import transformers

    return dict(
        device=device(),
        hardware=torch.cuda.get_device_name() if device() == "cuda" else "CPU",
        dtype="fp16" if device() == "cuda" else "fp32",
        torch=torch.__version__,
        transformers=transformers.__version__,
        faiss=faiss.__version__,
        embedding="BAAI/bge-small-zh-v1.5",
        reranker="BAAI/bge-reranker-base",
    )


if __name__ == "__main__":
    print(device(), flush=True)
    print(
        encoder().encode(["什么是死锁？", "并发进程相互等待资源", "篮球比赛"])
        @ encoder().encode(["什么是死锁？"]).T
    )
    print(
        cross().predict(
            [("什么是死锁？", "并发进程相互等待资源"), ("什么是死锁？", "篮球比赛")]
        )
    )
