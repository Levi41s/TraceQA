# TraceQA

**A retrieval-augmented QA workbench for Chinese computer science notes.** Compare six retrieval pipelines on the same question, inspect the supporting passage, and see when the system declines to answer.

[中文说明](README.zh-CN.md) · [Quick start](#quick-start) · [Evaluation report](REPORT.md#neural-retrieval) · [Query-level results](results/neural/details.csv)

![For the deadlock query, cross-encoder reranking moved the relevant note from rank five to rank one.](docs/ranking.svg)

The example above translates a real [Chinese development query](questions.tsv). It describes a deadlock without naming it. BM25 alone found the right note first, but fusing BM25 with dense retrieval moved it down to fifth. Reranking recovered it. This is why the project records intermediate ranks alongside the final answer.

## What changed after reranking?

On 32 in-scope development questions, reranking the top 12 candidates improved first-place hits from **28 to 30**. The median search took **32.72 ms** instead of **3.87 ms**. The full pipeline also declined five in-scope questions, including three with the right passage ranked first. Ranking quality and answer coverage need separate checks.

| Method | Top 1 | Top 5 | MRR@5 | Median search |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 28/32 | 29/32 | 0.891 | 0.10 ms |
| TF-IDF cosine | 28/32 | 31/32 | 0.907 | 0.09 ms |
| Lexical rank fusion | 28/32 | 31/32 | 0.903 | 0.12 ms |
| BGE + FAISS | 27/32 | 29/32 | 0.870 | 4.22 ms |
| BM25 + BGE | 28/32 | 30/32 | 0.888 | 3.87 ms |
| **BM25 + BGE + reranker** | **30/32** | **31/32** | **0.945** | 32.72 ms |

The 40 prompts include 16 direct questions, 16 paraphrases and 8 unsupported questions. Ranking metrics use the first 32. Timings cover a warm pass over all 40 on an RTX 4060 Laptop GPU with CPU FAISS. The table uses the 420-character limit and 64-character overlap. These are development-set retrieval measurements. Generated-answer accuracy and generalization remain unmeasured. [Compare shorter chunks](results/neural-short/summary.json) or inspect [failure cases](REPORT.md).

## Quick start

Python 3.11 and a browser are enough for the local demo after installing the base dependencies. The UI is in Chinese. The default mode shows the source text, with no API key or model download.

**Windows PowerShell**

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python app.py

On Windows, double-clicking **Run.cmd** also starts the local demo. On macOS or Linux use the following commands.

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python app.py

Select the operating systems example, submit the question and click **[1]** to inspect the source passage. Open **检索实验** to compare the saved runs without loading the neural models. To ask about your own material, import a text-based PDF, Markdown file or UTF-8 text file under **文档库**. Scanned images require separate OCR.

### Neural retrieval

From an activated environment, install a compatible PyTorch build and the neural dependencies. The launcher fetches approximately 1.23 GB of verified BAAI assets from ModelScope on first use. It selects CUDA FP16 when available with sufficient free memory, otherwise CPU FP32.

    python -m pip install -r neural.txt
    python start_neural.py

The neural launcher defaults to **混合 + BGE 重排**. Select **BM25 + BGE** for a comparison without the reranker. A citation shows the source file, heading or PDF page and the rank change. Set TRACEQA_MODELS to use a model directory outside the repository. Set TRACEQA_DEVICE to cpu to force CPU inference.

### How evidence reaches an answer

1. [Parse and store](library_db.py) passages by heading or page in SQLite. Rebuild the in-memory index after collection changes.
2. [Rank passages](retrieval.py) with BM25 and cosine search over normalized 512-dimensional [BGE embeddings](https://huggingface.co/BAAI/bge-small-zh-v1.5). FAISS IndexFlatIP computes exact inner products.
3. Fuse two lists of up to 30 candidates with reciprocal rank fusion. [Score up to 12 pairs](neural.py) with [BGE reranker](https://huggingface.co/BAAI/bge-reranker-base). The evidence gate may reject the top passage.
4. [Return an excerpt or generate a response](engine.py). Strict RAG answers from evidence. Smart RAG labels a fallback to the model’s own knowledge. Direct mode skips retrieval. Citation validation checks numbering only.

Optional DeepSeek generation uses DEEPSEEK_API_KEY from a local .env file or the environment. Copy [.env.example](.env.example) locally, add your key and restart. Online modes send the question and, for grounded requests, selected passages to the provider. Smart mode can incur two calls. The app stores local text and recent questions in an unencrypted SQLite file. Use trusted documents and keep the server on loopback.

## Reproduce the study

Run these commands from the project root in the active environment. The first two only require base dependencies. The last two use real model weights. Evaluation uses the four [sample notes](notes/) and never calls a generation provider.

    python -m unittest discover -v
    python evaluate.py --out .cache/lexical
    python start_neural.py --test
    python start_neural.py --evaluate

The last command refreshes [standard](results/neural/) and [short](results/neural-short/) snapshots. Local tests cover 28 base cases and four additional real-model cases. [GitHub Actions](.github/workflows/tests.yml) runs the base suite, a JavaScript syntax check and a lexical benchmark. The provider tests use a loopback fixture.

## Scope and attribution

This is an AI-assisted educational prototype. Code, short example notes, synthetic questions and report text were developed with coding-assistant support. It uses pretrained checkpoints. No credentials, personal documents, chat logs or model weights are distributed. See the [full study](REPORT.md) for parameters, measured hardware and limitations.
