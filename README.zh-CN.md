# TraceQA · 中文知识问答与检索实验

[English](README.md) · [完整实验报告](REPORT.md) · [逐题记录](results/neural/details.csv)

同一道题，检索方法变了，排在第一的资料也可能变。TraceQA 可以对照六种检索结果，查看答案引用的原文，并检查哪些题目被系统拒答。

## 先试一道题

> 多个进程互相占用对方需要的资源，导致所有进程都无法继续执行，这是什么现象？

在内置资料中，BM25 单独检索时，“死锁与必要条件”排第一。融合 BGE 后它退到第五，交叉编码器重排后又回到第一。可以在网页中打开候选来源核对名次。

![死锁问题的排名变化](docs/ranking.svg)

## 使用方法

使用 Python 3.11。在 Windows 上双击 Run.cmd 启动基础版。首次使用会创建虚拟环境并安装依赖。四门课的内置笔记和保存的六组实验结果都可以离线浏览。打开“文档库”可以导入文本 PDF、Markdown 或 UTF-8 TXT，扫描件需先做 OCR。

如需实时运行 BGE 和 FAISS，在项目根目录打开 PowerShell，执行以下命令。显卡用户可先为虚拟环境安装兼容 CUDA 的 PyTorch。

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r neural.txt
    .\.venv\Scripts\python.exe start_neural.py

首次启动从 ModelScope 获取约 1.23 GB 权重并按清单校验。后续可用 Run-Neural.cmd 启动。默认选择“混合 + BGE 重排”和“本地摘录”。切换到“纯大模型”会跳过检索。严格 RAG 在依据不足时拒答，智能 RAG 可能再调用一次模型并标注答案来源。

需要云端生成时，在本地将 .env.example 复制为 .env，填写自己的 DEEPSEEK_API_KEY 后重启。云端模式可能发送问题和资料片段，并产生费用。请勿上传密钥、数据库和私人文档。

## 实验结果怎么读

标准分块下，32 道库内题的第一名命中数从融合检索的 28 道增加到重排后的 30 道。检索耗时中位数从 3.87 ms 增至 32.72 ms。重排模式的证据门槛拒绝了 8 道库外题中的 7 道，也拒绝了 5 道库内题。指标只反映这组开发题上的检索与拒答表现。

复现命令和模型链接见 [英文说明](README.md#reproduce-the-study)。项目使用 AI 辅助开发，示例资料与问题仅用于演示和实验。
