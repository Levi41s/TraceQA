# TraceQA | Retrieval study

**Research question**

How do lexical fusion, dense retrieval and cross-encoder reranking affect retrieval quality, latency and abstention on Chinese course notes? [Jump to neural results](#neural-retrieval).

## Setup

Four authored Markdown files contain 40 sections covering operating systems, computer architecture, data structures and computer networks. The 40 synthetic prompts in questions.tsv consist of 16 direct queries, 16 paraphrases and eight questions without sufficient supporting text. Each in-scope query has one target heading. The sample notes and queries were created with AI assistance for development. This is a diagnostic set with no independent holdout.

The index combines heading and body. BM25 uses adjacent Chinese character pairs and Latin or numeric tokens with k1 = 1.5 and b = 0.75. The cosine method adds individual Chinese characters with a relative weight of 0.45 and applies logarithmic term frequency and smoothed inverse document frequency. A small stop list removes frequent question terms. Both methods are lexical. Reciprocal rank fusion (RRF) sums 1/(20 + rank) over the top 30 from each list. Ties follow the source order.

Splits stay inside headings. The standard maximum length of 420 characters with 64 characters of overlap leaves all 40 sections intact. A second run with a limit of 72 and overlap of 16 creates 66 chunks. When a section spans chunks, any hit on that section counts, even if the chunk alone lacks the complete answer.

## Measured retrieval results

| Chunk size / overlap | Method | R@1 | R@3 | R@5 | MRR@5 |
| --- | --- | ---: | ---: | ---: | ---: |
| 420 / 64 | BM25 | 87.50% | 90.63% | 90.63% | 0.891 |
| 420 / 64 | TF-IDF | 87.50% | 93.75% | 96.88% | 0.907 |
| 420 / 64 | RRF | 87.50% | 90.63% | 96.88% | 0.903 |
| 72 / 16 | BM25 | 87.50% | 90.63% | 93.75% | 0.897 |
| 72 / 16 | TF-IDF | 87.50% | 93.75% | 93.75% | 0.901 |
| 72 / 16 | RRF | 87.50% | 90.63% | 93.75% | 0.898 |

Each of the 32 in-scope queries contributes one hit if its heading appears within the first K results. With one relevant heading per query, this is also the hit rate. MRR@5 averages the reciprocal rank of the first matching result, assigning zero to a miss. Scores are measured before the evidence gate. Timings in the CSV files are warm, single-pass measurements of the search call, including shared score calculations. They exclude parsing, index construction, networking and model generation. They should not be used as isolated algorithm speed comparisons.

## Interpretation

With the longer chunks, BM25 retrieved 29 of 32 targets within five results. TF-IDF and RRF each retrieved 31. All three ranked 28 targets first, including every direct query and 12 of 16 paraphrases. TF-IDF achieved the highest MRR@5. The extra two hits for fusion over BM25 did not improve first-position quality. For a local interface showing one excerpt, the data do not justify claiming that fusion gives better answers.

The shorter setting changed top-five retrieval in opposite directions for BM25 and fusion. Multiple chunks from one section can occupy several positions. Comparing an additional deduplicated ranking would help separate this effect from the impact of shorter contexts.

## Error analysis

- **Coverage.** The revised deadlock note includes the resource-wait explanation. All methods retrieved it for the indirect example. The earlier seven-note exercise had different text, so a before-and-after comparison would confound corpus changes with ranking changes.
- **Vocabulary gap.** The question about scheduling courses with prerequisites failed to retrieve topological sorting in the first five fused results. The neural extension below repeats this query without changing the corpus.
- **Evidence selection.** The gate requires a minimum cosine similarity of 0.068 and one matching lexical token, or two for queries with five or more unique lexical tokens. This rule was adjusted after examining development examples. With standard chunks the fused method rejected 5 of 8 unsupported questions and incorrectly rejected 3 of 32 in-scope questions. The question about TCP RFC numbers still passes because it shares the protocol name and handshake terminology. With short chunks it rejected 6 of 8 unsupported questions and 3 of 32 in-scope questions.
- **Generation.** The application checks citation presence and numeric bounds. A valid number can still cite an irrelevant sentence. The provider was simulated during integration tests. No answer accuracy or hallucination reduction was measured. The neural retrieval extension below evaluates ranking separately.

## Reproduction and next experiment

See [default traces](results/details.csv), [short traces](results/short/details.csv), [labels](questions.tsv) and the [reproduction commands](README.md). For a stronger study, freeze the chosen settings and build a disjoint set from new documents. Label answer spans, evaluate source sufficiency and have a second reader check generated claims against those spans.

## Neural retrieval

**What changed**

We kept the same questions, passage boundaries and relevance labels. For the new run, [standard traces](results/neural/details.csv) and [short traces](results/neural-short/details.csv) contain all six methods, including remeasured lexical baselines. Each configuration covers 40 prompts. The two runs contain 480 query–method records, not 480 independent questions. The corpus and prompts were developed together, so these are diagnostic results.

The BGE encoder maps each lowercased passage to a unit vector using the first token of the last hidden layer. Only queries receive a retrieval instruction. FAISS searches by exact inner product. The fused method combines up to 30 BM25 candidates and 30 BGE candidates with RRF (constant 20). The final method scores the first 12 fused candidates jointly with the query. Both networks truncate inputs at 512 tokens. The cross-encoder outputs a raw logit, not a probability.

### Standard chunks (40 sections)

| Method | Top 1 | Top 5 | MRR@5 | Median search | Unsupported rejected | In-scope rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 28/32 | 29/32 | 0.891 | 0.10 ms | 5/8 | 3/32 |
| TF-IDF | 28/32 | 31/32 | 0.907 | 0.09 ms | 5/8 | 3/32 |
| Lexical RRF | 28/32 | 31/32 | 0.903 | 0.12 ms | 5/8 | 3/32 |
| BGE + FAISS | 27/32 | 29/32 | 0.870 | 4.22 ms | 6/8 | 5/32 |
| BM25 + BGE | 28/32 | 30/32 | 0.888 | 3.87 ms | 5/8 | 3/32 |
| BM25 + BGE + reranker | 30/32 | 31/32 | 0.945 | 32.72 ms | 7/8 | 5/32 |

**Reading the trade-off**

The cross-encoder raised top-one hits from 28 to 30 relative to its own fused candidate list. It moved the correct sections for the deadlock and sequential array access questions from fifth to first. All 16 direct prompts already ranked first. Top-one paraphrase hits increased from 12 to 14. At the shorter setting, reranking moved from 29 to 30 top-one hits relative to BM25 + BGE, with top-five hits unchanged at 30.

A retrieval hit does not guarantee an answer. The reranker gate requires a nonnegative top logit. Dense and fused modes allow a cosine score of at least 0.62 or a pass under the lexical gate. Comparing rejection counts therefore tests combined policies. In the standard reranked run, three correct top results were suppressed by the gate, including sequential array access. The other two rejected in-scope prompts had the wrong top result. A question about TCP RFC numbers still passed despite missing evidence. A held-out sufficiency dataset would be needed to set a threshold with a defensible error trade-off.

**Environment and scope**

Actual checkpoint inference ran on an RTX 4060 Laptop GPU with FP16 weights, PyTorch 2.11.0+cu128 and Transformers 5.17.0. FAISS 1.13.2 indexed CPU float32 vectors. Measured medians cover one warm pass over the 40 prompts and exclude model loading, initial index construction and generation. The study did not call DeepSeek. Single-pass timing differences of fractions of a millisecond should not be interpreted as stable gains.
