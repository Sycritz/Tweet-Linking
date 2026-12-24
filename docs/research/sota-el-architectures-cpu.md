# SOTA End-to-End Entity Linking Architectures, Training Recipes, and CPU Serving Tradeoffs

> **Research Ticket**: [Sycritz/Tweet-Linking#3](https://github.com/Sycritz/Tweet-Linking/issues/3)  
> **Scope**: English-only End-to-End Entity Linking (Mention Detection $\rightarrow$ Candidate Retrieval $\rightarrow$ Collective Disambiguation $\rightarrow$ NIL Abstention) for short, noisy tweets under strict **\$0/month CPU-only live serving** and **free-tier offline GPU training (Kaggle 2×T4 16 GB×2, 12h/session, 30h/week; optional Colab fallback)**.  
> **Discipline**: All benchmark numbers, parameter counts, and training costs are verified directly against primary sources (arXiv/ACL papers, official GitHub source code, and Hugging Face model cards). Analytical engineering calculations (e.g., FAISS index byte counts and ONNX INT8 latency projections) are explicitly marked as *calculated* or *estimated* with underlying formulas and primary scaling references.

---

## 1. Executive Summary & Architectural Recommendation

Modern open-weight End-to-End Entity Linking (EL) has bifurcated into two viable paths for **short-text tweet linking under \$0 CPU serving**, while classic autoregressive (`GENRE`) and multi-pass QA (`EntQA`) systems—alongside live 8B–32B LLM selectors—are disqualified by latency, RAM, or compute cost.

### Ranked Recommendations for `Sycritz/Tweet-Linking`

1. **#1 Recommended — Tweet-Adapted Hybrid Modular Neural + Calibrated Statistical Pipeline**  
   *Pipeline*: Tweet-adapted Mention Detector (`DeBERTa-v3-small` or `twitter-roberta-base` fine-tuned on `TweetNER7` + tweet EL corpora + `#hashtag`/`@handle` normalizer) $\rightarrow$ Hybrid Candidate Retriever (mmap LMDB/SQLite alias prior $\hat{P}(e \mid m)$ + lexical/char-ngram BM25 + quantized 384-dim `e5-small` FAISS `IVF-SQ8` dense index over curated 500K–2M Wikipedia/Wikidata entities) $\rightarrow$ Compact Neural Scorer (`VerbalizED`-style `Title + Description + Categories` dual-encoder trained with hard negatives and EMNLP 2024 Counterfactual Fine-Tuning `CFT`, or distilled `DeBERTa-v3-xsmall` cross-encoder) + Pairwise Collective Coherence $\rightarrow$ Regularized Calibrated Meta-Reranker (Logistic / LightGBM / Shallow MLP) + Temperature-Scaled Conformal / Selective NIL & NoC Abstention.
   - **Why #1**: Fits **Kaggle 2×T4** cleanly (modular stages train in 1–4h each), serves on **2 vCPU in ~60–140 ms/tweet** (ONNX Runtime INT8) within **~0.8–1.8 GB total RAM** (fits Hugging Face Spaces 16 GB effortlessly and even 2 GB Cloud Run/Render envelopes), directly solves tweet-specific failure modes (unsegmented `#hashtags`, `@handles`, slang, typos, overshadowed entities), and delivers **gold-standard XAI and statistical rigor** (explicit prior vs. lexical vs. dense vs. type vs. coherence feature waterfall per candidate, calibrated posterior probabilities, top-1/top-2 margin, NIL vs. NoC separation, and live risk-coverage abstention control).

2. **#2 Strongest Single-Model End-to-End Contender (or Stage-3 Alternative) — Compact Tweet-Adapted `ReLiK-Small` with Quantized / Hybrid Index**  
   *Architecture*: Sapienza NLP's `ReLiK-Small` (`DeBERTa-v3-small` single-pass span+linking reader with explicit `<ST0>` NIL token and implicit full self-attention collective coherence), replacing its heavy 18.1 GB FP32 `5.9M × 768d` dense index with a quantized `IVF-SQ8`/`IVF-PQ` 384-dim or hybrid alias+dense retriever, and capping retrieved candidates to $K=24\text{–}32$ for short tweets.
   - **Why #2**: Highest published single-model GERBIL micro-F1 on tweets (**Derczynski `55.6` for Small/Base, `56.3` for Large**), zero-shot capable (no static alias dictionary required), supports nested/overlapping mentions, and fine-tunes from released checkpoints on **Kaggle 2×T4 in <2–6h**. Tradeoff: slightly less transparent feature decomposition than the modular reranker (no explicit prior-vs-type-vs-coherence score waterfall) and higher RAM if retaining a 2M–5.9M dense index.

3. **#3 Strong Zero-Shot Pretrained Baseline — Fine-Tuned `ReFinED` (`wikipedia_model` / `questions_model`)**  
   - **Why #3**: Blazing-fast CPU inference out of the box (29.7s for all 231 AIDA news articles on CPU), clever mmap LMDB + `np.memmap` disk-backed lookups, 1,400 fine-grained Wikidata entity types, and clean built-in XAI (`Span` object). However, its hard dependency on an exact `wiki_pem` alias dictionary hurts noisy tweets (**Derczynski `50.7`** vs. ReLiK `56.3`), it lacks collective coherence, its 48h 4×V100 pretraining cannot be reproduced on Kaggle, and its official codebase has aging dependencies (~4 years without updates). Best used as a **strong published baseline** for comparative evaluation.

4. **#4 Not Recommended for Open-Domain Tweets — `SpEL` (`SpEL-base-500K`)**  
   - **Why #4**: Clever zero-index subword token classification over fixed entity vocabularies, strong on AIDA (`85.5–88.6` shrunk / `82.3` 500K), and tiny downstream fine-tuning cost. However, a closed 500K head **cannot perform zero-shot linking** on emerging tweet entities/viral handles, requires **~2.04 GB FP32 RAM** just for `500K × 768` head weights + heavy CPU matmul unless candidate-masked, and exposes weak XAI (opaque entity-ID logits only).

5. **Disqualified for Live \$0 CPU Serving — `GENRE`, `EntQA`, `BLINK-large`, `BELA`, Live LLM Selectors (`OneNet`, `RAISED`, `LELA`, `EntGPT`)**  
   - Autoregressive constrained beam search (`GENRE`: 38 min on RTX 4090), $K=100$ cross-encoder passes per window (`EntQA`: 20 min on A100, >24 GB VRAM), 24 GB dense indices (`BLINK-large`), or 8B–32B LLMs cannot run on free-tier CPUs. **Best role for LLMs**: strictly *offline* hard-negative mining, noisy tweet data augmentation, or teacher distillation into our compact CPU student.

---

## 2. Master Benchmark & Systems Comparison Matrix

### 2.1 End-to-End Entity Linking Benchmarks (GERBIL InKB Strong Annotation Match Micro-F1)

All GERBIL numbers below are **published primary-source figures** (strong mention match + InKB link match, except where noted).

| Model / Architecture | Year | AIDA-B | MSNBC | **Der (Tweets)** | KORE50 | R128 | R500 | OKE15 | OKE16 | **GERBIL Avg** | Published Speed (AIDA test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **GENRE** (`BART-large`, 406M) | 2021 | 83.7 | 73.7 | 54.1 | 60.7 | 46.7 | 40.3 | 56.1 | 50.0 | 58.2 | 38:00 (RTX 4090) / 2100s (V100) |
| **EntQA** (`BLINK` + `ELECTRA-large`, ~1B) | 2022 | 85.8 | 72.1 | 52.9 | 64.5 | 54.1 | 41.9 | 61.3 | 52.8 | 60.5 | 20:00 (A100; OOM on 24GB 4090) |
| **ReFinED** (Wikipedia zero-shot, 154M) | 2022 | 77.8 | — | 49.0 | — | — | — | — | — | 60.0 | — |
| **ReFinED** (fine-tuned, 154M) | 2022 | 84.0 *(85.0 repo)* | 71.8 *(75.1 repo)* | 50.7 | 64.7 | **58.1** | 42.0 | 64.4 | **59.1** | 61.9 | **29.7s CPU** (231 AIDA docs) / 15s V100 |
| **BELA** (`XLM-R-large`, 550M, multilingual) | 2023 | 74.5 | — | — | — | — | — | — | — | — | Fast GPU single-pass |
| **SpEL-base** (AIDA-shrunk 5.6K, no cnds) | 2023 | 85.5 *(88.1 PPR)* | — | — | — | — | — | — | — | — | 0.25s/doc (GTX 1060) |
| **SpEL-base-500K** (open 500K, no cnds) | 2023/24 | 82.3 *(testc: 73.7)* | — | — | — | — | — | — | — | — | Unmasked 500K matmul heavy on CPU |
| **ReLiK-Small** (`E5-base` + `DeBERTa-v3-small`) | 2024 | 82.2 | 72.7 | 55.6 | 68.3 | 48.0 | 42.3 | 62.7 | 53.6 | 60.7 *(OOD 57.6)* | **00:29** (RTX 4090) |
| **ReLiK-Base** (`E5-base` + `DeBERTa-v3-base`, 289M) | 2024 | 85.3 | 72.3 | 55.6 | 68.0 | 48.1 | 41.6 | 62.5 | 52.3 | 60.7 *(OOD 57.2)* | **00:29** (RTX 4090) |
| **ReLiK-Large** (`E5-base` + `DeBERTa-v3-large`, 543M) | 2024 | **86.4** | **75.0** | **56.3** | **72.8** | 51.7 | **43.0** | **65.1** | 57.2 | **63.4** *(OOD 60.2)* | 01:46 (RTX 4090) |

*Sources: Orlando et al. (2024/2025, arXiv:2408.00103v3 Table 1 & HF `sapienzanlp/relik-entity-linking-small`), Ayoola et al. (NAACL 2022 Table 3 & `amazon-science/ReFinED` README), Shavarani & Sarkar (EMNLP 2023 Tables 1 & 4; NAACL 2024 Table 1), Plekhanov et al. (2023, arXiv:2306.08896v1).*  
*Note on SpEL `PPRforNED` (88.1–88.6): FusionED (arXiv:2404.01626v2) and ZELDA highlight that `PPRforNED` candidate sets are heavily tailored to AIDA test documents; unassisted (`no cnds`) or open-domain `500K` numbers are the apples-to-apples benchmark.*

### 2.2 Entity Disambiguation Benchmarks on Tweets & Overshadowed Entities (ZELDA, 821K Entities)

ZELDA evaluates realistic **candidate-list-free** disambiguation including **Tweeki (tweets)** and **ShadowLinks-Shadow (hard overshadowed entities where surface-form priors fail)**.

| Model (ED Only, ZELDA) | Year | AIDA-B | **Tweeki (Tweets)** | **Shadow-Shadow** | ZELDA Avg | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **GENRE-CL** (w/ candidate list) | 2021 | — | 80.1 | 37.3 | — | Collapses on overshadowed entities |
| **GENRE-ALL** (unconstrained) | 2021 | — | 75.9 | — | — | Slow autoregressive beam search |
| **FEVRY-CL** | 2020 | — | — | 31.9 | — | Severe popularity shortcut bias |
| **FusionED** (`FLAN-T5-base`, 220M) | 2024 | — | 81.4 | 41.5 | 78.7 | Trained on 12×V100 32GB |
| **VerbalizED** (`DeBERTa` dual-encoder, base) | 2025 | 88.2 | 78.9 | **66.3** | 81.0 *(82.3 iter)* | Single-pass dual-encoder; beats GENRE/FusionED by +25–29 pts on Shadow |
| **RAISED** (`BM25 + LLM`, training-free) | 2026 | — | 85.2 | — | 86.3 *(90.7 abst.)* | Cloud/GPU LLM (not CPU-servable); upper-bound reference |
| **RAISED** (`VerbalizED + GPT-5.4-mini`) | 2026 | — | **89.0** | — | **88.5** | Hybrid dense retriever + frontier LLM; useful offline teacher |

*Sources: Rücker & Akbik (ACL 2025, `2025.acl-long.764` Table 7), Wang et al. (2024, arXiv:2404.01626v2), Polat et al. (2026, arXiv:2608.27470).*

### 2.3 Systems, Compute, CPU Serving & XAI Summary Matrix (Top 4 Viable Contenders)

| Criterion | **#1 Hybrid Modular Neural + Calibrated Statistical** | **#2 Compact ReLiK-Small (+ Quantized/Hybrid Index)** | **#3 Fine-Tuned ReFinED (`wikipedia_model`)** | **#4 SpEL (`SpEL-base-500K`)** |
| :--- | :--- | :--- | :--- | :--- |
| **End-to-End Tweet Quality** | **High** (tweet-adapted MD + hybrid alias/lexical/dense recall + `CFT` debiasing + coherence) | **Highest single-model SOTA** (Derczynski `55.6–56.3`, zero-shot capable, nested spans) | **Medium** (Derczynski `50.7`; `wiki_pem` misses tweet slang/typos/`#hashtags`) | **Low-Medium** (closed 500K vocab fails emerging/OOV tweet entities) |
| **Kaggle 2×T4 Trainability** | **Excellent** (each stage 1–4h on 1–2×T4; fully reproducible from scratch) | **Good (fine-tune)** (2–6h from released ckpts; full 5.9M BLINK pretrain heavy) | **Fine-tune only** (<2h on 1×T4; pretraining took 48h on 4×V100) | **Fine-tune only** (<1h shrunk; full 3.05M Wiki pretrain needs 2×24GB GPUs) |
| **Model Weights (INT8 ONNX)** | **~200–300 MB** (MD + 384d bi-encoder + compact scorer + GBDT/LogReg) | **~180–260 MB** (`e5-small`/`base` INT8 + `DeBERTa-v3-small` INT8) | **~160–200 MB** (`roberta-base` + 2L desc encoder INT8) | **~510 MB INT8** (~2.04 GB FP32 due to 500K×768 classification head) |
| **KB Index RAM (Calculated)** | **~0.5–1.2 GB** (mmap LMDB alias/BM25 + 500K–2M×384d FAISS `IVF-SQ8`) | **~0.8–2.5 GB** if quantized/pruned (**18.1 GB** raw default 5.9M×768d FP32!) | **Low RSS (~0.5–1.5 GB)** via mmap LMDB + optional 3.6 GB FP16 memmap | **0 MB external index** (absorbed into 1.54 GB FP32 / 384 MB INT8 head) |
| **Est. CPU Latency / Tweet** (2 vCPU, ONNX INT8) | **~60–140 ms** *(estimated)* | **~70–170 ms** *(estimated w/ $K=24\text{–}32$)* | **~50–120 ms** *(derived from 129 ms/news-doc FP32)* | **~120–350 ms** *(unmasked 500K matmul bottleneck)* |
| **Collective Coherence** | **Explicit** (pairwise co-occurring mention coherence features in reranker) | **Implicit** (bidirectional self-attention across tweet + all $K$ candidates) | **None** (independent per mention; KBED follow-up is 5.5× slower) | **Implicit** (encoder self-attention only; no entity-entity features) |
| **NIL / Abstention** | **Principled** (calibrated posterior + top-1/top-2 margin + NIL vs. NoC + conformal risk) | **Explicit `<ST0>` NME token** (can add post-hoc temp scaling + margin) | **Fixed NIL logit `0`** (thresholdable confidence score) | **Token class `O`** (no explicit missing-entity vs. non-mention split) |
| **XAI Signals for Web App** | **Gold-Standard** (span probs, full prior/lexical/dense/type/coherence waterfall, calibrated risk-coverage) | **Strong** (span start/end probs, retriever scores, reader softmax + `<ST0>` margin) | **Strong** (`wiki_pem` prior, 1,400 Wikidata types, 3-term linear score breakdown) | **Weak** (token-level opaque entity ID probabilities only) |

---

## 3. Deep-Dive Architecture Evaluations

### 3.1 ReLiK — Retrieve, Read and LinK (Orlando et al., Findings of ACL 2024 / arXiv:2408.00103v3)

*Primary Sources*: [arXiv:2408.00103v3](https://arxiv.org/abs/2408.00103), [SapienzaNLP/relik](https://github.com/SapienzaNLP/relik), [HF `sapienzanlp/relik-entity-linking-small`](https://huggingface.co/sapienzanlp/relik-entity-linking-small), [HF `sapienzanlp/relik-retriever-e5-base-v2-aida-blink-wikipedia-2Mpopular-index`](https://huggingface.co/sapienzanlp/relik-retriever-e5-base-v2-aida-blink-wikipedia-2Mpopular-index).

1. **Architecture & 5-Stage Mechanics**:
   - **Candidate Retrieval (Dense Passage Retriever)**: Uses a shared bi-encoder (`intfloat/e5-base-v2`, 109M params, 768-dim for EL; `e5-small`, 33M, 384-dim for RE) encoding a sliding text window ($W=32$ words, stride 16 — naturally covering an entire tweet in a single window!) and entity descriptions (Wikipedia title + opening paragraph from KILT, $|\mathcal{E}| = 5.9\text{M}$). Trained with multi-label Noise Contrastive Estimation (NCE) using 400 in-batch negatives plus 15 mined hard negatives.
   - **Joint Mention Detection + Disambiguation (Single-Pass Reader)**: Uses `DeBERTa-v3` (`small`: 141M total / 44M backbone; `base`: 183M; `large`: 434M). Concatenates the tweet and top-$K$ retrieved entity titles in a **single input sequence**:
     `q [SEP] <ST0> <ST1> e_1 <ST2> e_2 ... <ST_K> e_K`
     Only entity **titles** (not full descriptions) are fed into the Reader, enabling $K=100$ candidates in a single forward pass.
     - *Mention Detection*: Predicts span start $p_S(s \mid X)$ and end $p_E(t \mid X, s)$ probabilities over query tokens—natively supporting **nested and overlapping mentions** (unlike BIO tagging).
     - *Disambiguation*: Projects each predicted mention span representation and each special marker token `<ST0>`...`<ST_K>` into a shared space and computes a dot-product softmax over $\{e_0, e_1, \dots, e_K\}$.
   - **Collective Coherence**: **Implicit** — full bidirectional self-attention across all tweet tokens and all $K$ candidate titles allows co-occurring mentions in a tweet to mutually disambiguate one another in one pass.
   - **NIL Abstention**: Explicit dedicated `<ST0>` token representing `NME` (Not My Entity / NIL). Zero static mention-candidate dictionary is needed, making ReLiK natively **zero-shot capable** on slang, hashtags, and unseen aliases.

2. **Published Benchmark Performance (GERBIL InKB Strong Micro-F1, Table 1)**:
   - `ReLiK-Small`: AIDA `82.2`, MSNBC `72.7`, **Derczynski (tweets) `55.6`**, KORE50 `68.3`, R128 `48.0`, R500 `42.3`, OKE15 `62.7`, OKE16 `53.6`, **Tot Avg `60.7`**, **OOD Avg `57.6`** (`00:29` on RTX 4090).
   - `ReLiK-Base` (289M total): AIDA `85.3`, MSNBC `72.3`, **Derczynski `55.6`**, KORE50 `68.0`, R128 `48.1`, R500 `41.6`, OKE15 `62.5`, OKE16 `52.3`, **Tot Avg `60.7`**, **OOD Avg `57.2`** (`00:29` on RTX 4090 — ~40× faster than EntQA and ~78× faster than GENRE).
   - `ReLiK-Large` (543M total): AIDA **`86.4`**, MSNBC **`75.0`**, **Derczynski `56.3`** (SOTA), KORE50 **`72.8`** (+8.3 over EntQA), R128 `51.7`, R500 **`43.0`**, OKE15 **`65.1`**, OKE16 **`57.2`**, **Tot Avg `63.4`**, **OOD Avg `60.2`** (`01:46` on RTX 4090).

3. **Training Recipe & Kaggle 2×T4 Feasibility**:
   - *Official Recipe*: Retriever pretrained on 1M subsampled BLINK windows (110k steps) and fine-tuned on AIDA (5k steps, 12,995 windows, RAdam lr `1e-5`); Reader trained for 50k steps on AIDA with `16-mixed` precision on a single GPU (`relik/reader/conf/training/base.yaml`: `devices: [0]`, `precision: "16-mixed"`).
   - *Kaggle Fit*: **Fine-tuning** `ReLiK-Small` or `ReLiK-Base` from official checkpoints on tweet EL corpora (NEEL2016, Tweeki, Derczynski, AIDA) fits comfortably on **Kaggle 2×T4 16 GB in <2–6 hours**. Full 110k-step BLINK retriever pretraining + encoding all 5.9M KILT descriptions from scratch is heavy (~15–30h on 2×T4); instead, reuse the released retriever weights or fine-tune a compact 384-dim `e5-small` retriever over a curated entity subset.

4. **CPU-Only \$0 Serving Tradeoffs**:
   - **Critical Bottleneck — Default Index RAM**: ReLiK's default dense index stores 5.9M × 768-dim FP32 vectors = **18.1 GB RAM** (calculated: $5.9 \times 10^6 \times 768 \times 4\text{ B}$; FP16 = **9.06 GB**). Even Sapienza's official `2Mpopular` index is **6.14 GB FP32** (**3.07 GB FP16**). On free-tier CPU hosting, **FAISS quantization is mandatory** (e.g., `IVF-SQ8` or `IVF-PQ64`, detailed in Section 4.2) or swapping to a 384-dim `e5-small` / hybrid alias+dense retriever.
   - **Critical Bottleneck — Reader Sequence Length ($K=100$)**: Appending 100 candidate titles to a 30-token tweet produces a ~450–600 token sequence. Because DeBERTa-v3 disentangled relative attention scales quadratically with length, $K=100$ on 2 vCPU FP32 takes ~300–900 ms/tweet *(estimated)*. **Mitigation**: For short 20–40 word tweets (typically 1–4 entities), pruning to **$K=24\text{–}32$** cuts sequence length to ~130–180 tokens (~4–6× compute reduction) and applying ONNX Runtime INT8 adds ~1.9–2.6× speedup $\rightarrow$ **~70–170 ms/tweet** *(estimated)* with `DeBERTa-v3-small`.

5. **XAI Signals & Tweet Failure Modes**:
   - Exposes `RelikOutput` (`spans` with start/end probabilities $p_S, p_E$, `candidates` with retriever cosine/dot scores, full Reader softmax distribution over $e_1\dots e_K$, and explicit `<ST0>` NIL probability + top-1/top-2 margin).
   - *Weakness on Tweets*: Candidate titles alone in the Reader can still be ambiguous for very short tweets with cryptic abbreviations or unsegmented `#hashtags` if the retriever misses the true entity in top-$K$ (creating a silent **NoC** retrieval miss that the Reader must reject via `<ST0>`).

---

### 3.2 ReFinED (Ayoola et al., NAACL 2022 Industry Track)

*Primary Sources*: [ACL Anthology `2022.naacl-industry.24.pdf`](https://aclanthology.org/2022.naacl-industry.24.pdf), [amazon-science/ReFinED](https://github.com/amazon-science/ReFinED) (`data_lookups.py`, `base_types.py`, `TRAINING.md`, `FINE_TUNING.md`), KBED follow-up [arXiv:2207.04106](https://arxiv.org/abs/2207.04106).

1. **Architecture & 5-Stage Mechanics**:
   - Single-pass `roberta-base` (123M) document encoder + 2-layer `roberta-base` entity description encoder + linear heads = **154M total parameters**.
   - **Mention Detection**: BIO token tagging head ($L_m$); span representations via average pooling of mention tokens.
   - **Candidate Generation**: Static top-30 lookup from `wiki_pem` (alias prior table $\hat{P}(e \mid m)$ derived from Wikipedia hyperlinks, stored in memory-mapped LMDB).
   - **Disambiguation (3 Explicit Signals)**:
     1. *Fine-Grained Entity Typing* ($L_t$): Multi-label classification over **1,400 Wikidata entity types**; candidate type compatibility scored by L2 distance $\phi(e_j, m_i) = \|\sigma(f_1(m_i)) - c_j\|_2$.
     2. *Description Bi-Encoder* ($L_d$): Dot product $\psi(e_j, m_i) = f_2(m_i) \cdot f_3(d_j)$ in 300-dim space.
     3. *Prior + Linear Fusion* ($L_c$): $\omega(e_j, m_i) = f_4(\psi; \phi; \hat{P}(e_j \mid m_i))$.
   - **Collective Coherence**: **None** in base ReFinED (each mention is scored independently from contextualized RoBERTa tokens). The follow-up **KBED** (Ayoola et al., NAACL 2022) adds KG-based collective reasoning, but independent benchmarking in EMNLP 2024 (`2024.emnlp-main.855.pdf`) reports throughput drops **5.5×** (from 3.3 to 0.6 queries/sec).
   - **NIL Abstention**: Appends a dedicated NIL candidate whose unnormalized logit is **fixed to `0`** before softmax across top-30 candidates + NIL.

2. **Published Benchmark Performance**:
   - **GERBIL InKB EL (Table 3)**: Fine-tuned ReFinED achieves AIDA `84.0` (`85.0` updated repo; `90.2` with `filter_nil_spans=True`), MSNBC `71.8` (`75.1` repo), **Derczynski (tweets) `50.7`**, KORE50 `64.7`, R128 **`58.1`**, R500 `42.0`, OKE15 `64.4`, OKE16 **`59.1`**, **Avg `61.9`**. Zero-shot Wikipedia model: AIDA `77.8`, Derczynski `49.0`, Avg `60.0`.
   - **Entity Disambiguation (Table 1)**: AIDA `93.9` (`97.1` PPRforNED), MSNBC `94.1`, AQUAINT `90.8`, ACE2004 `90.8`, CWEB `79.4`, WIKI `87.4`, **Avg `89.4`**.
   - **Short-Text WebQSP EL (Table 7)**: `89.1` weak-match F1 at **2.78 queries/sec on a single CPU** (~360 ms/query FP32).

3. **Training Recipe & Kaggle 2×T4 Feasibility**:
   - *Pretraining*: 100–150M Wikipedia hyperlinks for 2 epochs took **48 hours on 4×V100** (paper Appendix B) / **15h per epoch on 8×V100 32 GB** (`TRAINING.md`) — **not feasible from scratch on Kaggle**.
   - *Fine-Tuning*: Fine-tuning from released `wikipedia_model` or `questions_model` (`fine_tune.py` / `fine_tune_on_docs` in `FINE_TUNING.md`) runs cleanly on **1×T4 16 GB in <1–3 hours**.

4. **CPU-Only \$0 Serving Tradeoffs**:
   - **Speed**: Official repo reports **29.7s for all 231 AIDA news articles on CPU** (~129 ms/article FP32). Short 25-word tweets run even faster (~50–120 ms/tweet with ONNX INT8).
   - **Memory Architecture (`data_lookups.py`)**: A textbook design pattern to borrow—uses `LmdbImmutableDict` (OS-managed mmap on disk) for `wiki_pem`, `subclasses`, `qcode_to_idx`, and `qcode_to_wiki`, plus `np.memmap` (`int16`) for `qcode_idx_to_class_idx`. Precomputed descriptions (`6M × 300d FP16`) take ~3.6 GB on disk (mmap, modest RSS); setting `use_precomputed_descriptions=False` encodes top-30 descriptions on the fly (~2× latency, tiny RAM: ~600 MB FP32 / ~160 MB INT8 weights + LMDB pages).

5. **XAI Signals & Tweet Failure Modes**:
   - **Best-in-Class Native XAI (`base_types.py` `Span`)**: Exposes `candidate_entities` with $\hat{P}(e \mid m)$, `top_k_predicted_entities`, `entity_linking_model_confidence_score`, `predicted_entity_types` (top-$k$ Wikidata types with confidences), and the exact 3-term linear score decomposition ($\psi$ description, $\phi$ type distance, $\hat{P}(e \mid m)$ prior) versus NIL logit `0`.
   - **Critical Tweet Weakness**: Strict reliance on exact/normalized `wiki_pem` string lookup yields **0% candidate recall** on unseen slang, typos, unsegmented `#hashtags`, and `@handles` unless augmented with fuzzy/dense candidate fallback. Additionally, the repository has aging dependencies (Python 3.8 / legacy PyTorch pins, ~4 years since last code commit, Apache-2.0).

---

### 3.3 SpEL — Structured Prediction for Entity Linking (Shavarani & Sarkar, EMNLP 2023 & NAACL 2024)

*Primary Sources*: [arXiv:2310.14684](https://arxiv.org/abs/2310.14684), [NAACL 2024 Short Paper arXiv:2404.11061](https://arxiv.org/abs/2404.11061), [shavarani/SpEL](https://github.com/shavarani/SpEL) (`src/spel/model.py`).

1. **Architecture & 5-Stage Mechanics**:
   - Fine-tuned `roberta-base` / `roberta-large` encoder paired with a **sparse linear classification head** (`nn.Embedding(|V_ent|, H, sparse=True)` in `src/spel/model.py`) that classifies **every subword token directly** into a fixed entity vocabulary $\mathcal{V}_{\text{ent}}$ or `O` (non-entity / NIL).
   - **No separate Mention Detector and no external KB index**: Context-sensitive prediction aggregation averages subword probabilities per whitespace word and merges contiguous words predicted with the same entity ID.
   - **Candidate Sets**: Optional at inference by masking the output softmax to candidate IDs; without candidate masking, predicts directly over the full head.
   - **Collective Coherence**: Purely implicit via encoder self-attention.
   - **NIL Abstention**: Token-level `O` class only (no separation of out-of-KB entities vs. non-mention tokens).

2. **Published Benchmark Performance (GERBIL InKB Micro-F1)**:
   - *AIDA-Shrunk Head (5,600 entities, EMNLP 2023 Table 1)*: `SpEL-base` no cnds `85.5` testb (`91.3` testa), `KB+Yago` `85.7`, `PPRforNED` `88.1`; `SpEL-large` no cnds `85.8`, `PPRforNED` `88.6`.
   - *Open-Domain 500K Head (EMNLP 2023 Table 4 & NAACL 2024 Table 1)*: `SpEL-base-500K` no cnds: testa `89.6`, testb **`82.3`**, AIDA/testc (2020 news) **`73.7`**; `SpEL-large-500K` no cnds: testb **`82.2`**, testc **`77.5`** (outperforming GENRE `75.6`, EntQA `72.55`, REL `73.54` on testc).

3. **Training Recipe & Kaggle 2×T4 Feasibility**:
   - 3-step recipe: (1) mention-aware Wikipedia pretraining (3.05M chunks, 2×Titan RTX 24 GB), (2) mention-agnostic re-tokenized Wikipedia fine-tuning (fixes train/test tokenization mismatch), (3) domain fine-tuning on a shrunk vocabulary (runs in **<1 hour on a single GTX 1060 6 GB**).
   - Step 3 fits Kaggle trivially; Steps 1–2 over 500K entities exceed a single 16 GB T4 without checkpointing/sharding (reusable checkpoints are released on HF).

4. **CPU-Only \$0 Serving & Tweet Dealbreakers**:
   - **Closed-World Failure**: Cannot link *any* entity outside its fixed 500K head—unacceptable for open-domain tweets full of emerging events, niche creators, sports rosters, and long-tail entities.
   - **Hidden Classification Head RAM & Compute**: While AIDA-shrunk is only 128.9M params, realistic open-domain **`SpEL-base-500K`** has `500,000 × 768 = 384M` head parameters (**1.54 GB FP32**) + 125M encoder = **509M params (~2.04 GB FP32)** (`SpEL-large-500K` = 867M params / **~3.47 GB FP32**). Computing `seq_len × 768 × 500,000` logits on CPU per tweet is slow (~120–350 ms) unless restricted by an external candidate mask (which reintroduces the external index SpEL tried to eliminate!).
   - **Weak XAI**: Exposes only subword/word probability distributions over opaque entity IDs—no textual description match, no type alignment, and no prior-vs-context breakdown.

---

### 3.4 Modern Modular / Hybrid Neural + Calibrated Statistical Pipeline (2024–2026 Building Blocks)

Rather than relying on a monolithic black box, combining 2024–2026 breakthroughs into a **4-stage Tweet-Adapted Hybrid Pipeline** delivers strong tweet accuracy, sub-150 ms CPU latency, Kaggle 2×T4 trainability, and transparent statistical XAI:

1. **Stage 1 — Tweet Normalization & Tweet-Adapted Mention Detection**:
   - *Preprocessing*: Preserve original character offsets while generating normalized views for `#CamelCaseHashtags` (word segmentation), `@UserHandles`, URLs, and elongated slang.
   - *Encoder Options*:
     - **`DeBERTa-v3-small`** (44M backbone / 141M total, 6 layers, 768d) or **`DeBERTa-v3-xsmall`** (22M backbone, 12 layers, 384d) with span/BIO+CRF head.
     - **`twitter-roberta-base`** (125M; `TweetNER7`, Ushio et al., AACL 2022, [arXiv:2210.03797](https://arxiv.org/abs/2210.03797)): trained on 124M tweets and 11,382 `TweetNER7` tweets (7 entity types), achieving `65.5` micro-F1 under temporal shift.
     - **`GLiNER`** (Zaratiana et al., NAACL 2024, [`2024.naacl-long.300.pdf`](https://aclanthology.org/2024.naacl-long.300.pdf)): DeBERTa-v3 bidirectional span extractor handling arbitrary entity types zero-shot (strong baseline on TweetNER7; natively supports nested spans and zero-shot type tags).
     - **`ModernBERT-base`** (149M; Warner et al., Dec 2024): RoPE + alternating local/global attention, fast CPU inference, strong modern alternative to RoBERTa.
   - *Output*: Candidate mention spans with calibrated span probabilities $P_{\text{MD}}(m)$ and predicted coarse NER/entity types.

2. **Stage 2 — Hybrid Multi-Channel Candidate Retrieval (Top-$K$, $K=16\text{–}32$)**:
   - Eliminates ReFinED's exact-dictionary recall cliff *and* ReLiK's 18.1 GB FP32 index by fusing three lightweight, complementary channels:
     1. *Alias Prior Channel* ($\hat{P}(e \mid m)$): Memory-mapped LMDB/SQLite table built from Wikipedia anchor counts + redirects + Wikidata aliases (handles high-precision popular links in <1 ms).
     2. *Lexical / Fuzzy Channel*: SQLite FTS5 / BM25 + character 3-gram normalization over entity titles/aliases (recovers typos, `#hashtags`, abbreviations, and handles).
     3. *Dense Semantic Channel (`VerbalizED`-style)*: 384-dim `e5-small` / `bge-small` (33M params, ~34 MB INT8 ONNX) indexing **curated 500K–2M English Wikipedia/Wikidata entities** verbalized as **`Title + Short Description + Categories`** in a quantized FAISS `IVF-SQ8` index (~384–768 MB RAM).
   - *Primary Evidence (`VerbalizED`, Rücker & Akbik, ACL 2025, [`2025.acl-long.764`](https://aclanthology.org/2025.acl-long.764/) / [arXiv:2505.11683](https://arxiv.org/abs/2505.11683))*: Systematic ZELDA ablations proved that:
     - **`Title + Description + Categories`** (`65.01`) outperforms title-only (`63.68`) and 500-char Wikipedia paragraphs (`63.49`).
     - **First + Last token concatenation** (`66.66`) outperforms mean pooling (`65.84`) for mention spans.
     - **Cross-Entropy over negative Euclidean distance** with **mined hard negatives** (+11.78 F1 over in-batch negatives!) and **frequent/on-the-fly cached embedding updates** (`82.32` vs. `76.17` epoch-only) reaches **`81.0` avg ZELDA F1 (`88.2` AIDA-B, `78.9` Tweeki, and `66.3` ShadowLinks-Shadow — +25 to +34 F1 over GENRE-CL/FusionED/FEVRY on overshadowed entities)**. Notably, iterative entity insertion gave no gain on single-mention tweets (`78.9` $\rightarrow$ `78.9` on Tweeki), validating single-pass inference for tweets.

3. **Stage 3 — Contextual Disambiguation, Shortcut Debiasing & Collective Coherence**:
   - *Contextual Scorer*: Either (a) `VerbalizED` fine-tuned bi-encoder cosine/Euclidean match between tweet-contextualized mention and precomputed entity vectors (O(1) dot product per candidate, ~1 ms!), or (b) a tiny distilled **`DeBERTa-v3-xsmall` cross-encoder** over the top-8 to top-16 rerank candidates (~30–60 ms INT8 on CPU).
   - *Counterfactual Fine-Tuning (`CFT`, EMNLP 2024, [`2024.emnlp-main.855.pdf`](https://aclanthology.org/2024.emnlp-main.855.pdf))*: Randomly masking mention surface forms during training prevents the neural encoder from memorizing surface-form popularity shortcuts, boosting performance on overshadowed entities and short texts with **zero inference overhead**.
   - *Pairwise Collective Coherence*: For tweets with $\ge 2$ mentions, compute lightweight entity-entity coherence features across top candidates of co-occurring mentions (e.g., cosine similarity of entity description embeddings, Wikidata shared-category / link-graph Jaccard or PMI stored in mmap SQLite/LMDB — zero heavy GNN pass required; see also `E4EL`, Dec 2026 [arXiv:2612.06652](https://arxiv.org/abs/2612.06652), confirming ~20 ms CPU end-to-end EL with compact encoders + coherence embeddings).

4. **Stage 4 — Calibrated Statistical Meta-Reranker & Principled NIL/NoC Abstention**:
   - Combines interpretable per-candidate features—`[log_prior_pem, bm25_score, char_sim, dense_sim, cross_enc_logit, type_compat, pairwise_coherence, entity_popularity, md_span_prob]`—in a regularized **Logistic Regression / LightGBM / Shallow MLP** reranker (fitted via out-of-fold cross-validation to prevent leakage), followed by **Temperature Scaling** and a **Rejection / Abstention Head** (detailed in Section 5).
   - *Kaggle 2×T4 Training Budget*: Every single stage trains independently in **1–4 hours on 1–2×T4** (total end-to-end pipeline training + index build well inside a single week's 30h Kaggle quota!).

---

### 3.5 Classic & 2024–2026 LLM Paradigms (Why Disqualified for Live \$0 CPU Serving)

| Paradigm / Model | Primary Source | Core Mechanism | Why Disqualified for Live \$0 CPU Serving | Useful Takeaways to Borrow |
| :--- | :--- | :--- | :--- | :--- |
| **GENRE / mGENRE** | De Cao et al., ICLR 2021 ([arXiv:2010.00904](https://arxiv.org/abs/2010.00904)); TACL 2022 | `BART-large` (406M) autoregressive constrained beam search over Wikipedia prefix trie (~6M leaves, ~17M nodes) | Pretrain: **32–64×V100 32GB for 24–30h**. Inference: **38:00 on RTX 4090 / 40.97 s/doc** — completely unusable on CPU; poor on overshadowed entities (`37.3` Shadow-Shadow) | Demonstrates strong tweet recall (`54.1` Der, `80.1` Tweeki-CL) when freed from static `p(e\|m)` dictionaries |
| **EntQA** | Zhang et al., ICLR 2022 ([arXiv:2110.02369](https://arxiv.org/abs/2110.02369)) | `BLINK` (`BERT-large`) retriever + `ELECTRA-large` QA reader running **100 separate cross-encoder passes** per window | Train: 4×A100 9h + 2×A100 6h, **252 GB host RAM**. Inference: ~1B params, **OOM on 24 GB RTX 4090**, 20:00 on A100 | Inspired ReLiK's single-pass consolidation of retrieve-then-read |
| **BLINK** | Wu et al., EMNLP 2020 ([`2020.emnlp-main.519.pdf`](https://aclanthology.org/2020.emnlp-main.519.pdf)) | `BERT-large` bi-encoder + `BERT-large` cross-encoder (ED only; needs external NER) | 5.9M×1024d FP32 index = **24 GB RAM**; 917s on V100 for AIDA (60× slower than ReFinED); **0.80 Q/s on CPU** (WebQSP) | Two-stage bi-encoder $\rightarrow$ cross-encoder paradigm (viable only once downsized to `e5-small` + `DeBERTa-v3-xsmall` INT8) |
| **BELA** | Plekhanov et al., Meta AI 2023 ([arXiv:2306.08896](https://arxiv.org/abs/2306.08896)) | Single-pass `XLM-R-large` (550M) multilingual bi-encoder + MD + Rejection Head over 16M entities | Pretrain: **64×A100 4 days + 32×A100 7 days**; English AIDA EL only `74.5` F1 | **Borrow the Rejection Head**: MLP over `[MD_score, ED_score, m, e*, m - e*, m ⊙ e*]` for precision/recall NIL thresholding |
| **FusionED** | Wang et al., 2024 ([arXiv:2404.01626](https://arxiv.org/abs/2404.01626)) | `FLAN-T5-base` (220M) FiD-style encoder-decoder fusing candidate descriptions | Trained on **12×V100 32GB**; ED-only; `41.5` on Shadow-Shadow (beaten by `VerbalizED` `66.3`) | Strong Tweeki ED (`81.4`) shows value of injecting candidate descriptions |
| **LLM-Based EL (`OneNet`, `ChatEL`, `EntGPT`, `RAISED`, `LELA`, `SELECTED`, `ARTER`)** | EMNLP 2024 (`2024.emnlp-main.756`), LREC-COLING 2024, [arXiv:2402.06738](https://arxiv.org/abs/2402.06738), [arXiv:2608.27470](https://arxiv.org/abs/2608.27470), [arXiv:2601.05192](https://arxiv.org/abs/2601.05192), UncertaiNLP 2026 (`2026.uncertainlp-main.9.pdf`), [arXiv:2510.20098](https://arxiv.org/abs/2510.20098) | Prompted or fine-tuned 8B–32B+ LLMs (or frontier APIs) performing candidate selection, entity verification, or agentic tool-use EL | Requires A100 GPUs or paid per-token APIs; violates \$0 CPU serving constraint | **3 major takeaways**: (1) `RAISED` (2026) proves decoupling retrieval (BM25/VerbalizED) + abstention hits `85.2–89.0` on Tweeki & separates **NIL vs. NoC**; (2) `SELECTED` (Oct 2026) proves **top-1 minus top-2 margin** beats raw confidence for routing/abstention; (3) Use LLMs **offline only** for synthetic tweet hard-negative mining & teacher distillation |

---

## 4. CPU-Only \$0 Serving Engineering Analysis

### 4.1 Model Quantization & ONNX Runtime INT8 Gains

Recent CPU Transformer quantization benchmarks ([arXiv:2608.18182v1](https://arxiv.org/abs/2608.18182), Aug 2026; Hugging Face Optimum / ONNX Runtime CPU benchmarks) establish reliable INT8 scaling factors on x86 Xeon CPUs:
- **Throughput / Latency**: ONNX Runtime dynamic/static INT8 quantization delivers **1.9×–2.6× end-to-end speedup** on Intel Xeon Ice Lake CPUs (AVX-512 VNNI) and up to **4.2×–5.8×** on Sapphire/Granite Rapids (AMX), with typically **<0.5–1.0 F1 degradation** when attention/LayerNorm remain FP32 and linear GEMMs run INT8.
- **Weight Footprint (~4× compression, calculated)**:

| Encoder Component | Params (Total / Backbone) | FP32 Disk/RAM *(calc.)* | ONNX INT8 Disk/RAM *(calc.)* | Role in Pipeline |
| :--- | :---: | :---: | :---: | :--- |
| `intfloat/e5-small-v2` / `bge-small` | 33M (384d) | ~133 MB | **~34 MB** | Dense tweet-to-entity retriever |
| `DeBERTa-v3-xsmall` | 70M / 22M backbone (384d) | ~280 MB | **~72 MB** | Ultra-fast CPU cross-encoder reranker |
| `DeBERTa-v3-small` | 141M / 44M backbone (768d) | ~564 MB | **~145 MB** | Tweet MD or Compact ReLiK Reader |
| `twitter-roberta-base` | 125M (768d) | ~500 MB | **~128 MB** | Tweet-domain Mention Detector |
| `ModernBERT-base` | 149M (768d) | ~596 MB | **~152 MB** | Modern fast-CPU MD / bi-encoder |
| `ReFinED` (`roberta-base` + 2L desc) | 154M | ~616 MB | **~160 MB** | Pretrained baseline comparator |

### 4.2 KB Index Footprint Math (FAISS Quantization + Memory-Mapped LMDB)

Per the official FAISS architecture paper (Douze et al., [arXiv:2401.08281v4](https://arxiv.org/abs/2401.08281)), raw flat float indices are the #1 RAM killer in CPU EL, whereas scalar quantization (`IVF-SQ8`: 1 byte/dim, negligible recall drop) and product quantization (`IVF-PQ64`: 64 bytes/vector) compress indices by **4×–48×**:

| Entity KB Scale ($|\mathcal{E}|$) | Vector Dim | Raw `Flat` FP32 *(calc.)* | `Flat` FP16 *(calc.)* | **`IVF-SQ8`** (1 B/dim) *(calc.)* | **`IVF-PQ64`** (64 B/vec) *(calc.)* | Practical Verdict for \$0 CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **500K** (Top English Wiki + Tweet entities) | 384d | 768 MB | 384 MB | **192 MB** | **32 MB** | Fits even 512 MB–2 GB tiers effortlessly |
| **1.0M** (Broad English Wiki/Wikidata) | 384d | 1.54 GB | 768 MB | **384 MB** | **64 MB** | **Sweet spot** (high recall, <500 MB RAM) |
| **2.0M** (ReLiK `2Mpopular` scale) | 384d | 3.07 GB | 1.54 GB | **768 MB** | **128 MB** | Fits 2 GB Cloud Run & 16 GB HF Spaces |
| **2.0M** (ReLiK `2Mpopular` default) | 768d | 6.14 GB | 3.07 GB | **1.54 GB** | **128 MB** | Fits HF Spaces 16 GB; tight on 2 GB Cloud Run |
| **5.9M** (Full KILT English Wikipedia) | 768d | **18.12 GB** | 9.06 GB | **4.53 GB** | **378 MB** | Default FP32 **OOMs HF Spaces 16 GB**; needs `IVF-SQ8`/`PQ64` |

*Additional Auxiliary Metadata Lookups*: Following ReFinED's `LmdbImmutableDict` pattern, storing the alias prior table $\hat{P}(e \mid m)$, entity titles, short descriptions, Wikidata QIDs, types, and SQLite FTS5 BM25 index on **memory-mapped disk (LMDB / SQLite mmap)** keeps resident working-set RAM under **150–400 MB** regardless of 1–3 GB on-disk artifact size.

### 4.3 Free-Tier Hosting Envelopes

| Free-Tier Platform | vCPU / RAM Envelope | Viable Architectures | Notes |
| :--- | :--- | :--- | :--- |
| **Hugging Face Spaces (Free CPU)** | **2 vCPU / 16 GB RAM** | **All #1, #2, #3** (even 2M–5.9M `IVF-SQ8` indices!) | Best \$0 showcase host; allows generous index recall + rich interactive UI; sleeps after inactivity |
| **Google Cloud Run (Always-Free Tier)** | 1–2 vCPU / **512 MB–2 GB RAM** (180k vCPU-s + 360k GiB-s/mo free) | **#1 Hybrid Modular** (500K–1M `IVF-SQ8`/`PQ64` + INT8 encoders, ~0.8–1.5 GB total RSS) | Cold-start sensitive; requires lean INT8 ONNX + compact index; great REST API backend |
| **Render Free Web Service** | 0.1–0.5 vCPU / **512 MB RAM** | Only ultra-pruned 500K `IVF-PQ` + `e5-small`/`xsmall` INT8 | Very tight 512 MB RAM ceiling; **not recommended** for full neural EL |

---

## 5. Principled Statistical Calibration, NIL vs. NoC Abstention & XAI Signals

For a **Statistics / Machine Learning portfolio**, principled uncertainty quantification and abstention turn Entity Linking from a brittle heuristic pipeline into a statistically defensible decision system:

### 5.1 Separating Three Distinct Abstention Regimes
Primary literature (Zhu et al., Findings of ACL 2023 *"Learn to Not Link"*, [arXiv:2305.15725](https://arxiv.org/abs/2305.15725); `BLINKout`, [arXiv:2302.07189](https://arxiv.org/abs/2302.07189); `RAISED`, [arXiv:2608.27470](https://arxiv.org/abs/2608.27470)) proves that treating all rejections identically degrades F1. The system should explicitly model and evaluate **three distinct non-link regimes**:
1. **Non-Entity Phrase (MD False Positive)**: A noisy tweet span (e.g., capitalized slang or common noun) that is not a linkable named entity.
2. **True NIL (Out-of-KB Entity)**: A genuine entity (e.g., private user `@handle` or brand-new micro-event) that does not exist in the Wikipedia/Wikidata snapshot. Simulated rigorously during training/validation via **KB pruning / temporal KB holdouts** (`BLINKout` & `Learn to Not Link`).
3. **NoC (None of the Candidates — Retrieval Miss)**: An in-KB entity that the Stage-2 retriever failed to include in top-$K$. Exposing NIL vs. NoC diagnostics separates *retrieval recall* errors from *disambiguation* errors.

### 5.2 Calibration, Margin-Based Uncertainty & Selective Risk Control
- **Post-Hoc Calibration**: Fit **Temperature Scaling** (Guo et al., ICML 2017) on held-out validation splits and report **Expected Calibration Error (ECE)** and **Brier Score** alongside GERBIL micro-F1 so displayed probabilities are genuinely calibrated posteriors, not overconfident neural logits.
- **Margin-Driven Abstention**: `SELECTED` (UncertaiNLP, Oct 2026, [`2026.uncertainlp-main.9.pdf`](https://aclanthology.org/2026.uncertainlp-main.9.pdf)) demonstrates empirically that **top-1 minus top-2 score margin** ($\Delta = \hat{p}_{(1)} - \hat{p}_{(2)}$) is substantially more discriminative of disambiguation ambiguity than raw top-1 confidence $\hat{p}_{(1)}$ (routing just 19.4% of low-margin mentions yielded +4.3% accuracy). Combining `[MD_prob, top1_prob, margin_1_2, entropy, cosine_max]` in a **BELA-style Rejection Head** yields superior precision-recall control.
- **Conformal / Selective Classification Risk-Coverage Curve**: Following Geifman & El-Yaniv (2017) and Conformal Risk Control (Angelopoulos & Bates, 2021/2023; [arXiv:2402.04344](https://arxiv.org/abs/2402.04344)), compute split-conformal abstention thresholds $\tau(\alpha)$ guaranteeing that on exchangeable test tweets, the **False Link Rate (FLR) $\le \alpha$** at maximum coverage. In the interactive web app, users can slide $\alpha$ (e.g., High-Precision 5% FLR vs. Balanced F1) and watch links dynamically flip between **Linked** and **Abstained (NIL/Uncertain)** in real time!

### 5.3 XAI Signal Inventory Exposed for the Interactive Web App

| Pipeline Stage | Exposed XAI Artifact | Interactive UI Visualization |
| :--- | :--- | :--- |
| **Tweet Normalization** | Token map linking raw `#GoLakers` / `@handle` $\rightarrow$ segmented surface form | Inline offset-preserving diff badges |
| **Mention Detection** | Span start/end probabilities $p_S, p_E$, coarse NER type probabilities | Confidence-shaded entity highlights (including rejected borderline spans) |
| **Hybrid Retrieval** | Provenance tag per candidate (`Alias Prior` / `BM25` / `Dense FAISS`) + top-$K$ pool | Candidate table showing *why* each candidate was retrieved |
| **Disambiguation & Coherence** | Exact feature/logit waterfall: $\hat{P}(e \mid m)$ prior + lexical + dense + description/cross-enc + type match + pairwise coherence with co-occurring tweet entities | Horizontal SHAP/waterfall bar chart comparing Top-1 vs. Top-2 ("Why *Apple Inc.* beat *Apple (fruit)*") |
| **Calibration & NIL** | Temperature-scaled posterior $\hat{p}$, top-1/top-2 margin $\Delta$, NIL probability, risk threshold $\tau(\alpha)$ | Live **Precision–Coverage / FLR slider** + explicit `Linked` / `NIL` / `Low-Margin Uncertain` badge |

---

## 6. Concrete Architectural Decision Options & Kaggle 2×T4 Budget

Downstream architecture design tickets face a clean choice between two strong, CPU-feasible candidates (with `ReFinED` preserved as a published baseline benchmark):

### Option A (Recommended): Tweet-Adapted Hybrid Modular Neural + Calibrated Statistical Reranker
- **Stack**: `DeBERTa-v3-small` (or `twitter-roberta-base`) Mention Detector $\rightarrow$ Hybrid LMDB Alias + SQLite BM25 + 384-dim `e5-small` FAISS `IVF-SQ8` (1M–2M entities) $\rightarrow$ `VerbalizED`-trained dual-encoder (+ optional `DeBERTa-v3-xsmall` cross-encoder w/ `CFT`) + pairwise coherence $\rightarrow$ Calibrated LightGBM/Logistic Meta-Reranker + Temperature-Scaled Conformal NIL Head.
- **Estimated Kaggle 2×T4 Training Budget** *(per full iteration)*:
  1. Mention Detector fine-tuning (TweetNER7 + Tweeki/NEEL/AIDA): ~1.5–2.5h on 1×T4.
  2. KB encoding (1M–2M entities × 384d `e5-small`, FP16 batch 512) + FAISS `IVF-SQ8` build: ~1.5–3.0h on 2×T4.
  3. Dual-encoder (`VerbalizED` + hard negatives + `CFT`) & optional `xsmall` cross-encoder fine-tuning: ~3–5h on 2×T4.
  4. Out-of-fold meta-reranker, temperature scaling, and conformal NIL threshold calibration: <15 min on CPU.
  5. **Total**: ~6–11h on Kaggle 2×T4 (fits comfortably within one week's free 30h quota, with every stage checkpointed cleanly within the 12h session limit).

### Option B (Runner-Up / Hybrid Upgrade): Tweet-Adapted Compact `ReLiK-Small` + Calibrated Post-Hoc NIL
- **Stack**: Replace ReLiK's 18.1 GB FP32 index with Option A's compact hybrid/quantized 384-dim retriever ($K=24\text{–}32$), fine-tune `sapienzanlp/relik-entity-linking-small` Reader on tweet EL + AIDA (~3–6h on Kaggle 2×T4), export Reader to ONNX INT8, and apply Temperature Scaling + `<ST0>` margin calibration.
- **Best Use**: Either as an alternative single-model Stage-3/End-to-End architecture *or* as an experimental head-to-head benchmark against Option A on the exact same tweet evaluation suite (Derczynski, NEEL2016, Tweeki, AIDA-B).

---

## 7. Primary Source References

1. **ReLiK**: Orlando, R., Huguet Cabot, P.-L., Barba, E., & Navigli, R. (2024/2025). *ReLiK: Retrieve and LinK, Fast and Accurate Entity Linking and Relation Extraction on an Academic Budget*. Findings of ACL 2024; updated v3 [arXiv:2408.00103](https://arxiv.org/abs/2408.00103). Official repo: [SapienzaNLP/relik](https://github.com/SapienzaNLP/relik). Model cards: [`relik-entity-linking-small`](https://huggingface.co/sapienzanlp/relik-entity-linking-small), [`relik-retriever-e5-base-v2-aida-blink-wikipedia-2Mpopular-index`](https://huggingface.co/sapienzanlp/relik-retriever-e5-base-v2-aida-blink-wikipedia-2Mpopular-index).
2. **ReFinED**: Ayoola, T., Tyagi, S., Fisher, J., Christodoulopoulos, C., & Pierleoni, A. (2022). *ReFinED: An Efficient Zero-shot-capable Approach to End-to-End Entity Linking*. NAACL 2022 Industry Track, [`2022.naacl-industry.24.pdf`](https://aclanthology.org/2022.naacl-industry.24.pdf). Official repo: [amazon-science/ReFinED](https://github.com/amazon-science/ReFinED). KBED follow-up: [arXiv:2207.04106](https://arxiv.org/abs/2207.04106).
3. **SpEL**: Shavarani, H. S., & Sarkar, A. (2023). *SpEL: Structured Prediction for Entity Linking*. EMNLP 2023, [arXiv:2310.14684](https://arxiv.org/abs/2310.14684). Follow-up: Ong, E., Shavarani, H. S., & Sarkar, A. (2024), *Candidate Set Effects in Entity Linking*, NAACL 2024 Short Papers, [arXiv:2404.11061](https://arxiv.org/abs/2404.11061). Official repo: [shavarani/SpEL](https://github.com/shavarani/SpEL).
4. **VerbalizED**: Rücker, S., & Akbik, A. (2025). *VerbalizED: Optimizing Entity Verbalizations for Dual-Encoder Entity Disambiguation*. ACL 2025, [`2025.acl-long.764`](https://aclanthology.org/2025.acl-long.764/) / [arXiv:2505.11683](https://arxiv.org/abs/2505.11683).
5. **Counterfactual Fine-Tuning (CFT)**: EMNLP 2024, *Mitigating Popularity Shortcut Learning in Entity Disambiguation*, [`2024.emnlp-main.855.pdf`](https://aclanthology.org/2024.emnlp-main.855.pdf).
6. **GENRE / mGENRE**: De Cao, N., Izacard, G., Riedel, S., & Petroni, F. (2021). *Autoregressive Entity Retrieval*. ICLR 2021, [arXiv:2010.00904](https://arxiv.org/abs/2010.00904).
7. **EntQA**: Zhang, W., Hua, W., & Stratos, K. (2022). *EntQA: Entity Linking as Question Answering*. ICLR 2022, [arXiv:2110.02369](https://arxiv.org/abs/2110.02369).
8. **BLINK**: Wu, L., Petroni, F., Josifoski, M., Riedel, S., & Zettlemoyer, L. (2020). *Scalable Zero-shot Entity Linking with Dense Entity Retrieval*. EMNLP 2020, [`2020.emnlp-main.519.pdf`](https://aclanthology.org/2020.emnlp-main.519.pdf).
9. **BELA**: Plekhanov, M., et al. (2023). *Multilingual End to End Entity Linking*. Meta AI, [arXiv:2306.08896](https://arxiv.org/abs/2306.08896).
10. **FusionED**: Wang, Z., et al. (2024). *FusionED: Knowledge-Fused Entity Disambiguation*. [arXiv:2404.01626](https://arxiv.org/abs/2404.01626).
11. **TweetNER7 & GLiNER**: Ushio, A., et al. (2022). *Named Entity Recognition in Twitter: A Dataset and Analysis on Short-Term Temporal Shifts*. AACL 2022, [arXiv:2210.03797](https://arxiv.org/abs/2210.03797). Zaratiana, U., et al. (2024). *GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer*. NAACL 2024, [`2024.naacl-long.300.pdf`](https://aclanthology.org/2024.naacl-long.300.pdf).
12. **2024–2026 LLM EL, Abstention & Uncertainty**:
    - *OneNet*: EMNLP 2024, [`2024.emnlp-main.756`](https://aclanthology.org/2024.emnlp-main.756/).
    - *EntGPT*: [arXiv:2402.06738](https://arxiv.org/abs/2402.06738).
    - *RAISED*: Polat et al. (2026), *Retrieval-Augmented Abstention-Aware Entity Disambiguation*, [arXiv:2608.27470](https://arxiv.org/abs/2608.27470).
    - *LELA*: ISWC 2026, [arXiv:2601.05192](https://arxiv.org/abs/2601.05192) / [arXiv:2605.26956](https://arxiv.org/abs/2605.26956).
    - *ARTER*: [arXiv:2510.20098](https://arxiv.org/abs/2510.20098).
    - *SELECTED*: UncertaiNLP (Oct 2026), [`2026.uncertainlp-main.9.pdf`](https://aclanthology.org/2026.uncertainlp-main.9.pdf).
    - *E4EL*: Dec 2026, [arXiv:2612.06652](https://arxiv.org/abs/2612.06652).
13. **NIL Modeling & Statistical Calibration**:
    - Zhu, F., et al. (2023). *Learn to Not Link: Exploring NIL Prediction in Entity Linking*. Findings of ACL 2023, [arXiv:2305.15725](https://arxiv.org/abs/2305.15725).
    - *BLINKout*: [arXiv:2302.07189](https://arxiv.org/abs/2302.07189).
    - Guo, C., et al. (2017). *On Calibration of Modern Neural Networks*. ICML 2017.
    - Conformal Prediction & Selective Classification: Angelopoulos & Bates (2021/2023); [arXiv:2402.04344](https://arxiv.org/abs/2402.04344).
14. **FAISS & ONNX Runtime CPU INT8 Engineering**:
    - Douze, M., et al. (2024). *The Faiss library*. [arXiv:2401.08281](https://arxiv.org/abs/2401.08281).
    - CPU Transformer INT8 Quantization Benchmarks (Aug 2026): [arXiv:2608.18182](https://arxiv.org/abs/2608.18182).
