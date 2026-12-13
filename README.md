<img width="100%" src="./paper-top.svg" alt="" />

<div align="center">
<h1>Kundan Kumar Thakur</h1>
<strong>AI Software Engineer · Hybrid Search · Stateful AI Agents</strong>

<p align="center">
  <a href="https://www.linkedin.com/in/ktkumar72/">
    <img src="https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" />
  </a>
  <a href="https://github.com/KundanKt">
    <img src="https://img.shields.io/badge/GitHub-Follow-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" />
  </a>
  <a href="mailto:kundank204@gmail.com">
    <img src="https://img.shields.io/badge/Gmail-kundank204%40gmail.com-EA4335?style=for-the-badge&logo=gmail&logoColor=white" alt="Email" />
  </a>
</p>

</div>

I’m a final-year B.Tech student in Electronics and Communication Engineering at Chaibasa Engineering College (JUT). I learn independently by reading official documentation and research papers, then building systems to test what I’ve learned.

My work focuses on two questions. Can people verify what an AI system returns? Can the system keep enough context to handle the next question?

## Project guide

1. [PDF hybrid search](#pdf-hybrid-search) — How can a reader verify a search result?
2. [Stateful multi-agent assistant](#stateful-multi-agent-assistant) — How does a follow-up question keep its context?
3. [SiteVaani](#sitevaani) — How can a site team ask a question from WhatsApp?
4. [Model and token optimization lab](#model-and-token-optimization-lab) — Where does an AI workload spend memory and time?

## PDF hybrid search

**How can a reader verify a search result?**

I built a search engine that returns an exact passage, its page number and a highlighted image of the source. It uses an embedding model for search and extracts the answer directly from the PDF.

```mermaid
flowchart TD
    N0["PDF text + coordinates"]:::stage0
    N1["Search query"]:::stage0
    N2["Prepare chunks and query"]:::stage1
    N3["BM25 keyword search"]:::stage1
    N4["BGE-M3 via Qdrant"]:::stage1
    N5["Fuse ranks with RRF"]:::stage1
    N6["Rerank and extract text"]:::stage1
    N7["Check confidence"]:::stage1
    N8["Show source evidence"]:::stage2
    N9["Below threshold"]:::stage2
    N0 --> N2
    N1 --> N2
    N2 --> N3
    N2 --> N4
    N3 --> N5
    N4 --> N5
    N5 --> N6
    N6 --> N7
    N7 -->|Pass| N8
    N7 -->|Low| N9
    classDef stage0 fill:#153857,stroke:#64c6ff,color:#ffffff
    classDef stage1 fill:#302956,stroke:#bca8ff,color:#ffffff
    classDef stage2 fill:#07473f,stroke:#5de5d1,color:#ffffff
```

For example, a search for “power loss” can surface a passage about “power dissipation.” BM25 rewards matching words. Dense retrieval finds similar meanings. Reciprocal rank fusion (RRF) combines the two rankings before reranking.

The source location comes from the stored page ID and text coordinates. I use pypdfium2 to render the page at 150 DPI and draw yellow boxes around the match. A reader can check the surrounding paragraph even if the selected passage misses the point.

## Stateful multi-agent assistant

**How does a follow-up question keep its context?**

I use LangGraph to route requests between retrieval and Python tools. A thread ID connects each turn to its saved state, including messages, retrieved passages and tool results.

```mermaid
flowchart TD
    N0["Message + thread ID"]:::stage0
    N1["Load thread state"]:::stage1
    N2["LangGraph supervisor"]:::stage1
    N3["Search with pgvector"]:::stage1
    N4["Run a Python tool"]:::stage1
    N5["Pack relevant context"]:::stage1
    N6["Generate response"]:::stage1
    N7["Save checkpoint"]:::stage2
    N8["Stream via FastAPI"]:::stage2
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N2 --> N4
    N3 --> N5
    N4 --> N5
    N4 -->|Retry| N2
    N5 --> N6
    N6 --> N7
    N6 --> N8
    classDef stage0 fill:#153857,stroke:#64c6ff,color:#ffffff
    classDef stage1 fill:#302956,stroke:#bca8ff,color:#ffffff
    classDef stage2 fill:#07473f,stroke:#5de5d1,color:#ffffff
```

Imagine asking “Find the latest quote” and then “What is the total for 12 units?” The first turn retrieves the quote. On the next turn, the supervisor can pass the saved unit price and the new quantity to a calculation tool.

The supervisor can review a tool result and retry. Context packing limits what goes into the model prompt, while the checkpoint keeps the thread history available for later turns.

## SiteVaani

**How can a site team ask a question from WhatsApp?**

SiteVaani is a construction assistant for civil engineering and material estimation questions. A FastAPI webhook receives WhatsApp messages and passes them to a retrieval-augmented generation (RAG) workflow.

```mermaid
flowchart TD
    N0["WhatsApp question"]:::stage0
    N1["FastAPI webhook"]:::stage1
    N2["Original question"]:::stage1
    N3["Search civil references"]:::stage1
    N4["Compose grounded reply"]:::stage1
    N5["Reply on WhatsApp"]:::stage2
    N0 --> N1
    N1 --> N2
    N1 --> N3
    N2 --> N4
    N3 --> N4
    N4 --> N5
    classDef stage0 fill:#153857,stroke:#64c6ff,color:#ffffff
    classDef stage1 fill:#302956,stroke:#bca8ff,color:#ffffff
    classDef stage2 fill:#07473f,stroke:#5de5d1,color:#ffffff
```

For example, a site engineer might ask “What measurements do I need to estimate plaster quantity?” The original question preserves the task. Retrieved construction references supply the context for the reply.

The diagram shows where the two inputs meet. The messaging layer handles delivery, and the retrieval layer selects the material the assistant uses to answer.

## Model and token optimization lab

**Where does an AI workload spend memory and time?**

I study Transformer self-attention in PyTorch and experiment with three ways to reduce resource use. Each changes a different part of the workload.

```mermaid
flowchart TD
    N0["Choose a constraint"]:::stage0
    N1["Prompt length"]:::stage1
    N2["Model memory"]:::stage1
    N3["Training memory"]:::stage1
    N4["Chunk and prune"]:::stage1
    N5["FP16 or INT8"]:::stage1
    N6["LoRA or QLoRA"]:::stage1
    N7["Compare with baseline"]:::stage2
    N0 --> N1
    N0 --> N2
    N0 --> N3
    N1 --> N4
    N2 --> N5
    N3 --> N6
    N4 --> N7
    N5 --> N7
    N6 --> N7
    classDef stage0 fill:#153857,stroke:#64c6ff,color:#ffffff
    classDef stage1 fill:#302956,stroke:#bca8ff,color:#ffffff
    classDef stage2 fill:#07473f,stroke:#5de5d1,color:#ffffff
```

For long inputs, I group related passages and remove irrelevant text. Prompt caching can also reuse repeated prefixes. For inference, I explore lower precision weights. For fine-tuning, LoRA trains small adapters, and QLoRA uses a quantized base model.

A fair comparison uses the same test questions before and after each change. I would track input tokens, peak memory and latency alongside answer quality to see what each saving costs.

## Tools I use

Python · PyTorch · FastAPI · LangGraph · LangChain · PostgreSQL · pgvector (HNSW) · Qdrant · Git · Linux

<details>
<summary>GitHub activity</summary>

<div align="center">
  <img width="96%" src="https://github-profile-summary-cards.vercel.app/api/cards/profile-details?username=KundanKt&theme=tokyonight" alt="GitHub Profile Details" />
</div>

<div align="center">
  <img height="165" src="https://github-readme-streak-stats.herokuapp.com/?user=KundanKt&theme=tokyonight&hide_border=true&background=0D1117&stroke=1E293B&ring=38BDF8&fire=F59E0B&currStreakLabel=38BDF8" alt="GitHub Streak" />
  <img height="165" src="https://github-profile-summary-cards.vercel.app/api/cards/stats?username=KundanKt&theme=tokyonight" alt="GitHub Stats" />
  <img height="165" src="https://github-profile-summary-cards.vercel.app/api/cards/repos-per-language?username=KundanKt&theme=tokyonight" alt="Top Languages" />
</div>

</details>

<img width="100%" src="./paper-bottom.svg" alt="" />
