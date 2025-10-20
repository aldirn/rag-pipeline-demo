# RAG Pipeline with LangChain

A modular Retrieval-Augmented Generation (RAG) pipeline built using LangChain, LangGraph, and HuggingFace embeddings.  
This project demonstrates how to build a reasoning-capable RAG system that retrieves information from Lilian Weng’s AI research blog and answers user queries intelligently.

## Key Features

- **Modular Architecture** — Clean separation between data loading, embedding, retrieval, and reasoning.
- **LangGraph Orchestration** — Uses graph-based workflow instead of linear pipelines.
- **Retriever Tool Integration** — Automatically decides when to retrieve vs. when to respond.
- **Customizable Prompts** — Structured prompts for grading, rewriting, and generating answers.
- **Pluggable Models** — Supports any OpenAI-compatible LLM or HuggingFace embedding model.

## Architecture Overview
```
    A[WebBaseLoader] --> B[Text Splitter]
    B --> C[Embedding Model]
    C --> D[Vector Store]
    D --> E[Retriever Tool]
    E --> F[LangGraph Workflow]
    F -->|Condition| G[Grade Documents]
    G -->|Yes| H[Generate Answer]
    G -->|No| I[Rewrite Question]
    I --> F
```
![alt text](image.png)

## Project Structure
```
rag_pipeline_lc/
│
├── notebooks/               
│   └── notebook.ipynb       # Example scripts or Jupyter notebooks used for quick testing
│
├── src/
│   ├── chat_model.py        # LLM wrapper (OpenAI-compatible)
│   ├── embedding_model.py   # Sentence-transformer embedding
│   ├── loader.py            # Document loading (web/blog)
│   ├── splitter.py          # Text splitting into chunks
│   ├── vectorstore.py       # Vector embedding + in-memory store
│   ├── retriever_tool.py    # Retriever tool creation
│   ├── prompts.py           # All structured LLM prompts
│   ├── rag_graph.py         # LangGraph state graph definition
│   └── pipeline.py          # High-level RAGPipeline class
│
├── main.py                  # Entry point for running the pipeline
└── requirements.txt          # Dependencies
```
## Setup


```bash
# Clone this repository
git clone https://github.com/aldirn/rag-pipeline-demo.git
cd rag-pipeline

# Create virtual environment
python -m venv .venv
source .venv/bin/activate    # or .venv\Scripts\activate (Windows)

# Install dependencies
pip install -r requirements.txt
```

Create a `.env` file in the project root with the following keys:

```bash
OPENROUTER_API_KEY=your_api_key_here
OPENAI_API_KEY=your_api_key_here  # optional, for fallback
USER_AGENT=rag-pipeline/1.0       # optional but recommended for scraping
```

`Note:`
If you see USER_AGENT environment variable not set,
set it in .env to prevent scraping warnings in WebBaseLoader().

## Usage Example

Run the RAG pipeline from `main.py`:

```bash
python main.py
```
Or, run interactively:
```python

from src.pipeline import RAGPipeline

urls = [
    "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
    "https://lilianweng.github.io/posts/2024-07-07-hallucination/"
]

pipeline = RAGPipeline(urls)
pipeline.setup()
pipeline.run("What does Lilian Weng say about reward hacking?")
```

## Prompt Design
| Type | Purpose | Description |
|------|----------|--------------|
| `GRADE_PROMPT` | Relevance Check | Determines whether retrieved context is related to the query |
| `REWRITE_PROMPT` | Question Refinement | Rewrites unclear questions before retrieval |
| `GENERATE_PROMPT` | Answer Generation | Produces final answer using retrieved context |

## Technical Flow

1. **Document Loading** — Fetch documents via `WebBaseLoader`.
2. **Text Splitting** — Split text into overlapping chunks.
3. **Embedding** — Convert text into dense vectors.
4. **Vector Store** — Store embeddings in memory for fast retrieval.
5. **Retriever Tool** — Enables LLM to query relevant documents.
6. **LangGraph Orchestration** — Handles logic:
   - Generate query
   - Retrieve and grade docs
   - Rewrite if irrelevant
   - Generate final answer

## Example Output

**User:**  
> What does Lilian Weng say about types of reward hacking?

**Assistant:**  
> Lilian Weng categorizes reward hacking into two types:  
> 1. Environment or goal misspecification — when the reward function fails to capture the real objective.  
> 2. Reward tampering — when the agent manipulates the reward signal directly.

## Future Improvements

- [ ] Add persistent FAISS vectorstore support  
- [ ] Integrate evaluation metrics (BLEU, ROUGE, faithfulness)  
- [ ] Support multi-turn conversational retrieval  
- [ ] Implement async streaming with LangGraph events  

## Acknowledgement

Thanks to the **LangChain developers and community** for their open-source contributions and great documentation and making AI tooling accessible for everyone.

This repository is **an educational imitation and modular adaptation** of the official LangChain tutorial  
["Build a Custom RAG Agent"](https://docs.langchain.com/).

The purpose of this project is purely **for self-learning and experimentation**,  
to understand how Retrieval-Augmented Generation (RAG) and LangGraph workflows operate in practice.

Key differences from the official implementation include:
- Using **free or open-access models** (e.g., OpenRouter LLMs, HuggingFace embeddings) instead of proprietary APIs.
- Reorganizing the codebase into a **modular, object-oriented structure** for better maintainability.

All credits for the conceptual design, workflow idea, and base logic belong to **the LangChain team**.  
This project is a community learning resource and **not an official LangChain implementation**.

