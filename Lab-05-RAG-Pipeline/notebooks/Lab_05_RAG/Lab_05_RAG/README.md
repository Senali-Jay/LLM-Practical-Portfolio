# Lab 05 - RAG Architecture

PUSL 3205 - Large Language Models and Generative AI

## Laboratory Session

Laboratory 5: RAG Architecture. Group 3: Corrective and Evidence-Verified RAG.

This is the RAG part of the original combined RAG_project. It keeps the original Streamlit interface, ingestion, basic RAG, reranking, corrective pipeline and evaluation script. The desktop agent, memory and Google Calendar code belong to Lab 6 and are not included here.

## Objective

Build a university assistant that can answer questions from uploaded PDFs. Compare basic RAG with corrective RAG and find out whether checking retrieval and verifying answers helps the assistant avoid unsupported answers.

## Tasks and Implementation

| File | Purpose |
| --- | --- |
| `ingest.py` | Reads PDFs, splits text into 1,000-character chunks with 150-character overlap, embeds them and stores them in ChromaDB. Uses document hashes to prevent duplicate indexing. |
| `rag_pipeline.py` | Basic vector retrieval, optional cross-encoder reranking and Llama generation. Also runs a simple terminal chat. |
| `corrective_rag.py` | Group 3: query expansion, quality checker, query rewriting and retry, compression, multi-hop retrieval and evidence verification. |
| `app.py` | Original Streamlit chat interface with upload, source pages, pipeline selection and stage details. |
| `evaluate.py` | Runs baseline and enhanced pipelines on the same questions and exports CSV results. |
| `eval_dataset.json` | Ten handbook-based questions and reference answers, including unanswerable questions. |
| `documents/` | Original handbook, with a single clean filename. |
| `data/`, `chroma_db/` | Local indexed copies and vector store, generated during use. |

### Architecture

```mermaid
flowchart TD
    P[PDF upload] --> I[Extract text and chunk]
    I --> E[Qwen3 embeddings]
    E --> V[(ChromaDB)]
    Q[Question] --> B[Basic RAG]
    B --> V
    V --> G[Generate baseline answer]
    Q --> X[HyDE and alternative queries]
    X --> R[Retrieve and rerank]
    V --> R
    R --> C{Retrieval quality}
    C -->|Weak, retry available| W[Rewrite query]
    W --> R
    C -->|Incorrect after retry| A[Abstain]
    C -->|Correct or borderline after retry| K[Compress and optional multi-hop]
    K --> L[Generate]
    L --> F{Verify evidence}
    F -->|Supported| S[Answer with sources]
    F -->|Partial or unsupported| T[Regenerate strictly and recheck]
    T -->|Supported| S
    T -->|Still unverified| A
```

The basic approach uses vector similarity alone. Group 3 adds checks before and after generating an answer. HyDE and alternative queries help when users describe a topic differently from the handbook. A cross-encoder ranks question-passage pairs. The checker uses score thresholds and an LLM second opinion for borderline cases. Retrying can recover missing evidence, but extra calls cost time. The final verifier is an LLM-based check, not a guarantee of truth. If a second verification still says PARTIAL or UNSUPPORTED, this submission abstains rather than returning that answer.

### Windows / VS Code setup

Install [Python 3.12](https://www.python.org/downloads/), [Ollama](https://ollama.com/download/windows) and the VS Code Python extension if needed. Open this folder in VS Code, then Terminal > New Terminal (PowerShell).

```powershell
py -3.12 --version
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -c "import chromadb; print('ChromaDB installed successfully')"
```

If activation is blocked, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same terminal, then activate again. Or use ` .\rag_env\Scripts\python.exe` instead of `python` without activation. Select `rag_env\Scripts\python.exe` under VS Code's Python: Select Interpreter.

The requirements file uses the direct library versions found in the original project's freeze. It avoids copying the whole virtual environment. The versions have not been reinstalled and tested in this environment. If a version cannot be found on your package index, check the error and your original working environment before changing pins. After successful setup, save the actual environment using `python -m pip freeze | Set-Content -Encoding utf8 requirements-lock.txt`.

```powershell
ollama list
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
Invoke-RestMethod http://localhost:11434/api/tags
```

Only pull models that are missing. If Ollama is not running, start the Ollama app or run `ollama serve` in a separate terminal. The cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` downloads on its first use; allow internet access for that download.

### Run the application

From this folder:

```powershell
python ingest.py
python -m streamlit run app.py
```

The CLI indexes the supplied PDF from `documents/` into a fresh local ChromaDB. You can alternatively upload one or more PDFs in the Streamlit sidebar and select Process documents. Open http://localhost:8501. Try Basic RAG, Reranked RAG and Corrective RAG (Group 3) with the same question. Expand Sources and How this answer was produced. To index another PDF from the terminal: `python ingest.py "C:\path\to\another.pdf"`.

For the terminal chat from the worksheet, use `python rag_pipeline.py` after ingestion. Type `exit` to close it.

### Evaluation

Keep only the supplied handbook indexed for these reference questions. Use a fresh ChromaDB if you have previously indexed unrelated material (rename the old `chroma_db` folder while the app is stopped if you need to keep it). The ten questions include six answerable and four unanswerable examples. Two questions need information from more than one page. Reference facts were checked against pages 12-14 of the supplied PDF; the original Q01 mislabeled elective modules as core and Q03 was a placeholder. Both were corrected.

```powershell
python evaluate.py --systems baseline full
```

Run a more detailed ablation (each stage adds a feature):

```powershell
python evaluate.py --systems baseline rerank expansion compression corrective multihop full
```

Optional threshold inspection: `python evaluate.py --calibrate`. Do not tune thresholds using the same questions and then claim an independent evaluation; use a separate calibration set for that purpose. Default thresholds remain the original values.

The evaluation saves `results/summary.csv` and per-system CSV files. It reports a retrieval hit, keyword fact recall, proxy answer correctness, proxy unsupported-answer rate, abstention accuracy, false abstention rate, latency and model calls. Retrieval hit means any listed supporting page, not all pages. Keyword matching can miss paraphrases or accept incorrect claims. Review the generated answers against the reference answers and sources manually before drawing conclusions. The full seven-stage comparison can be slow on a CPU.

## Results and Evidence

No live Ollama evaluation was run during separation. The supplied archive did not contain completed evaluation CSVs. After running the project, save real screenshots in `evidence/` and include `results/summary.csv` and the per-question CSVs in the submission.

Suggested screenshots: successful ingestion, multiple PDF upload, a supported answer with page citations, an unanswerable question, the corrective trace showing a retry or abstention, and the evaluation table. Do not invent results if a test fails.

## Observations

The original system already uses a stronger retrieval pipeline than simple top-k vector search. The checker and retry are useful because a vector store can always return the closest passages even when none answer the question. Reranking scores are not probabilities. A high score does not prove a passage contains the answer. The system may still miss information in tables, and compression can drop important context. The verifier can also make mistakes, especially with a small local model. Returning an abstention after a failed check is safer but may reject valid questions. More model calls mean more latency. The evaluation will show whether that trade-off helps on the supplied documents. The first reranker download and cold model load may be slower than later calls.

## Learning Outcomes

- I can explain the difference between indexing and retrieving information, and why an LLM needs external sources for university questions.
- I can extract PDF text, split it into chunks, generate embeddings and store them in a persistent vector database.
- I can explain why hashing avoids duplicate indexing and why source metadata matters for citations.
- I can compare basic vector search with reranking, query expansion and multi-hop retrieval.
- I can build a retrieval checker and retry weak searches rather than accepting the first result.
- I can explain why a model should abstain when evidence is missing and why verification can still fail.
- I can compare approaches using the same questions, review actual outputs, and consider accuracy, coverage and latency together.

## Changes from the combined project

The source was separated from the original `RAG_project.7z`. The original app and RAG stages were retained. Added a CLI ingestion option and terminal baseline chat, filtered empty chunks, corrected the evaluation questions, made a second PARTIAL verification abstain, and created separate dependency and setup files. The original handbook was present twice with identical bytes; only one is included. No existing ChromaDB, virtual environment, OAuth files or personal memory are included. The handbook is supplied for your lab; check permission before posting it to a public repository.

## References

- PUSL 3205 Lab Sheet 5, pages 1-6; Group 3 on page 6.
- Week 5 lecture notes: retrieval, reranking, query expansion, multi-hop and compression.
- Original RAG_project source code and Computing Awards Handbook, pages 12-14.
- https://docs.ollama.com/
- https://docs.langchain.com/
- https://docs.trychroma.com/
- https://docs.streamlit.io/
