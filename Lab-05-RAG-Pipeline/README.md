# Laboratory Session 05 – Retrieval-Augmented Generation (RAG)

**Group 3 – Corrective and Evidence-Verified RAG**

## Objective

To develop a university document chatbot using Retrieval-Augmented Generation (RAG) that provides accurate, evidence-based responses. The practical focused on improving retrieval accuracy, reducing hallucinations, verifying generated answers and improving conversational interaction.

## Tasks and Implementation

### 1. Environment Setup

The application was developed using Python 3.12, Visual Studio Code and PowerShell.

The following libraries and technologies were used:

| Technology | Purpose |

|---|---|

| LangChain | RAG pipeline development |

| ChromaDB | Vector database |

| Streamlit | Interactive chatbot interface |

| PyMuPDF | PDF text extraction |

| Sentence Transformers | Document reranking |

| Python-docx | Document processing dependency |

| Ollama | Local model execution |

| Llama 3.2 3B | Language generation |

| Qwen3-Embedding 0.6B | Text embeddings |

### 2. Installation and Configuration

A Python virtual environment was created and activated.

```powershell

python -m venv rag_env

.\rag_env\Scripts\Activate.ps1

```

The project directory was opened and the required libraries were installed.

```powershell

cd Lab_05_RAG

python -m pip install -r requirements.txt

```

The language and embedding models were downloaded using Ollama.

```powershell

ollama pull llama3.2:3b

ollama pull qwen3-embedding:0.6b

ollama list

```

### 3. Running the Application

With the virtual environment activated and Ollama running, the Streamlit application was launched using:

```powershell

python -m streamlit run app.py

```

The application was accessed through the local URL displayed in the terminal.

```text

http://localhost:8501

```

The port may change if another Streamlit instance is running.

PDF documents were uploaded through the sidebar and indexed by selecting **Process documents**.

### 4. Document Processing and Retrieval

The uploaded PDFs were divided into chunks of 1,000 characters with an overlap of 150 characters. The chunks were converted into vector embeddings using Qwen3-Embedding and stored locally in ChromaDB.

The application supports three retrieval approaches:

- Basic RAG

- Reranked RAG

- Corrective and Evidence-Verified RAG

The advanced implementation includes HyDE, query expansion, cross-encoder reranking, contextual compression, multi-hop retrieval, retrieval quality checking and evidence verification.

### 5. Project Structure

| File | Description |

|---|---|

| `app.py` | Streamlit user interface |

| `ingest.py` | PDF processing and vector indexing |

| `rag_pipeline.py` | Retrieval and answer generation |

| `corrective_rag.py` | Advanced corrective RAG implementation |

| `evaluate.py` | Performance evaluation |

| `eval_dataset.json` | Evaluation questions |

| `requirements.txt` | Required Python libraries |

| `chroma_db/` | Persistent vector database |

| `data/` | Uploaded documents |

### 6. Problems Identified and Corrections

Several issues were identified through practical testing and corrected during development.

| Problem | Correction |

|---|---|

| Correct questions resulted in unnecessary abstentions. | Improved evidence selection and simplified generation prompts. |

| Contextual compression removed important sentence fragments. | Normalized PDF line breaks and preserved complete sentences and surrounding context. |

| Evidence verification used unreliable substring matching. | Implemented explicit verdict extraction and improved diagnostic logging. |

| Verification rejected answers containing valid information. | Used original, uncompressed evidence during verification. |

| Irrelevant passages distracted the language model. | Filtered weaker passages and improved generation instructions. |

| HyDE and multi-hop retrieval increased processing time unnecessarily. | Made advanced retrieval stages conditional on retrieval quality and question complexity. |

| Informal questions received poor retrieval scores. | Improved query reformulation and used rewritten questions during reranking. |

| Ambiguous retrieval prevented evidence selection. | Allowed sentence-level evidence selection for ambiguous retrieval results. |

| Extractive answers sounded robotic. | Introduced natural paraphrasing with evidence verification and quotation-based fallback. |

| General questions triggered unnecessary document searches. | Added direct responses explaining the chatbot's capabilities. |

| The collapsed sidebar could not be reopened. | Identified the toolbar-hiding CSS and revised the visibility of sidebar controls. |

The corrections were introduced through `fix_rag.py`, `fix_extractive.py`, `fix_final.py` and targeted code modifications. Existing model installations and the vector database were retained.

## Results and Evidence

The application was tested using the Computing Award Handbook and five additional University of Plymouth documents:

- Assessment Policy
- Extenuating Circumstances Policy
- Attendance and Engagement Policy
- Fees Policy
- Library and Digital Support Access Policy

### Document Ingestion Results

All six PDF documents were successfully processed, converted into vector embeddings and indexed in ChromaDB.

| Document | Indexed Chunks |
|---|---:|
| Computing Award Handbook | 39 |
| Library and Digital Support Access Policy | 7 |
| Assessment Policy | 16 |
| Attendance and Engagement Policy | 21 |
| Extenuating Circumstances Policy | 44 |
| Fees Policy | 58 |
| **Total** | **185** |

The successful ingestion of all six documents demonstrated the application's ability to process and maintain a knowledge base containing multiple university documents.

### Manual Experimental Results

| Test | Observed Result |
|---|---|
| Assessment feedback deadline before optimization | Incorrect abstention |
| Assessment feedback deadline after optimization | Correctly answered 20 working days |
| Maximum coursework extension before extractive correction | Incorrect abstention despite relevant evidence |
| Informal assignment feedback question before correction | Retrieved relevant evidence but abstained |
| Informal assignment feedback question after correction | Correct conversational answer with citation |
| General capability question | Correctly explained the chatbot's capabilities |
| Unavailable cafeteria menu | Correctly abstained |

### Initial Performance Observations

| Experiment | Response Time | Model Calls |
|---|---:|---:|
| Assessment feedback before adaptive correction | 195.27 s | 7 |
| Coursework extension before extractive correction | 218.04 s | 4 |
| Informal feedback question before final correction | 150.32 s | 6 |

The final corrections produced successful answers for previously unsuccessful assessment feedback questions. Final post-correction latency was not recorded for these individual manual tests. Therefore, a separate controlled comparative evaluation was conducted.

## Automated Comparative Evaluation

### Evaluation Objective

The objective of the evaluation was to investigate whether Corrective and Evidence-Verified RAG improves answer correctness, reduces unsupported responses and improves abstention accuracy compared with the baseline RAG architecture.

### Experimental Methodology

Two controlled experiments were conducted using the same evaluation dataset containing ten questions:

- Six answerable questions.
- Four questions labelled unanswerable.
- Single-hop and multi-hop questions.
- Questions requiring accurate academic information and module identification.

Both architectures used Llama 3.2 3B for language generation and Qwen3-Embedding 0.6B for document embeddings.

| Experimental Configuration | Experiment 1 | Experiment 2 |
|---|---|---|
| Document collection | Computing Award Handbook | Six university PDF documents |
| Number of documents | 1 | 6 |
| Indexed chunks | 39 | 185 |
| Evaluation questions | 10 | 10 |
| Architectures evaluated | Baseline and full corrective RAG | Baseline and full corrective RAG |
| Total question evaluations | 20 | 20 |

A total of 40 question evaluations were completed across the two experiments.

Separate temporary evaluation environments were created to prevent modifications to the application's existing vector database. Both experiments were executed using the existing evaluation script and unchanged RAG implementations.

The evaluation command was:

```powershell
python evaluate.py --systems baseline full
```

The second experiment retained the original handbook-based questions to investigate whether expanding the document collection introduced retrieval interference. It was not intended to measure question-answering accuracy across every individual policy document.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Retrieval Hit Rate | Proportion of answerable questions for which a retrieved source matched the expected document and supporting page information |
| Fact Recall | Proportion of expected key facts found in non-abstained answers |
| Automated Answer Correctness | Proportion of answerable questions answered with at least 50% key-fact recall |
| Unsupported Answer Rate | Automated indicator of answers containing no expected facts or answers provided to unanswerable questions |
| Abstention Accuracy | Proportion of questions for which the system correctly decided whether to answer or abstain |
| Correct Abstention Rate | Proportion of unanswerable questions correctly refused |
| False Abstention Rate | Proportion of answerable questions incorrectly refused |
| Average Latency | Mean response generation time per question |
| Average LLM Calls | Mean number of language model calls per question |

### Experimental Results

| Metric | Single PDF Baseline | Single PDF Corrective | Six PDFs Baseline | Six PDFs Corrective |
|---|---:|---:|---:|---:|
| Retrieval Hit Rate | 100% | 100% | 100% | 100% |
| Fact Recall | 71.9% | 69.0% | 71.9% | 69.0% |
| Automated Answer Correctness | 66.7% | 50.0% | 66.7% | 50.0% |
| Unsupported Answer Rate (Proxy) | 0% | 0% | 0% | 0% |
| Abstention Accuracy | 90% | 70% | 90% | 70% |
| Correct Abstention Rate | 100% | 100% | 100% | 100% |
| False Abstention Rate | 16.7% | 50% | 16.7% | 50% |
| Average Latency | 29.616 s | 115.661 s | 32.069 s | 108.111 s |
| Average LLM Calls | 1.0 | 3.9 | 1.0 | 3.6 |

### Experimental Evidence

The complete per-question results and summary metrics are available in the following files.

**Experiment 1 – Single Document**

- [Baseline RAG Results](notebooks/Lab_05_RAG/Lab_05_RAG/results/single_document/baseline_results.csv)
- [Corrective RAG Results](notebooks/Lab_05_RAG/Lab_05_RAG/results/single_document/full_results.csv)
- [Comparative Summary](notebooks/Lab_05_RAG/Lab_05_RAG/results/single_document/summary.csv)

**Experiment 2 – Six Documents**

- [Baseline RAG Results](notebooks/Lab_05_RAG/Lab_05_RAG/results/multi_document/baseline_results.csv)
- [Corrective RAG Results](notebooks/Lab_05_RAG/Lab_05_RAG/results/multi_document/full_results.csv)
- [Comparative Summary](notebooks/Lab_05_RAG/Lab_05_RAG/results/multi_document/summary.csv)

## Discussion and Analysis

### 1. Effect of Expanding the Document Collection

Increasing the document collection from 39 to 185 indexed chunks did not reduce the measured retrieval hit rate for either architecture.

Both systems achieved a retrieval hit rate of 100% and maintained the same automated answer correctness across the two experiments.

This indicates that the additional policy documents did not introduce measurable retrieval interference for the selected handbook questions.

However, retrieving a relevant document passage does not necessarily mean that all information required to construct a complete answer has been retrieved. Furthermore, the evaluation dataset was limited to ten questions, preventing broader conclusions about retrieval performance.

### 2. Answer Correctness and Evidence Verification

Contrary to the initial expectation, the full corrective architecture did not outperform the baseline RAG system.

The baseline achieved an automated answer correctness rate of 66.7%, while the corrective architecture achieved 50%.

One identified limitation was excessive evidence verification. For example, the system correctly generated MSc, MBA and PhD as the academic progression options for Computer Science. However, the verifier rejected the generated answer, resulting in an unnecessary abstention.

Similarly, the verifier produced contradictory reasoning when evaluating information about the duration of the Computer Science degree.

These observations demonstrate that an LLM-based verifier is not inherently reliable and may introduce additional reasoning errors.

### 3. Hallucination Prevention and Abstention

Both architectures correctly abstained on all four questions labelled unanswerable.

However, the corrective architecture increased the false abstention rate from 16.7% to 50%. The baseline incorrectly refused one of the six answerable questions, whereas the corrective system refused three.

Consequently, the overall abstention accuracy decreased from 90% to 70%.

This demonstrates the importance of balancing hallucination prevention with answer availability. Excessively strict verification may prevent users from receiving information that is present in the knowledge base.

### 4. Computational Cost and Latency

The additional retrieval, reranking, reasoning and verification stages substantially increased response latency.

In the single-document experiment, the corrective architecture required approximately 3.9 times the average response time of the baseline.

In the six-document experiment, the corrective architecture required approximately 3.4 times the average response time of the baseline.

The corrective architecture also increased average LLM calls from one to approximately four calls per question.

These results highlight the trade-off between architectural complexity and computational efficiency, particularly when using a locally hosted 3B language model.

### 5. Limitations of Automated Evaluation

Although both architectures achieved an automated unsupported answer rate of 0%, this does not establish that hallucinations were completely eliminated.

For example, both architectures identified CS302.3 as the Cryptography module code but classified it as a core module rather than the elective specified in the evaluation dataset.

The response nevertheless achieved a fact recall score of 0.5 because one of the two expected facts was present.

As the automated correctness metric accepts responses containing at least half of the expected facts, partially incorrect answers may be classified as correct.

Therefore, automated keyword-based evaluation should be complemented by manual factual verification and examination of the supporting document passages.

## Limitations and Future Improvements

The comparative evaluation identified several limitations:

- The small evaluation dataset limits the generalisability of the findings.
- The six-document experiment used handbook-based questions rather than questions covering every policy document.
- The local 3B language model occasionally misinterpreted retrieved information.
- Evidence verification sometimes rejected correct responses.
- Structured PDF tables remained challenging for accurate information extraction.
- Advanced retrieval and verification introduced considerable processing overhead.
- Keyword-based evaluation did not fully measure factual correctness.

Future improvements could include:

- Calibrating retrieval quality and evidence verification thresholds using an independent validation dataset.
- Investigating claim-level verification instead of rejecting an entire answer.
- Improving structured table extraction and preservation of relationships between table cells.
- Applying more selective verification to complex or uncertain questions.
- Expanding the evaluation dataset to cover all indexed university documents.
- Comparing automatic metrics with manually verified factual accuracy.
- Investigating more capable generation and verification models.

## Observations

The practical demonstrated that retrieving relevant document passages does not necessarily guarantee an accurate answer.

Adaptive retrieval and sentence-level evidence selection improved selected responses during manual testing. Natural paraphrasing also improved the conversational experience.

However, the controlled comparative evaluation revealed that the combined corrective architecture did not provide an overall improvement compared with the baseline.

Although advanced RAG mechanisms offer opportunities to improve reliability, their effectiveness depends on appropriate configuration, model capabilities, retrieval quality and evaluation methodology.

The results demonstrate that increasing architectural complexity does not automatically improve system performance. A simpler architecture may provide a more effective balance between accuracy, response availability and computational cost under certain conditions.

## Learning Outcomes

- Developed a local RAG chatbot using LangChain, ChromaDB, Ollama and Streamlit.
- Understood document chunking, embeddings, vector databases and semantic retrieval.
- Implemented reranking, HyDE, query expansion and corrective retrieval.
- Applied evidence verification and hallucination reduction techniques.
- Developed a multi-document ingestion and retrieval system.
- Conducted controlled baseline-versus-corrective RAG experiments.
- Evaluated retrieval quality, fact recall, abstention accuracy and response latency.
- Identified limitations in automated keyword-based evaluation.
- Understood the trade-offs between answer reliability, computational cost and architectural complexity.
- Gained practical experience in debugging, experimental evaluation and critical analysis of RAG systems.