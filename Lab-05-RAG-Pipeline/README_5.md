\# Laboratory Session 05 – Retrieval-Augmented Generation (RAG)



\*\*Group 3 – Corrective and Evidence-Verified RAG\*\*



\## Objective



To develop a university document chatbot using Retrieval-Augmented Generation (RAG) that provides accurate, evidence-based responses. The practical focused on improving retrieval accuracy, reducing hallucinations, verifying generated answers and improving conversational interaction.



\## Tasks and Implementation



\### 1. Environment Setup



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



\### 2. Installation and Configuration



A Python virtual environment was created and activated.



```powershell

python -m venv rag\_env

.\\rag\_env\\Scripts\\Activate.ps1

```



The project directory was opened and the required libraries were installed.



```powershell

cd Lab\_05\_RAG

python -m pip install -r requirements.txt

```



The language and embedding models were downloaded using Ollama.



```powershell

ollama pull llama3.2:3b

ollama pull qwen3-embedding:0.6b

ollama list

```



\### 3. Running the Application



With the virtual environment activated and Ollama running, the Streamlit application was launched using:



```powershell

python -m streamlit run app.py

```



The application was accessed through the local URL displayed in the terminal.



```text

http://localhost:8501

```



The port may change if another Streamlit instance is running.



PDF documents were uploaded through the sidebar and indexed by selecting \*\*Process documents\*\*.



\### 4. Document Processing and Retrieval



The uploaded PDFs were divided into chunks of 1,000 characters with an overlap of 150 characters. The chunks were converted into vector embeddings using Qwen3-Embedding and stored locally in ChromaDB.



The application supports three retrieval approaches:



\- Basic RAG

\- Reranked RAG

\- Corrective and Evidence-Verified RAG



The advanced implementation includes HyDE, query expansion, cross-encoder reranking, contextual compression, multi-hop retrieval, retrieval quality checking and evidence verification.



\### 5. Project Structure



| File | Description |

|---|---|

| `app.py` | Streamlit user interface |

| `ingest.py` | PDF processing and vector indexing |

| `rag\_pipeline.py` | Retrieval and answer generation |

| `corrective\_rag.py` | Advanced corrective RAG implementation |

| `evaluate.py` | Performance evaluation |

| `eval\_dataset.json` | Evaluation questions |

| `requirements.txt` | Required Python libraries |

| `chroma\_db/` | Persistent vector database |

| `data/` | Uploaded documents |



\### 6. Problems Identified and Corrections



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



The corrections were introduced through `fix\_rag.py`, `fix\_extractive.py`, `fix\_final.py` and targeted code modifications. Existing model installations and the vector database were retained.



\## Results and Evidence



The application was tested using the Computing Award Handbook and five additional University of Plymouth documents:



\- Assessment Policy

\- Extenuating Circumstances Policy

\- Attendance and Engagement Policy

\- Fees Policy

\- Library and Digital Support Access Policy



\### Experimental Results



| Test | Observed Result |

|---|---|

| Assessment feedback deadline before optimization | Incorrect abstention |

| Assessment feedback deadline after optimization | Correctly answered 20 working days |

| Maximum coursework extension before extractive correction | Incorrect abstention despite relevant evidence |

| Informal assignment feedback question before correction | Retrieved relevant evidence but abstained |

| Informal assignment feedback question after correction | Correct conversational answer with citation |

| General capability question | Correctly explained the chatbot's capabilities |

| Unavailable cafeteria menu | Correctly abstained |



\### Performance Observations



| Experiment | Response Time | Model Calls |

|---|---:|---:|

| Assessment feedback before adaptive correction | 195.27 s | 7 |

| Coursework extension before extractive correction | 218.04 s | 4 |

| Informal feedback question before final correction | 150.32 s | 6 |



The final corrections produced successful answers for the previously unsuccessful assessment feedback questions. Final post-correction latency and overall accuracy were not recorded in these manual results.



\### Automated Evaluation



The baseline and full corrective pipeline can be compared using the existing evaluation dataset.



```powershell

python evaluate.py --systems baseline full

```



\## Observations



The initial implementation demonstrated that retrieving the correct document does not necessarily guarantee an accurate answer. Contextual compression, irrelevant passages and unreliable evidence verification contributed to false abstentions.



Adaptive retrieval and sentence-level evidence selection improved the system's ability to answer both direct and informal questions. Natural paraphrasing also improved the conversational experience without removing source verification.



The system successfully abstained when requested information was unavailable. However, structured PDF tables, small language model limitations and multi-turn conversational memory remain areas for future improvement.



\## Learning Outcomes



\- Developed a local RAG chatbot using LangChain, ChromaDB, Ollama and Streamlit.

\- Understood document chunking, embeddings, vector databases and semantic retrieval.

\- Implemented reranking, HyDE, query expansion and corrective retrieval.

\- Applied evidence verification and hallucination prevention techniques.

\- Identified and corrected practical retrieval and generation issues.

\- Improved conversational responses while maintaining evidence grounding.

\- Gained experience in debugging, performance evaluation and experimental testing.

