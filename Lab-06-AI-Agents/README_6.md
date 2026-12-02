\# Laboratory Session 06 - Building a Tool-Using AI Agent with Ollama



\*\*Module:\*\* PUSL3205 - Large Language Models and Generative AI



\## Objective



To develop an intelligent AI agent capable of executing computer-based tasks, maintaining conversation memory, retrieving university information through RAG and interacting with Google Calendar using external tools.



\## Tasks and Implementation



\### 1. Environment Setup



The application was developed using Python 3.12, Visual Studio Code, PowerShell and Ollama.



The original project repository was used for this laboratory session.



```powershell

git clone https://github.com/Senali-Jay/RAG\_project.git

cd RAG\_project

```



The Python virtual environment was created and activated.



```powershell

python -m venv rag\_env

.\\rag\_env\\Scripts\\Activate.ps1

```



The required dependencies can be installed using:



```powershell

python -m pip install -r requirements.txt

```



Additional libraries required for Windows automation and Google Calendar integration:



```powershell

python -m pip install pyautogui pygetwindow pyperclip psutil tzdata google-api-python-client google-auth-httplib2 google-auth-oauthlib

```



The existing Ollama models from Laboratory Session 05 were reused.



```powershell

ollama list

```



\### 2. Technologies Used



| Technology | Purpose |

|---|---|

| LangChain | Agent development and tool integration |

| Ollama | Local model execution |

| Llama 3.2 3B | Language understanding and tool selection |

| Qwen3-Embedding 0.6B | Document embeddings |

| PyAutoGUI | Windows application automation |

| PyGetWindow | Window identification and management |

| Pyperclip | Text clipboard operations |

| Psutil | Computer system information |

| SQLite | Persistent long-term memory |

| ChromaDB | University knowledge retrieval |

| Google Calendar API | Calendar management |

| OAuth 2.0 | Google account authentication |



\### 3. Part A - Calculator and Multi-Tool Agent



The tool-using agent was implemented in `agent.py`.



```powershell

python agent.py

```



The agent provides six tools:



\- Windows Calculator

\- Date and time retrieval

\- Notepad automation

\- File searching

\- Text file creation

\- Computer system information



The language model identifies the appropriate tool, generates the required arguments and executes the selected function. Tool routing, argument correction and duplicate-call prevention are used to improve reliability.



\### 4. Part B - AI Agent with Memory



The memory-enabled agent was implemented in `mem\_rag\_agent.py`.



```powershell

python mem\_rag\_agent.py

```



Three types of memory were implemented:



| Memory Type | Description |

|---|---|

| Short-term memory | Maintains the most recent conversation messages. |

| Long-term memory | Stores user information persistently in an SQLite database. |

| Working memory | Tracks the current task, executed tools and tool results. |



Stored information can be inspected using:



```text

/memories

```



The stored memory can be cleared using:



```text

/forget

```



The SQLite database is maintained in `memory.db`.



\### 5. Part C - RAG-Powered AI Agent



The agent was integrated with the university knowledge base developed during Laboratory Session 05.



University documents are stored as vector embeddings in ChromaDB. The RAG tool retrieves relevant document passages and supplies them to the language model for answer generation.



The agent can combine calculation, memory retrieval and university knowledge retrieval within the same application.



The Streamlit interface can be launched when additional documents need to be indexed.



```powershell

python -m streamlit run app.py

```



\### 6. Part D - Google Calendar Integration



Google Calendar tools were implemented in `calendar\_tools.py` using the Google Calendar API and OAuth 2.0 authentication.



The authentication process can be initiated using:



```powershell

python calendar\_tools.py

```



The complete agent is launched using:



```powershell

python mem\_rag\_agent.py

```



The calendar integration supports checking today's schedule and creating new calendar events.



A human-in-the-loop approval mechanism requires user confirmation before an event is created, reducing the risk of unintended calendar changes.



\### 7. Project Structure



| File | Description |

|---|---|

| `agent.py` | Windows automation and multi-tool agent |

| `mem\_rag\_agent.py` | Memory, RAG and calendar-enabled agent |

| `calendar\_tools.py` | Google Calendar integration |

| `calc\_test.py` | Calculator window diagnostic script |

| `ingest.py` | Document processing and vector indexing |

| `rag\_pipeline.py` | RAG implementation |

| `app.py` | Streamlit interface |

| `memory.db` | Persistent SQLite memory |

| `chroma\_db/` | Vector database |

| `requirements.txt` | Python dependencies |



\## Results and Evidence



The experimental evidence is provided through screenshots captured during the practical testing of the original application.



\## Observations



The implementation demonstrates how a local language model can interact with external tools instead of relying entirely on text generation.



Tool routing helps limit the tools presented to the model, while argument correction improves the handling of incorrectly generated tool parameters. SQLite enables persistent storage of user information, and ChromaDB allows the agent to retrieve relevant university information.



Google Calendar integration introduces external API interaction and human approval before performing calendar modifications.



Potential limitations include incorrect tool selection, invalid tool arguments, unreliable document retrieval and the reasoning limitations of smaller local language models.



\## Learning Outcomes



\- Developed a tool-using AI agent using LangChain and Ollama.

\- Understood tool registration, selection and execution.

\- Implemented Windows application automation.

\- Integrated short-term, long-term and working memory.

\- Used SQLite for persistent user information storage.

\- Integrated RAG and vector database retrieval into an AI agent.

\- Understood Google Calendar API integration and OAuth authentication.

\- Applied human-in-the-loop approval for external actions.

\- Developed practical knowledge of AI agent testing and debugging.



