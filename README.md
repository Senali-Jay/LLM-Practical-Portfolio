\# PUSL3205 - LLM Practical Portfolio



\## Introduction



This repository contains my individual practical portfolio for PUSL3205 - Large Language Models and Generative AI, submitted as part of the P1 practical assessment.



The portfolio documents six laboratory sessions covering traditional Natural Language Processing, LLM-assisted product development, Transformer architectures, parameter-efficient fine-tuning, Retrieval-Augmented Generation and AI agents.



Each laboratory includes implementation details, practical evidence, experimental results, observations and learning outcomes where applicable.



\## Laboratory Sessions



| Laboratory | Title | Documentation |

|---|---|---|

| Lab 01 | Sentiment Analysis Using Traditional Machine Learning | \[View Lab 01](Lab-01-Machine-Learning/README.md) |

| Lab 02 | AI in Everyday Challenges – EcoReward | \[View Lab 02](Lab-02-LLM-Everyday-Life/README.md) |

| Lab 03 | Developing a Tiny Transformer Language Model | \[View Lab 03](Lab-03-Tiny-Transformer/README.md) |

| Lab 04 | Fine-Tuning an LLM Using LoRA/QLoRA | \[View Lab 04](Lab-04-Fine-Tune/README.md) |

| Lab 05 | Corrective and Evidence-Verified RAG | \[View Lab 05](Lab-05-RAG-Pipeline/README.md) |

| Lab 06 | Building a Tool-Using AI Agent with Ollama | \[View Lab 06](Lab-06-AI-Agents/README.md) |



\## Portfolio Overview



\### Lab 01 - Sentiment Analysis



Applied text preprocessing, Bag-of-Words, N-grams and TF-IDF to classify positive and negative reviews. Logistic Regression and Linear SVM models were compared using cross-validation and held-out test data.



\### Lab 02 - AI in Everyday Challenges



Worked with Group 6 to develop EcoReward, a conceptual sustainability reward system designed to reduce single-use plastic consumption among university students. LLMs supported brainstorming, product development and feature refinement.



\### Lab 03 - Tiny Transformer



Implemented a character-level Transformer language model from scratch using PyTorch and the TinyStories dataset. Compared different architectural configurations and developed a Gradio interface for story generation.



\### Lab 04 - LoRA/QLoRA Fine-Tuning



Fine-tuned Qwen2.5-0.5B-Instruct using LoRA on a fictional university shop dataset. Compared original and fine-tuned model responses using seen and unseen questions, perplexity, BLEU and chrF. QLoRA was included as an alternative configuration.



\### Lab 05 - RAG Architecture



Developed a university document assistant using LangChain, ChromaDB, Ollama and Streamlit. As part of Group 3, explored corrective retrieval, query reformulation, contextual compression, reranking and evidence verification.



\### Lab 06 - AI Agents



Developed tool-using AI agents supporting Windows automation, SQLite memory, university knowledge retrieval and Google Calendar integration. The completed work covers Parts A–D of the laboratory sheet.



\## Technologies Used



| Category | Technologies |

|---|---|

| Programming | Python |

| Natural Language Processing | NLTK, Scikit-learn |

| Deep Learning | PyTorch |

| LLM Development | Hugging Face Transformers, PEFT, TRL |

| Local Language Models | Ollama, Llama 3.2 |

| Retrieval-Augmented Generation | LangChain, ChromaDB, Sentence Transformers |

| User Interfaces | Streamlit, Gradio |

| Agent Tools | PyAutoGUI, PyGetWindow, SQLite |

| External Integration | Google Calendar API, OAuth 2.0 |

| Development Environments | Google Colab, Jupyter Notebook, Visual Studio Code |

| Version Control | Git and GitHub |



\## Running the Practical Activities



Labs 01, 03 and 04 were developed in Python notebook environments. Labs 05 and 06 use locally installed Python dependencies and Ollama.



Individual laboratory documentation contains the relevant installation commands, configurations and execution instructions.



Virtual environments, private credentials and generated local databases are excluded from version control. Required dependencies and databases can be recreated using the provided instructions.







