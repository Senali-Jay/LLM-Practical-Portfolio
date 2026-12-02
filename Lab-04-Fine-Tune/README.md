\# Laboratory Session 04 - Fine-Tuning an LLM using LoRA/QLoRA



\*\*Module:\*\* PUSL3205 - Large Language Models and Generative AI



\## Objective



The objective of this laboratory session was to adapt a pretrained instruction-tuned language model to a specific domain using parameter-efficient fine-tuning techniques.



The practical focused on understanding LoRA, QLoRA, supervised fine-tuning and evaluating the differences between an original language model and its fine-tuned version.



\## Tasks and Implementation



\### 1. Environment Setup



The practical was implemented using Python, Google Colab, PyTorch and Hugging Face libraries.



| Library | Purpose |

|---|---|

| Transformers | Loading and generating text using pretrained models |

| Datasets | Preparing training and evaluation datasets |

| PEFT | Configuring LoRA adapters |

| TRL | Supervised fine-tuning using SFTTrainer |

| Accelerate | Hardware and training support |

| Bitsandbytes | Four-bit quantization for QLoRA |

| SacreBLEU | BLEU and chrF evaluation |

| Pandas | Processing experimental results |

| Matplotlib | Visualizing training performance |



The main training libraries were installed using compatible package versions.



```bash

pip install huggingface-hub==0.36.2 transformers==4.57.3 trl==0.26.0 peft==0.18.0 "accelerate>=1.10,<2" "datasets>=3,<5" "bitsandbytes>=0.48,<0.50" "sacrebleu>=2.5,<3" pandas matplotlib

```



\### 2. GPU Configuration



The notebook automatically detects the available device, GPU type, memory capacity and supported numerical precision.



A GPU is useful for LLM fine-tuning because it can perform large numbers of matrix operations in parallel, reducing training time compared with a CPU.



The hardware specifications and installed library versions are recorded in `lab04\_evidence/environment.json`.



\### 3. Model Selection



The pretrained model selected for this practical was:



\[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)



This is a small instruction-tuned causal language model containing approximately 494 million base parameters.



Unlike Laboratory Session 03, where a Transformer was trained from scratch, this activity focused on adapting an existing pretrained model to a specialised domain.



\### 4. Domain Dataset Preparation



A fictional university shop named Campus Essentials was selected as the domain.



The dataset contains questions about products, prices, opening hours, discounts, reservations, payment methods and return policies.



| Dataset | Number of Examples |

|---|---:|

| Training | 36 |

| Validation | 6 |

| Testing | 12 |

| Total entries | 54 |



The training dataset exceeds the laboratory requirement of at least 30 question-and-answer pairs.



The test dataset includes three previously seen questions and nine unseen questions. The unseen questions consist of seven paraphrased questions and two questions concerning unavailable information.



A consistent system prompt and the model's chat template were used to format the data.



The system prompt instructs the model to provide short, direct answers and avoid inventing unconfirmed shop information.



\### 5. LoRA Configuration



Low-Rank Adaptation was implemented using the PEFT library.



LoRA freezes the original model parameters and trains small low-rank matrices instead of updating every weight in the pretrained model.



| Parameter | Configuration |

|---|---:|

| LoRA rank | 8 |

| LoRA alpha | 16 |

| LoRA dropout | 0.05 |

| Task type | Causal Language Modelling |



Adapters were applied to the following attention and feed-forward projection layers:



```python

TARGETS = \[

&#x20;   'q\_proj', 'k\_proj', 'v\_proj', 'o\_proj',

&#x20;   'gate\_proj', 'up\_proj', 'down\_proj'

]

```



\### 6. QLoRA Configuration



The implementation also supports Quantized Low-Rank Adaptation.



QLoRA reduces memory requirements by storing eligible frozen base weights using four-bit NF4 quantization while training the LoRA adapters in higher precision.



The configuration includes:



\- Four-bit model loading.

\- NF4 quantization.

\- Double quantization.

\- Hardware-dependent computation precision.

\- Preparation of the quantized model for adapter training.



The notebook automatically selects a training method based on available GPU memory. Both methods can also be compared manually by setting `COMPARE\_BOTH = True`.



\### 7. Supervised Fine-Tuning



The model was configured for supervised fine-tuning using Hugging Face TRL's `SFTTrainer`.



| Training Parameter | Configuration |

|---|---:|

| Epochs | 6 |

| Learning rate | 0.0002 |

| GPU batch size | 2 |

| GPU gradient accumulation | 2 |

| Effective batch size | 4 |

| Maximum sequence length | 256 |

| Optimizer | AdamW |

| Random seed | 42 |



Completion-only loss was implemented so that training focuses on predicting the assistant's answer tokens rather than reproducing the user's question.



Gradient checkpointing, gradient clipping and validation-based checkpoint selection were used to improve memory efficiency and training stability.



\### 8. Model Evaluation



The original model and fine-tuned model were evaluated using the same questions, system prompt and generation settings.



The original model's answers were collected before attaching the LoRA adapters to ensure a valid before-and-after comparison.



The following evaluation methods were implemented:



| Metric | Purpose |

|---|---|

| Validation loss | Measures prediction error on validation answers |

| Perplexity | Measures uncertainty in next-token prediction |

| BLEU | Measures word-sequence overlap with reference answers |

| chrF | Measures character-level similarity |

| Keyword hit rate | Checks for expected facts or terms |

| BERTScore | Optional semantic similarity evaluation |

| Manual review | Assesses factual correctness and unsupported claims |



\### 9. Saving the Fine-Tuned Model



The trained adapter and tokenizer are saved using the PEFT format.



The implementation reloads the saved adapter with the original base model and checks whether the first generated test answer matches its pre-reload output.



Saving adapters separately reduces storage requirements compared with saving the entire pretrained model.



\### 10. Class Activity – Low-Rank Adaptation



A separate mathematical exercise demonstrates how LoRA modifies the effective output of a weight matrix while keeping the original matrix frozen.



The exercise uses two smaller trainable matrices and performs an optimizer update to demonstrate how low-rank adaptation works.



\## Results and Evidence



\### Evaluation Questions



The following reference answers were used to assess whether the model learned the fictional shop's information.



| Test Question | Reference Answer |

|---|---|

| How much is the StudyPack Mini? | LKR 875 |

| What is the Wednesday notebook discount? | 13% |

| How long are textbook reservations held? | 36 hours |

| How much does a notebook cost? | LKR 350 |

| Where is Campus Essentials located? | Beside the university library |

| What is the cost of the 32 GB flash drive? | LKR 1,850 |

| Can I buy a gaming monitor? | Availability is not confirmed |



These are reference answers from the dataset, not a claim that every generated answer was correct.



The actual original and fine-tuned responses are recorded in `answer\_comparison.csv`.



\### Supporting Experimental Evidence



The notebook exports its training and evaluation evidence to the `lab04\_evidence/` directory.



| Evidence File | Description |

|---|---|

| `environment.json` | Hardware and library information |

| `train\_data.json` | Training dataset |

| `validation\_data.json` | Validation dataset |

| `test\_data.json` | Test questions and reference answers |

| `answer\_comparison.csv` | Original and fine-tuned model responses |

| `evaluation\_metrics.csv` | BLEU, chrF and keyword hit rates |

| `training\_summary.csv` | Perplexity, memory usage and training time |

| `manual\_review.csv` | Template for factual answer assessment |

| `unseen\_overlap.png` | Evaluation comparison graph |

| `observations.md` | Automatically generated experimental observations |

| `lora/` or `qlora/` | Saved adapters, training history and loss curves |



The measured results should be interpreted using the exported evidence from the completed training run.



\## Observations



The practical demonstrates how a pretrained language model can be adapted to a specialised domain without updating all its original parameters.



LoRA reduces the number of trainable parameters, while QLoRA additionally reduces the storage requirements of many frozen base weights through quantization.



Separating seen and unseen questions is important because memorising training examples does not necessarily demonstrate generalisation. Questions with unavailable information also help identify whether the model generates unsupported claims.



Evaluation metrics such as BLEU, chrF and perplexity provide useful performance indicators but do not independently prove factual correctness. The generated responses must also be examined manually.



The small training dataset may limit generalisation and increase the risk of overfitting. Fine-tuning is useful for adapting model behaviour, but retrieval-based approaches may be more suitable when domain information changes frequently.



\## Learning Outcomes



\- Understood the difference between pre-training and fine-tuning.

\- Prepared a domain-specific question-and-answer dataset.

\- Applied prompt engineering and model-specific chat templates.

\- Understood parameter-efficient fine-tuning and LoRA.

\- Explored four-bit quantization and QLoRA.

\- Implemented supervised fine-tuning using SFTTrainer.

\- Understood gradient accumulation and gradient checkpointing.

\- Compared original and fine-tuned model responses.

\- Evaluated generative models using perplexity, BLEU and chrF.

\- Saved and reloaded PEFT model adapters.

\- Recognised the limitations of fine-tuning and automatic evaluation metrics.



