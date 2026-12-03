# Final Reflection - PUSL3205 Practical Portfolio

## Introduction

Throughout the Large Language Models and Generative AI module, I developed practical knowledge of Natural Language Processing, Transformer architectures, fine-tuning, Retrieval-Augmented Generation and AI agents.

The six laboratory sessions helped me understand how language-processing systems progress from traditional machine learning models to more advanced systems capable of retrieving information, maintaining memory and interacting with external applications.

## Reflection on Laboratory Activities

### Laboratory 01 - Sentiment Analysis

The first laboratory introduced me to the importance of text preprocessing and numerical text representation.

I explored tokenization, stemming, lemmatization, Bag-of-Words, N-grams and TF-IDF. The Bag-of-Words Logistic Regression baseline achieved an accuracy of 80.98%, while the selected Linear SVM model using word and character TF-IDF achieved 83.16%.

Although the optimized model performed better, it still struggled with sarcasm, negation and contextual meaning.

This demonstrated that traditional machine learning can classify text effectively but has limitations when interpreting more complex language. I also understood the importance of preventing data leakage and evaluating models using independent test data.

### Laboratory 02 - AI in Everyday Challenges

This laboratory demonstrated how LLMs can support creativity, brainstorming and practical product development.

As a member of Group 6, I contributed research into sustainability reward mechanisms and potential AI applications. Our final product, EcoReward, was designed to encourage students to reduce single-use plastic through verified sustainable actions.

I was responsible for presenting the introductory section and explaining the problem addressed by the product.

An important observation was the distinction between AI-assisted recommendations and rule-based decision-making. While an LLM can provide personalised sustainability advice, fixed rules are more appropriate for calculating reward points consistently.

The activity also improved my understanding of teamwork, responsible AI, user behaviour and the practical considerations involved in product development.

### Laboratory 03 - Tiny Transformer Language Model

Building a Transformer from scratch helped me understand the internal mechanisms of language models rather than treating them as systems that simply generate text.

I explored character-level tokenization, embeddings, causal attention, feed-forward networks, residual connections and autoregressive generation.

The optimized Transformer achieved a validation loss of 2.0589, compared with 2.0839 for the baseline configuration. However, because multiple optimization techniques were combined, the improvement cannot be attributed to one particular mechanism.

The generated stories still contained spelling errors, repetition and incoherent phrases. This demonstrated the limitations of small model architectures, short context windows and restricted training datasets.

Developing the Gradio interface also provided practical experience in connecting a trained language model to an interactive user interface.

### Laboratory 04 - LoRA/QLoRA Fine-Tuning

This laboratory helped me understand how pretrained language models can be adapted to specific domains without retraining all their parameters.

Using LoRA, approximately 0.883% of the model parameters were trainable. Validation perplexity decreased from 13.57 to 2.42 following fine-tuning.

However, the improved evaluation metrics did not guarantee factual accuracy. For example, the fine-tuned model incorrectly stated that the StudyPack Mini cost LKR 195 instead of LKR 875.

This highlighted the limitations of relying exclusively on automatic evaluation metrics such as BLEU, chrF and perplexity. Manual examination of generated responses is necessary to identify hallucinations and incorrect factual information.

Although the implementation supports QLoRA, the recorded experiment used LoRA because the available Tesla T4 GPU had sufficient memory.

### Laboratory 05 - Retrieval-Augmented Generation

The RAG laboratory was one of the most challenging practical activities because it involved several interconnected components, including document ingestion, embeddings, vector databases, retrieval and language generation.



During testing, the application sometimes retrieved relevant documents but failed to produce a correct answer. Contextual compression removed important information, while evidence verification occasionally rejected valid responses.



Several corrections were introduced, including improved query reformulation, sentence-level evidence selection, adaptive retrieval and improved verification mechanisms.



To investigate the effectiveness of these techniques, two controlled comparative experiments were conducted using baseline RAG and the full Corrective and Evidence-Verified RAG architecture.



The first experiment used the Computing Award Handbook containing 39 indexed chunks, while the second experiment used six university documents containing 185 indexed chunks. Both experiments used the same ten evaluation questions, resulting in 40 individual question evaluations.



Although both architectures maintained a retrieval hit rate of 100%, the corrective architecture achieved a lower automated answer correctness rate of 50%, compared with 66.7% for the baseline.



Furthermore, the corrective architecture increased the false abstention rate from 16.7% to 50%. This occurred because the evidence verification mechanism occasionally rejected valid answers. For example, the system correctly identified the academic progression options for Computer Science but subsequently rejected its own response.



The results also demonstrated a significant computational trade-off. In the single-document experiment, average response latency increased from 29.616 seconds to 115.661 seconds when the corrective architecture was used.



Another important finding was that automated evaluation metrics do not necessarily reflect complete factual accuracy. Both architectures recorded an unsupported answer rate of 0% under the implemented scoring method, despite generating some partially incorrect responses.



These findings challenged the initial expectation that a more advanced architecture would automatically outperform a simpler implementation. The experiments demonstrated the importance of evaluating additional retrieval and verification mechanisms rather than assuming that increased architectural complexity guarantees improved performance.



This laboratory strengthened my understanding of document-grounded language generation, experimental evaluation, hallucination reduction and the trade-offs between accuracy, reliability and computational efficiency.

### Laboratory 06 - AI Agents

The final laboratory demonstrated how LLMs can interact with external tools and perform practical actions beyond text generation.

The implemented agents supported Windows Calculator, Notepad automation, file searching, file creation, system information retrieval, persistent SQLite memory, university knowledge retrieval and Google Calendar integration.

I gained an understanding of tool selection, function calling, conversation memory and external API authentication.

The Google Calendar integration also demonstrated the importance of human-in-the-loop approval before performing external actions.

My implementation covered all four assigned practical sections (Parts A–D), demonstrating tool execution, persistent memory, university knowledge retrieval and Google Calendar automation. These activities provided practical experience in developing agents capable of interacting with external systems while maintaining user control over important actions.

## Challenges Encountered

Several challenges were experienced throughout the practical activities:

* Handling sarcasm and contextual meaning in traditional sentiment classification.
* Generating coherent text using a small Transformer model.
* Improving factual accuracy through fine-tuning.
* Preventing hallucinations and false abstentions in RAG.
* Managing Python dependencies and local development environments.
* Ensuring reliable tool selection and execution within AI agents.
* Balancing computational efficiency with model performance and reliability.

These challenges demonstrated the importance of systematic debugging, experimental testing and critical evaluation.

## Future Improvements

Potential improvements to the practical implementations include:



\- Exploring contextual embeddings for sentiment classification.

\- Training the Tiny Transformer with larger datasets and longer context windows.

\- Expanding the fine-tuning dataset to improve factual generalisation.

\- Expanding the RAG evaluation dataset to include questions covering all six university documents.

\- Calibrating retrieval and verification thresholds to reduce false abstentions.

\- Improving document table extraction and retrieval efficiency.

\- Investigating selective evidence verification to reduce computational overhead.

\- Complementing automated evaluation metrics with manual factual assessment.

\- Strengthening agent tool validation, memory management and error handling.

## Overall Learning Outcomes

Through the six laboratory sessions, I developed the following practical knowledge and skills:

* Understanding traditional NLP and machine learning techniques.
* Implementing and training Transformer language models.
* Applying parameter-efficient fine-tuning.
* Evaluating language models using automatic metrics and manual observations.
* Developing document-grounded RAG applications.
* Implementing AI agents with memory and external tools.
* Understanding responsible AI, privacy and hallucination prevention.
* Improving debugging, problem-solving, teamwork and technical documentation skills.

## Conclusion

The practical activities provided a progressive understanding of language models, from traditional text classification to advanced agent-based applications.

One of the most important lessons gained was that improved numerical performance or fluent generated text does not necessarily indicate factual correctness or system reliability.

Effective AI development requires appropriate model selection, reliable data, systematic evaluation, responsible design and continuous improvement.

Overall, the module strengthened my technical understanding of LLMs and provided practical experience in developing, evaluating and critically analysing AI-powered systems.

