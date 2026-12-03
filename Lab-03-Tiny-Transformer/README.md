# Laboratory Session 03 - Developing a Tiny Transformer Language Model

**Module:** PUSL3205 - Large Language Models and Generative AI

## Objective

The objective of this laboratory session was to develop a small Transformer language model from scratch using PyTorch and understand the architecture, training process and autoregressive text generation techniques used in Large Language Models.

The practical also explored how different architectural configurations affect model performance, training efficiency and generated text quality.

## Tasks and Implementation

### 1. Environment Setup

The practical was implemented using Python in a Jupyter Notebook environment.

| Library | Purpose |
|---|---|
| PyTorch | Transformer architecture and model training |
| Hugging Face Datasets | Loading the TinyStories dataset |
| Pandas | Experimental results and data analysis |
| NumPy | Numerical operations |
| Matplotlib | Training and validation loss visualization |
| Gradio | Interactive story generation interface |

The notebook automatically installs missing core dependencies.

For local execution, the libraries can also be installed using:

```bash
pip install torch datasets pandas numpy matplotlib gradio jupyter
```

Open `Lab_03_Tiny_Transformer.ipynb` in Google Colab or Jupyter Notebook and execute the cells in order. A GPU runtime is recommended for longer training experiments.

### 2. Dataset Loading and Exploration

The [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories) was loaded from Hugging Face.

A small subset was selected to reduce computational requirements.

| Dataset Partition | Number of Stories |
|---|---:|
| Training | 900 |
| Validation | 100 |
| Total | 1,000 |

Sample stories were displayed, and their character counts, word counts and text structures were examined.

The official training and validation partitions were used to maintain separation between training and evaluation data.

### 3. Text Preprocessing and Tokenization

A custom character-level tokenizer was developed to convert text into numerical token IDs.

Capitalization, punctuation and whitespace were retained because they are important for learning sentence structure and generating stories.

| Property | Value |
|---|---:|
| Vocabulary size | 75 |
| Training characters | 782,943 |
| Validation characters | 69,909 |
| Unknown validation characters | 0 |

The vocabulary was constructed using training data only.

Input and target sequences were prepared by shifting the text by one character, allowing the model to learn next-character prediction.

### 4. Transformer Architecture

The Tiny Transformer was implemented from scratch using PyTorch.

The architecture contains:

- Token embeddings.
- Learned positional embeddings.
- Masked multi-head self-attention.
- Feed-forward neural networks.
- Residual connections.
- Layer normalization.
- Language modelling head.

Causal masking prevents the model from accessing future tokens during prediction.

The baseline architecture was configured as follows:

| Parameter | Configuration |
|---|---:|
| Embedding dimension | 64 |
| Transformer layers | 2 |
| Attention heads | 2 |
| Feed-forward dimension | 128 |
| Context size | 64 |
| Batch size | 32 |
| Vocabulary size | 75 |
| Trainable parameters | 80,715 |

### 5. Model Initialization and Training

Cross-entropy loss and the AdamW optimizer were used to train the model.

| Training Setting | Configuration |
|---|---:|
| Learning rate | 0.001 |
| Random seed | 42 |
| CPU training epochs | 6 |
| Updates per epoch | 60 |
| Total training updates per model | 360 |
| Gradient clipping | 1.0 |

The model was trained through forward propagation, loss calculation, backpropagation and parameter updates.

Training and validation loss were recorded after each epoch. The model checkpoint with the lowest validation loss was retained.

### 6. Model Evaluation and Story Generation

Model performance was evaluated using validation loss, character-level perplexity and next-character prediction accuracy.

Perplexity was calculated as the exponential of the validation cross-entropy loss.

Story generation was implemented using autoregressive prediction, where each generated character becomes part of the input for the next prediction.

Different decoding methods were explored:

- Greedy decoding.
- Temperature-based sampling.
- Top-k sampling.

### 7. Architecture Experiments and Optimization

Different Transformer configurations were compared using the same dataset, tokenizer, validation windows and training budget.

The experiments included:

- Two-layer Transformer baseline.
- One-layer Transformer.
- Four-head Transformer.
- Optimized Transformer using scaled dot-product attention (SDPA), pre-layer normalization and weight tying.

Additional performance mechanisms included vectorized batch preparation, gradient clipping, inference mode and optional BF16 mixed precision on supported GPUs.

Weight tying reduced the number of trainable parameters by sharing the token embedding and output layer weights.

### 8. Lecturer's Class Activity

A separate Transformer experiment was implemented based on the lecturer's `transformer_practice.py`.

The model was trained using repeated sentences about a cat and a dog.

The configuration included one Transformer layer, four attention heads, 32-dimensional embeddings and a context size of 32 characters.

This exercise demonstrated how a small Transformer learns repeated textual patterns.

### 9. Saving the Model and Gradio Integration

The best-performing model was saved as:

```text
lab03_evidence/tiny_transformer.pt
```

The checkpoint contains the trained weights, model configuration, tokenizer vocabulary and experimental results.

The saved model was successfully reloaded, and its predictions were checked against the original model.

An optional Gradio interface was implemented to allow users to enter story prompts and generate text interactively.

## Results and Evidence

### Baseline Training Results

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 3.1164 | 2.5469 |
| 2 | 2.4378 | 2.3800 |
| 3 | 2.3328 | 2.2981 |
| 4 | 2.2428 | 2.1968 |
| 5 | 2.1650 | 2.1223 |
| 6 | 2.1072 | 2.0839 |

The baseline validation loss decreased from 4.3263 before training to 2.0839 after training.

### Model Performance Comparison

| Model | Parameters | Validation Loss | Perplexity | Character Accuracy |
|---|---:|---:|---:|---:|
| Lecture baseline | 80,715 | 2.0839 | 8.0360 | 36.28% |
| One layer | 47,243 | 2.2933 | 9.9075 | 31.80% |
| Four heads | 80,715 | 2.0776 | 7.9852 | 36.27% |
| Optimized SDPA + Pre-Norm + Weight Tying | 75,968 | 2.0589 | 7.8371 | 38.77% |

The optimized configuration achieved the lowest validation loss and highest next-character accuracy in the recorded experiment.

### Training Efficiency

| Model | Training Time |
|---|---:|
| Lecture baseline | 16.46 seconds |
| One layer | 9.97 seconds |
| Four heads | 17.55 seconds |
| Optimized model | 13.66 seconds |

These timings were recorded during the CPU training run and exclude validation time.

### Class Activity Results

The repeated cat-and-dog text experiment achieved a final loss of 0.6121 and perplexity of 1.844 after 300 training updates.

These results demonstrate learning on repeated training text rather than independent generalization.

### Supporting Evidence

The notebook contains dataset samples, tokenization outputs, causal masking demonstrations, model architecture details, loss curves, evaluation results and generated stories.

The following evidence files are generated inside `lab03_evidence/`:

- `story_lengths.png`
- `causal_mask.png`
- `baseline_loss.png`
- `experiment_loss.png`
- `model_comparison.csv`
- `decoding_samples.csv`
- `generated_stories.csv`
- `tiny_transformer.pt`
- `run_config.json`

## Observations

The training and validation losses decreased consistently, demonstrating that the Transformer learned character patterns from the TinyStories dataset.

Increasing the number of attention heads produced a small improvement in validation loss, while reducing the number of Transformer layers decreased predictive performance.

The optimized architecture achieved better validation results with fewer parameters than the baseline. However, the experiment combined multiple optimizations, so the improvement cannot be attributed to a single mechanism.

Although the model learned basic language patterns, generated stories still contained repetition, spelling errors and incomplete sentences. The small training dataset, limited model capacity and short context window contributed to these limitations.

The practical demonstrated that lower perplexity does not necessarily guarantee coherent story generation.

## Learning Outcomes

- Understood the internal architecture of Transformer language models.
- Implemented character-level tokenization and next-token prediction.
- Applied token embeddings, positional embeddings and causal attention.
- Trained a Transformer using PyTorch, cross-entropy loss and AdamW.
- Evaluated language models using validation loss, perplexity and token accuracy.
- Compared different attention configurations and optimization techniques.
- Implemented autoregressive generation and sampling strategies.
- Saved and reloaded trained model checkpoints.
- Developed an interactive text generation interface using Gradio.
- Recognised the limitations of small language models and the difference between story generation and conversational assistants.

## Jupyter Notebook

[View Laboratory Notebook](notebooks/Lab_03_Tiny_Transformer.ipynb)

## Saved Model Checkpoint

[Download Trained Transformer Model](results/lab03_evidence/tiny_transformer.pt)
