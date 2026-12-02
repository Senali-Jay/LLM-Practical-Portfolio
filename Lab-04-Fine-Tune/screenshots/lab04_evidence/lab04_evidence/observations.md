# Measured observations

These values come from this execution. Keyword hits are only a diagnostic.

## LORA
- 4,399,104 parameters were trainable (0.883% of the PEFT-reported total).
- Validation answer perplexity changed from 13.57 to 2.42. This is a change in reference prediction, not factual accuracy.
- Unseen BLEU changed from 1.80 to 25.29; chrF changed from 27.32 to 49.24.
- The unseen keyword hit rate changed from 11.1% to 22.2%. Read the actual answers before claiming better factual accuracy.
- Training took 85.4 seconds and adapter weights occupy 16.82 MiB.
- Peak CUDA allocated memory: 1.42 GiB.
- The first answer after reload matched: True.

Only one adaptation method was run. No measured LoRA versus QLoRA conclusion can be made.

Manual factual review is still required. Use manual_review.csv to record actual judgements.