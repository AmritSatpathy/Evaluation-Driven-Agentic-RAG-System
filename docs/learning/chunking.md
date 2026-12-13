# Chunk size, overlap and retrieval

A chunk is the unit that receives a lexical score or embedding. Reducing chunk size can separate a method's name from its restrictions. Increasing chunk size can mix unrelated instructions and can cause a model to truncate the evidence. Overlap replicates text near boundaries. For a long character sequence with window length $L$ and overlap $o$, the stride is $L-o$ and the approximate duplication factor is $L/(L-o)$. Structural boundaries and oversized blocks change that approximation.

Evaluate each splitter using evidence offsets independent of its chunk IDs. Record chunk count, character and model-token distributions, truncation and indexing cost along with retrieval metrics. Compare model context capacity in model tokens. The M1 lexical token units provide an offline splitter for comparison. See [EVALUATION.md](../../EVALUATION.md).
