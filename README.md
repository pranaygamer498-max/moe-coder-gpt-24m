# MoE-CoderGPT (23.97M Parameters)
A sparse Mixture-of-Experts (MoE) Python coding Transformer built and trained from scratch in PyTorch.

- **Architecture:** 6 MoE Transformer layers, 8 routed SwiGLU experts + 1 shared expert (top_k=2), RMSNorm, load-balancing auxiliary loss.
- **Tokenizer:** Custom 4,096-token Byte-Level BPE code tokenizer (moe_code_tokenizer.json) with a zero-DLL pure-Python loader.
- **Training Data:** 17,275 Python instruction-to-code pairs (loss: 172.5 -> 0.28).
