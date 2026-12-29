import json
import re
from pathlib import Path
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"
base_dir = Path(__file__).parent
model_path = base_dir / "moe_coder_gpt.pt"
tok_path = base_dir / "moe_code_tokenizer.json"

class PurePythonBPETokenizer:
    """Zero-DLL pure-Python reader for Hugging Face Byte-Level BPE tokenizer.json."""
    def __init__(self, json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.vocab = data["model"]["vocab"]
        self.id_to_tok = {v: k for k, v in self.vocab.items()}
        for sp in data.get("added_tokens", []):
            self.vocab[sp["content"]] = sp["id"]
            self.id_to_tok[sp["id"]] = sp["content"]

        merges = data["model"]["merges"]
        self.bpe_ranks = {}
        for rank, m in enumerate(merges):
            pair = tuple(m) if isinstance(m, list) else tuple(m.split(" "))
            self.bpe_ranks[pair] = rank

        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.byte_encoder = dict(zip(bs, [chr(c) for c in cs]))
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.cache = {}

    def get_vocab_size(self):
        return len(self.vocab)

    def token_to_id(self, token):
        return self.vocab.get(token)

    def _bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return word
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        self.cache[token] = word
        return word

 
    def encode(self, text):
        # Match Hugging Face ByteLevel pre-tokenizer word splitting (keeps leading spaces attached to words)
        pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[a-zA-Z]+| ?[0-9]+| ?[^\s\w]+|\s+(?!\S)|\s+""")
        unk_id = self.vocab.get("<|unk|>", 1)
        ids = []
        for chunk in re.findall(pat, text):
            b_str = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
            for tok in self._bpe(b_str):
                ids.append(self.vocab.get(tok, unk_id))
        return type("Enc", (), {"ids": ids})()

    def decode(self, ids):
        special = {"<|pad|>", "<|unk|>", "<|end|>"}
        text = "".join(self.id_to_tok.get(i, "") for i in ids if self.id_to_tok.get(i, "") not in special)
        byte_arr = bytearray([self.byte_decoder[c] for c in text if c in self.byte_decoder])
        return byte_arr.decode("utf-8", errors="replace")

@dataclass
class MoEConfig:
    vocab_size: int = 4096
    max_seq_len: int = 384
    dim: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_experts: int = 8
    top_k: int = 2
    expert_dim: int = 512
    aux_loss_coef: float = 0.01

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

class SwiGLUExpert(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class SparseMoELayer(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.dim, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(cfg.dim, cfg.expert_dim) for _ in range(cfg.n_experts)])
        self.shared_expert = SwiGLUExpert(cfg.dim, cfg.expert_dim)

    def forward(self, x):
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        router_probs = F.softmax(self.router(x_flat), dim=-1)
        topk_weights, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        routed_out = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            token_idx, k_pos = torch.where(topk_indices == expert_idx)
            if token_idx.numel() > 0:
                expert_output = expert(x_flat[token_idx])
                weights = topk_weights[token_idx, k_pos].unsqueeze(-1)
                routed_out.index_add_(0, token_idx, (expert_output * weights).to(routed_out.dtype))

        out = routed_out + self.shared_expert(x_flat)
        return out.reshape(B, T, D)

class MoETransformerBlock(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.attn = nn.MultiheadAttention(cfg.dim, cfg.n_heads, batch_first=True, bias=False)
        self.moe_norm = RMSNorm(cfg.dim)
        self.moe = SparseMoELayer(cfg)

    def forward(self, x, causal_mask):
        h = self.attn_norm(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, is_causal=True, need_weights=False)
        x = x + attn_out
        return x + self.moe(self.moe_norm(x))

class MoECoderGPT(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim, padding_idx=0)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.dim)
        self.blocks = nn.ModuleList([MoETransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        for block in self.blocks:
            x = block(x, causal_mask)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def smart_reply(self, tokenizer, prompt_text, max_new_tokens=220, temperature=0.12, top_k=3, min_new_tokens=10):
        self.eval()
        end_id = tokenizer.token_to_id("<|end|>")
        pad_id = tokenizer.token_to_id("<|pad|>")
        ids = tokenizer.encode(prompt_text).ids
        idx = torch.tensor([ids], dtype=torch.long, device=device)

        for step in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len:]
            logits = self(idx_cond)[:, -1, :] / temperature
            logits[:, pad_id] = -float("Inf")
            if step < min_new_tokens:
                logits[:, end_id] = -float("Inf")

            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            if next_idx.item() == end_id:
                break
            idx = torch.cat((idx, next_idx), dim=1)

        return tokenizer.decode(idx[0, len(ids):].tolist()).strip()

print("Loading MoE-CoderGPT...")
tokenizer = PurePythonBPETokenizer(tok_path)
ckpt = torch.load(model_path, map_location=device, weights_only=False)
cfg = ckpt.get("cfg", MoEConfig(vocab_size=tokenizer.get_vocab_size()))

model = MoECoderGPT(cfg).to(device)
model.load_state_dict(ckpt["model_state"])
print(f"Loaded MoE-CoderGPT ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params) on {device}!")
print("Ask any Python question (type 'exit' to quit):\n")

while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue
    if user_input.lower() == "exit":
        print("MoE-CoderGPT: Goodbye!")
        break
    prompt = f"q: {user_input}\na:\n"
    print(f"MoE-CoderGPT:\n{model.smart_reply(tokenizer, prompt)}\n")
