"""Hugging Face causal LM wrapper: log-likelihood scoring and greedy generation.

Only transformers/torch are used; batching, padding, truncation and stop handling are implemented here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .hardware import detect


@dataclass
class ModelConfig:
    model: str
    revision: str | None = None
    dtype: str = "auto"
    device: str = "auto"
    batch_size: int = 0           # 0 = auto (8 on GPU, 1 on CPU)
    max_length: int | None = None
    peft: str | None = None
    trust_remote_code: bool = False
    chat: bool = False


class HFModel:
    def __init__(self, cfg: ModelConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg, self.torch = cfg, torch
        hw = detect()
        self.device = hw.device if cfg.device == "auto" else cfg.device
        token = os.environ.get("HF_TOKEN")
        kw = dict(revision=cfg.revision, trust_remote_code=cfg.trust_remote_code, token=token)
        self.tok = AutoTokenizer.from_pretrained(cfg.model, **kw)
        dtype = cfg.dtype
        if dtype == "auto" and self.device == "cpu":
            dtype = "float32"   # bf16/fp16 matmuls are slow or unsupported on many CPUs
        mkw = dict(kw, dtype=dtype if dtype == "auto" else getattr(torch, dtype))
        if self.device == "cuda" and hw.gpu_count > 1:
            mkw["device_map"] = "auto"     # shard across GPUs (needs accelerate)
        self.model = AutoModelForCausalLM.from_pretrained(cfg.model, **mkw)
        if "device_map" not in mkw:
            self.model.to(self.device)
        if cfg.peft:
            self.model.load_adapter(cfg.peft)   # needs peft
        self.model.eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.max_length = cfg.max_length or min(
            getattr(self.model.config, "max_position_embeddings", 2048) or 2048,
            self.tok.model_max_length if self.tok.model_max_length < 10**6 else 10**6)
        self.batch_size = cfg.batch_size or (8 if self.device in ("cuda", "mps") else 1)
        self.input_device = next(self.model.parameters()).device

    # ---------- prompt formatting ----------
    def render(self, turns: list[tuple[str, str]], final: str, system: str | None = None) -> str:
        """turns: few-shot (user, assistant) pairs; final: the user message to answer.
        Without --chat this is plain concatenation; with --chat the tokenizer's chat template is used."""
        if not self.cfg.chat or not getattr(self.tok, "chat_template", None):
            return final if not turns else "\n\n".join(u + a for u, a in turns) + "\n\n" + final
        msgs = [{"role": "system", "content": system}] if system else []
        for u, a in turns:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a.lstrip()}]
        msgs.append({"role": "user", "content": final})
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _enc(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"]

    # ---------- scoring ----------
    def loglikelihood(self, requests: list[tuple[str, str]]) -> list[tuple[float, bool]]:
        """For each (context, continuation): (sum log p(continuation | context), continuation is greedy)."""
        torch = self.torch
        encoded = []
        for ctx, cont in requests:
            # move trailing whitespace of the context into the continuation (tokenizer-friendly split)
            n = len(ctx) - len(ctx.rstrip())
            if n:
                ctx, cont = ctx[:-n], ctx[-n:] + cont
            c_ids = self._enc(ctx) if ctx else []
            if not c_ids:
                bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
                c_ids = [bos]
            x_ids = self._enc(cont)
            ids = (c_ids + x_ids)[-(self.max_length + 1):]
            encoded.append((ids, len(x_ids)))
        order = sorted(range(len(encoded)), key=lambda i: -len(encoded[i][0]))
        out: list = [None] * len(encoded)
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            seqs = [encoded[i][0][:-1] for i in idx]
            L = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), L), self.tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for r, s in enumerate(seqs):
                inp[r, :len(s)] = torch.tensor(s)
                att[r, :len(s)] = 1
            with torch.no_grad():
                logits = self.model(input_ids=inp.to(self.input_device),
                                    attention_mask=att.to(self.input_device)).logits.float()
            logp = torch.log_softmax(logits, dim=-1).cpu()
            for r, i in enumerate(idx):
                ids, k = encoded[i]
                s_len = len(ids) - 1
                target = torch.tensor(ids[-k:])
                lp = logp[r, s_len - k:s_len]
                ll = lp.gather(1, target[:, None]).sum().item()
                greedy = bool((lp.argmax(-1) == target).all())
                out[i] = (ll, greedy)
        return out

    # ---------- generation ----------
    def generate(self, prompts: list[str], until: list[str], max_new_tokens: int = 256) -> list[str]:
        torch = self.torch
        stops = [s for s in until if s] + ([self.tok.eos_token] if self.tok.eos_token else [])
        results: list = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"  # keep the end of long prompts
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            # keep at least half the window for the prompt; never exceed the context window in total
            budget = max(self.max_length - max_new_tokens, self.max_length // 2)
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           truncation=True, max_length=budget, add_special_tokens=False)
            enc = {k: v.to(self.input_device) for k, v in enc.items()}
            new = min(max_new_tokens, self.max_length - enc["input_ids"].shape[1])
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=new, do_sample=False,
                                          stop_strings=stops or None, tokenizer=self.tok,
                                          pad_token_id=self.tok.pad_token_id)
            for r, i in enumerate(idx):
                text = self.tok.decode(gen[r, enc["input_ids"].shape[1]:], skip_special_tokens=False)
                for s in stops:
                    if s in text:
                        text = text[:text.index(s)]
                results[i] = text
        return results
