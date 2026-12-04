"""Hugging Face causal LM wrapper: log-likelihood scoring and greedy generation.

Cost levers implemented here:
- requests that need the same forward pass are computed once (e.g. MMLU's 4 single-token answers -> 1 pass)
- batch size adapts to memory: start large on GPU, halve on out-of-memory instead of failing
- CPU threads follow the container's CPU quota (no oversubscription under Docker/Kubernetes limits)
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .hardware import cpu_quota, detect


@dataclass
class ModelConfig:
    model: str
    revision: str | None = None
    dtype: str = "auto"
    device: str = "auto"
    batch_size: int = 0           # 0 = auto (adaptive on GPU/MPS, 1 on CPU)
    max_length: int | None = None
    peft: str | None = None
    trust_remote_code: bool = False
    allow_pickle: bool = False    # load legacy .bin (pickle) weights: can execute code on load
    chat: bool = False


def _is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or e.__class__.__name__ == "OutOfMemoryError"


class HFModel:
    def __init__(self, cfg: ModelConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg, self.torch = cfg, torch
        hw = detect()
        self.device = hw.device if cfg.device == "auto" else cfg.device
        if self.device == "cpu" and not os.environ.get("OMP_NUM_THREADS"):
            torch.set_num_threads(cpu_quota())
        kw = dict(revision=cfg.revision, trust_remote_code=cfg.trust_remote_code, token=os.environ.get("HF_TOKEN"))
        self.tok = AutoTokenizer.from_pretrained(cfg.model, **kw)
        dtype = cfg.dtype
        if dtype == "auto" and self.device == "cpu":
            dtype = "float32"   # bf16/fp16 matmuls are slow or unsupported on many CPUs
        mkw = dict(kw, dtype=dtype if dtype == "auto" else getattr(torch, dtype),
                   use_safetensors=None if cfg.allow_pickle else True)
        if self.device == "cuda" and hw.gpu_count > 1:
            mkw["device_map"] = "auto"     # shard across GPUs (needs accelerate)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(cfg.model, **mkw)
        except OSError as e:
            if not cfg.allow_pickle and "safetensors" in str(e).lower():
                raise SystemExit(f"{cfg.model} has no safetensors weights. Legacy pickle weights can run code "
                                 "when loaded; re-run with --allow-pickle only if you trust the publisher.") from e
            raise
        if "device_map" not in mkw:
            self.model.to(self.device)
        if cfg.peft:
            self.model.load_adapter(cfg.peft, token=kw["token"])
        self.model.eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.commit = getattr(self.model.config, "_commit_hash", None)
        tok_max = self.tok.model_max_length if self.tok.model_max_length < 10**6 else 10**6
        self.max_length = cfg.max_length or min(
            getattr(self.model.config, "max_position_embeddings", 2048) or 2048, tok_max)
        gpu = self.device.startswith(("cuda", "mps"))
        self.batch_size = cfg.batch_size or (32 if gpu else 1)
        self.adaptive = gpu and not cfg.batch_size
        self.input_device = next(self.model.parameters()).device

    @property
    def fingerprint(self) -> dict:
        c = self.cfg
        return {"model": c.model, "commit": self.commit or c.revision, "dtype": c.dtype, "peft": c.peft,
                "max_length": self.max_length}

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

    def _chunks(self, n_items: int, step):
        """Run step(start, size) over [0, n_items); on OOM halve the batch and retry the same chunk."""
        i = 0
        while i < n_items:
            size = min(self.batch_size, n_items - i)
            try:
                step(i, size)
                i += size
            except (RuntimeError, MemoryError) as e:
                if not (self.adaptive and _is_oom(e) and self.batch_size > 1):
                    raise
                self.batch_size //= 2
                if self.device.startswith("cuda"):
                    self.torch.cuda.empty_cache()
                print(f"  out of memory -> batch size {self.batch_size}")

    # ---------- scoring ----------
    def loglikelihood(self, requests: list[tuple[str, str]]) -> list[tuple[float, bool]]:
        """For each (context, continuation): (sum log p(continuation | context), continuation is greedy)."""
        torch = self.torch
        encoded = []
        for ctx, cont in requests:
            n = len(ctx) - len(ctx.rstrip())      # trailing whitespace of the context moves to the continuation
            if n:
                ctx, cont = ctx[:-n], ctx[-n:] + cont
            c_ids = self._enc(ctx) if ctx else []
            if not c_ids:
                bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
                c_ids = [bos]
            x_ids = self._enc(cont)
            ids = (c_ids + x_ids)[-(self.max_length + 1):]
            encoded.append((ids, min(len(x_ids), len(ids) - 1)))  # truncation can't cut into the scored part beyond 1 ctx token
        # One forward pass per distinct input sequence. Requests whose inputs are identical share it:
        # e.g. MMLU's four single-token answers " A"/" B"/" C"/" D" all need logits after the same prompt.
        slot_of: dict[tuple, int] = {}
        need: list[list[int]] = []
        kmax: list[int] = []
        which = []
        for ids, k in encoded:
            key = tuple(ids[:-1])
            if key not in slot_of:
                slot_of[key] = len(need)
                need.append(ids[:-1])
                kmax.append(0)
            s = slot_of[key]
            kmax[s] = max(kmax[s], k)
            which.append(s)
        order = sorted(range(len(need)), key=lambda i: -len(need[i]))
        rows: dict[int, object] = {}

        def step(start, size):
            idx = order[start:start + size]
            seqs = [need[i] for i in idx]
            L = max(len(x) for x in seqs)
            inp = torch.full((len(seqs), L), self.tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for r, x in enumerate(seqs):
                inp[r, :len(x)] = torch.tensor(x)
                att[r, :len(x)] = 1
            with torch.no_grad():
                logits = self.model(input_ids=inp.to(self.input_device),
                                    attention_mask=att.to(self.input_device)).logits
            for r, i in enumerate(idx):  # keep only the positions some request scores
                n = len(seqs[r])
                rows[i] = torch.log_softmax(logits[r, n - kmax[i]:n].float(), dim=-1).cpu()

        self._chunks(len(order), step)
        out = []
        for (ids, k), s in zip(encoded, which):
            lp = rows[s][kmax[s] - k:]
            target = torch.tensor(ids[-k:])
            out.append((lp.gather(1, target[:, None]).sum().item(), bool((lp.argmax(-1) == target).all())))
        return out

    # ---------- generation ----------
    def generate(self, prompts: list[str], until: list[str], max_new_tokens: int = 256) -> list[str]:
        torch = self.torch
        stops = [s for s in until if s] + ([self.tok.eos_token] if self.tok.eos_token else [])
        results: list = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"  # keep the end of long prompts

        def step(start, size):
            idx = order[start:start + size]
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

        self._chunks(len(order), step)
        return results
