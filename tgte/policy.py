"""One resident Qwen3 policy for both online rollouts and TRL optimization.

Prefill uses variable-length FlashAttention. CUDA graphs replay one decoding
step over the *same* projection modules as training, including active LoRAs.
Pages only contain past keys/values for the current batch, never model weights.
"""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np
import torch
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import rotate_half

from tgte.hub import model_path

PAGE = 256


def load_policy(size, train=False, adapter=None):
    """Start from the pinned base model. Never merge adapters into base weights."""
    path = model_path(size)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": 0},
        local_files_only=True,
    )
    model.config.use_cache = False
    if train or adapter:
        from peft import LoraConfig, PeftModel, get_peft_model

        if adapter:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
        else:
            model = get_peft_model(
                model,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.0,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                    bias="none",
                ),
            )
    return model, tok


def causal_model(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


class CacheCapacity(Exception):
    """The live contexts do not jointly fit; continue them in smaller batches."""


class Decoder:
    def __init__(self, model, tokenizer, batch=24, pages=320, max_context=32768, graphs=True):
        self.model = model
        self.tok = tokenizer
        self.lm = causal_model(model)
        self.body = self.lm.model
        cfg = self.lm.config
        assert cfg.model_type == "qwen3" and not cfg.sliding_window
        assert cfg.max_position_embeddings >= max_context
        self.dim = cfg.head_dim
        self.batch = batch
        self.pages = pages
        self.max_context = max_context
        self.device = self.body.embed_tokens.weight.device
        self.eos = {tokenizer.eos_token_id, tokenizer.pad_token_id}
        self.kv = torch.empty(
            (len(self.body.layers), 2, pages, PAGE, cfg.num_key_value_heads, self.dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.block_table = torch.zeros(
            (batch, (max_context + PAGE - 1) // PAGE), dtype=torch.int32, device=self.device
        )
        self.next_ids = torch.zeros(batch, dtype=torch.long, device=self.device)
        self.next_pos = torch.zeros(batch, dtype=torch.int32, device=self.device)
        self.graph = None
        self.reset()
        if graphs:
            self._capture()

    def reset(self):
        self.used = 0
        self.blocks = [[] for _ in range(self.batch)]
        self.lens = [0] * self.batch
        self.table_cpu = np.zeros(self.block_table.shape, dtype=np.int32)

    def reserve(self, slots, sizes):
        for slot, length in zip(slots, sizes, strict=True):
            if length > self.max_context:
                raise ValueError(f"Context too large ({length} > {self.max_context})")
            need = (length + PAGE - 1) // PAGE
            current = len(self.blocks[slot])
            if need > current:
                if self.used + need - current > self.pages:
                    raise CacheCapacity()
                new = list(range(self.used, self.used + need - current))
                self.used += len(new)
                self.blocks[slot].extend(new)
                self.table_cpu[slot, current:need] = new
        self.block_table.copy_(torch.from_numpy(self.table_cpu))

    @torch.no_grad()
    def _capture(self):
        self.reserve(range(self.batch), [1] * self.batch)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._decode()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.graph_logits = self._decode()
        torch.cuda.current_stream().wait_stream(stream)
        self.reset()

    def _run(self, ids, positions, *, prefill=None):
        h = self.body.embed_tokens(ids)
        cos, sin = self.body.rotary_emb(h, positions[None])
        cos, sin = cos[0, :, None], sin[0, :, None]
        for layer, (k_cache, v_cache) in zip(self.body.layers, self.kv, strict=True):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.q_norm(a.q_proj(x).view(len(ids), -1, self.dim))
            k = a.k_norm(a.k_proj(x).view(len(ids), -1, self.dim))
            v = a.v_proj(x).view(len(ids), -1, self.dim)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            if prefill is None:
                out = flash_attn_with_kvcache(
                    q[:, None],
                    k_cache,
                    v_cache,
                    k=k[:, None],
                    v=v[:, None],
                    cache_seqlens=positions,
                    block_table=self.block_table,
                    causal=True,
                    num_splits=1,
                )
            else:
                index, table, cu_q, cu_k, max_q, max_k = prefill
                k_cache.flatten(0, 1).index_copy_(0, index, k)
                v_cache.flatten(0, 1).index_copy_(0, index, v)
                out = flash_attn_varlen_func(
                    q, k_cache, v_cache, cu_q, cu_k, max_q, max_k, causal=True, block_table=table
                )
            h = h + a.o_proj(out.reshape(len(ids), -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        if prefill is not None:
            h = h.index_select(0, prefill[2][1:] - 1)
        return self.lm.lm_head(self.body.norm(h))

    def _decode(self):
        return self._run(self.next_ids, self.next_pos)

    def _tensor(self, values, dtype=torch.int32):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    @torch.no_grad()
    def prefill(self, slots: Sequence[int], pieces: Sequence[list[int]]):
        """Append unpadded observations, starting at each row's own KV length."""
        sizes = list(map(len, pieces))
        starts = [self.lens[i] for i in slots]
        ends = [s + n for s, n in zip(starts, sizes, strict=True)]
        assert min(sizes) > 0
        self.reserve(slots, ends)
        if sum(sizes) > 6144:
            if len(slots) == 1:
                self.prefill(slots, [pieces[0][:4096]])
                return self.prefill(slots, [pieces[0][4096:]])
            cut = len(slots) // 2
            return torch.cat(
                [self.prefill(slots[:cut], pieces[:cut]), self.prefill(slots[cut:], pieces[cut:])]
            )
        ids = self._tensor(list(itertools.chain.from_iterable(pieces)), torch.long)
        positions = self._tensor(
            np.concatenate([np.arange(a, b) for a, b in zip(starts, ends, strict=True)])
        )
        cu_q = self._tensor([0, *itertools.accumulate(sizes)])
        cu_k = self._tensor([0, *itertools.accumulate(ends)])
        rows = self._tensor(slots)
        table = self.block_table.index_select(0, rows)
        offsets = self._tensor(np.repeat(np.arange(len(slots)), sizes))
        index = table[offsets, positions // PAGE] * PAGE + positions % PAGE
        args = index.long(), table, cu_q, cu_k, max(sizes), max(ends)
        out = self._run(ids, positions, prefill=args)
        for i, end in zip(slots, ends, strict=True):
            self.lens[i] = end
        return out

    @torch.no_grad()
    def decode(self, tokens, positions):
        self.next_ids.copy_(self._tensor(tokens, torch.long))
        self.next_pos.copy_(self._tensor(positions))
        if self.graph is not None:
            self.graph.replay()
            return self.graph_logits
        return self._decode()

    @staticmethod
    def _sample(logits, temperature, generator):
        if temperature == 0:
            return logits.argmax(-1)
        # Exact categorical draw, with no top-k/p truncation.
        g = torch.empty_like(logits, dtype=torch.float).exponential_(generator=generator)
        return torch.argmax(logits.float() / temperature - g.log_(), dim=-1)

    @torch.no_grad()
    def act(self, slots, pieces, temperature, max_tokens, generator, token_cap=None):
        """Return newly generated ids only. EOS is charged and included.

        Every slot has a distinct cache page, including idle rows during
        replay. A stopped row may overwrite its final scratch location, which
        is never read again before the next prefill replaces it.
        """
        sizes = dict(zip(slots, map(len, pieces), strict=True))
        self.reserve(
            range(self.batch),
            [
                self.lens[i] + sizes[i] + max_tokens if i in sizes else max(1, self.lens[i])
                for i in range(self.batch)
            ],
        )
        logits = self.prefill(slots, pieces)
        output = {i: [] for i in slots}
        active = list(slots)
        tokens, pos = [0] * self.batch, [0] * self.batch
        for t in range(max_tokens):
            if not active or token_cap == 0:
                break
            if t:
                logits = self.decode(tokens, pos)
                for i in active:
                    self.lens[i] += 1
            sampled = self._sample(logits, temperature, generator).tolist()
            if token_cap is not None:
                active = active[:token_cap]
                token_cap -= len(active)
            remaining = []
            for j, i in enumerate(active):
                token = sampled[i] if t else sampled[j]
                output[i].append(token)
                # Even an immediately sampled EOS must not write over the
                # first prompt token while longer rows finish this turn.
                pos[i] = self.lens[i]
                tokens[i] = token
                if token not in self.eos:
                    remaining.append(i)
            active = remaining
        # The last sampled id has not yet been consumed by decode.
        return output
