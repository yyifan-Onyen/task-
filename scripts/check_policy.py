"""Verify graph replay and variable-length prefills against Transformers."""

import sys
import time

import torch

from tgte.policy import Decoder, load_policy

size = sys.argv[1]
train = "--lora" in sys.argv
torch.manual_seed(127)
model, tok = load_policy(size, train)
model.eval()
decoder = Decoder(model, tok, batch=16, pages=100)
inputs = [tok.encode("Predict a colour. " * i) for i in [3, 20, 68, 124, 170]]
with torch.no_grad():
    for repeat in range(2):
        decoder.reset()
        if train and repeat == 1:
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, 0.001)
        out = decoder.prefill([0, 1, 2, 3, 4], inputs)
        decoder.reserve(range(5, 16), [1] * 11)
        pos = [len(t) for t in inputs] + [0] * 11
        decoder.reserve(range(5), [p + 25 for p in pos[:5]])
        tokens = [int(x) for x in out.argmax(-1)] + [0] * 11
        nxt = decoder.decode(tokens, pos).clone()
        after = decoder.prefill([0, 2, 4], [[tokens[i], 132, 500, 91, 380] for i in (0, 2, 4)])
        for j, i in enumerate([0, 2, 4]):
            seq = inputs[i] + [tokens[i], 132, 500, 91, 380]
            ref = (
                model(input_ids=torch.tensor([seq], device="cuda"), logits_to_keep=6, use_cache=False)
                .logits[0, [0, 1, 5]]
                .float()
            )
            got = torch.stack([out[i], nxt[i], after[j]]).float()
            gap = (ref - got).abs()
            print(
                "input",
                len(seq),
                "argmax",
                ref.argmax(-1).tolist(),
                got.argmax(-1).tolist(),
                "mean gap",
                gap.mean().item(),
                "max gap",
                gap.max().item(),
                flush=True,
            )
            assert gap.mean() < 0.15 and gap.max() < 1.5
        decoder.reset()
        gen = torch.Generator(device="cuda").manual_seed(850)
        st = time.monotonic()
        result = decoder.act(list(range(16)), [tok.encode("In the world of science,")] * 16, 0.9, 64, gen)
        print(
            "took",
            time.monotonic() - st,
            "tokens",
            sum(map(len, result.values())),
            tok.decode(result[0]),
            flush=True,
        )
        print("peak GB", torch.cuda.max_memory_allocated() / 1e9, flush=True)
