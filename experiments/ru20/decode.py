"""Пакетная генерация текста с Qwen3 на Apple Silicon с общим началом запроса"""

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache


def generate(model, tok, prompts, prefix_cache, width, limit, temp=0.75, min_p=0.05):
    results = []
    eos = set(tok.eos_token_ids)
    for start in range(0, len(prompts), width):
        seqs = prompts[start : start + width]
        batch = len(seqs)
        size = max(map(len, seqs))
        seq = mx.array([t + [0] * (size - len(t)) for t in seqs])
        positions = mx.array([len(t) - 1 for t in seqs])
        caches = []
        for source in prefix_cache:
            layer = BatchKVCache([0] * batch)
            k, v = source.keys_and_values()
            count = k.shape[2]
            space = limit + size
            layer.step = count + space
            layer.state = tuple(
                mx.pad(
                    mx.broadcast_to(x, (batch, *x.shape[1:])),
                    [(0, 0), (0, 0), (0, space), (0, 0)],
                )
                for x in (k, v)
            ) + (mx.full((batch,), count, dtype=mx.int32), layer.left_padding, count)
            layer.prepare(right_padding=[size - len(t) for t in seqs])
            caches.append(layer)
        h = model.model(seq, cache=caches)
        h = h[mx.arange(batch), positions]
        for cache in caches:
            cache.finalize()
        ids = list(range(batch))
        outputs = [[] for t in seqs]
        chunk = []
        for step in range(limit):
            logits = model.model.embed_tokens.as_linear(h).astype(mx.float32)
            allowed = logits >= mx.max(logits, axis=-1, keepdims=True) + mx.log(
                mx.array(min_p)
            )
            nxt = mx.random.categorical(mx.where(allowed, logits / temp, -float("inf")))
            mx.async_eval(nxt)
            chunk.append(nxt)
            if (step + 1) % 8 == 0 or step + 1 == limit:
                block = mx.stack(chunk, axis=1).tolist()
                chunk = []
                alive = []
                for j, row in enumerate(block):
                    for token in row:
                        if token in eos:
                            break
                        outputs[ids[j]].append(token)
                    else:
                        alive.append(j)
                if not alive or step + 1 == limit:
                    break
                if len(alive) != len(ids):
                    ids = [ids[j] for j in alive]
                    idx = mx.array(alive)
                    for layer in caches:
                        layer.filter(idx)
                    nxt = nxt[idx]
            h = model.model(nxt[:, None], cache=caches)[:, 0, :]
        results.extend(outputs)
        del caches, h
    return [tok.decode(t) for t in results], results
