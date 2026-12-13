"""
TransformersEngine performs a single-request prefill + greedy decode for Qwen3-0.6B.
and it satisfies the Engine Protocol from engines/base.py.

EOS token IDs (Qwen3-0.6B):
tokenizer.eos_token_id = 151645
model.generation_config.eos_token_id = [151645, 151643]
"""
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from engine import Request
from engines.request import RealRequest


class TransformersEngine:
    # Loads Qwen3-0.6B in float32 on CPU or accepts a pre-loaded model and tokenizer (for testing)
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        device: str = "cpu",
        *,
        model=None,
        tokenizer=None,
    ):
        self.device = device
        if model is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            self.model = (
                AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
                .to(device)
                .eval()
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        raw_eos = (
            getattr(self.model.generation_config, "eos_token_id", None)
            or self.tokenizer.eos_token_id
        )
        self.eos_token_ids: set[int] = (
            {raw_eos} if isinstance(raw_eos, int) else set(raw_eos or [])
        )

        self._cache: dict[int, object] = {}
        self._last_token: dict[int, int] = {}
        self._generated_ids: dict[int, list[int]] = {}

    # Runs prompt_ids[:-1] through the model to warm the KV cache
    # then it stores prompt_ids[-1] as the _last_token for the first decode step
    async def prefill(self, request: Request) -> None:
        req: RealRequest = request  # type: ignore[assignment]
        request.start_time = time.monotonic()
        if len(req.prompt_ids) >= 2:
            input_ids = torch.tensor(
                # we stop prefill at [:-1] b/ the first decode step needs an input token to run
                # and we want to feed the last token through the model in decode_step
                # if prefill ran all the way to the end, there would be no last token to feed through
                [req.prompt_ids[:-1]], dtype=torch.long
            ).to(self.device)
            with torch.no_grad():
                output = self.model(input_ids=input_ids, use_cache=True)
            self._cache[req.request_id] = output.cache
        else:
            self._cache[req.request_id] = None
        # Store the last token for the first decode step
        self._last_token[req.request_id] = req.prompt_ids[-1]
        self._generated_ids[req.request_id] = []

    async def decode_step(self, requests: list[Request]) -> list[Request]:
        if len(requests) == 1:
            return await self._decode_single(requests[0])
        # if multiple requests, decode_step dispatches to _decode_batched, which runs all of them through the model in one forward pass
        return await self._decode_batched(requests)

    """
    Gets the request's KV cache and last token, runs 1 Qwen forward pass with the pos id,
    takes the argmax of the output logits to get the next token,
    updates the last token, cache, and generated ids for the next step,
    and marks the request finished if it hit output_len or generted an EOS token.
    """
    async def _decode_single(self, req: Request) -> list[Request]:
        req_id = req.request_id                 # integer ID for this request
        past = self._cache[req_id]              # KV cache built during prefill (None if single-token prompt)
        last_token = self._last_token[req_id]   # get the token ID of the last prompt token
        input_ids = torch.tensor([[last_token]], dtype=torch.long).to(self.device)
        pos_id = past.get_seq_length() if past is not None else 0   # a sequence position (how far into the seq the token sits)
        position_ids = torch.tensor([[pos_id]], dtype=torch.long).to(self.device)
        with torch.no_grad():
            # self.model() looks up the embedding vector for that token ID, applies RoPE rotation to it using position_ids

            # basically runs 1 decode step
            output = self.model(
                input_ids=input_ids,            # passes in the last token ID as input_ids
                cache=past,                     # KV cache built during prefill
                position_ids=position_ids,      # tells the model where in the sequence this token sits (for RoPE)
                use_cache=True,
            )

        # runs the embedding vector over all the transformer layers, returning the logits for the next token and the updated KV cache  
        next_token = int(output.logits[0, -1].argmax())
        self._generated_ids[req_id].append(next_token)
        self._last_token[req_id] = next_token
        self._cache[req_id] = output.cache
        if next_token in self.eos_token_ids:
            req.tokens_generated = req.output_len
        else:
            req.tokens_generated += 1
        finished = []
        if req.is_finished:
            req.finish_time = time.monotonic()
            finished.append(req)
        return finished

    """
    Collects each request's KV cache length, builds one padded batched cache, runs a single Qwen forward
    pass for the whole batch, then extracts caches for each request back out.
    For shorter caches, the attention mask 0s out the left-padding so shorter requests don't attend to fake positions.
    Position IDs are set per-request to get_seq_length() so each token knows its correct position in its own sequence.
    """
    async def _decode_batched(self, requests: list[Request]) -> list[Request]:
        # Collect state for each request in the batch

        # Collect its ID
        req_ids = []
        for req in requests:
            req_ids.append(req.request_id)

        # Collect its KV cache object
        pasts = []
        for rid in req_ids:
            pasts.append(self._cache[rid])

        # Collect its current sequence length
        lengths = []
        for p in pasts:
            lengths.append(p.get_seq_length() if p is not None else 0)

        max_L = max(lengths)
        batch = len(requests)

        last_tokens = []
        for rid in req_ids:
            last_tokens.append([self._last_token[rid]])
        # input_ids is shape [batch, 1] where each row is 1 request's pending token (the ID of the token that needs to process next)
        # so you pack all N requests' pending tokens into 1 input_ids tensor of shape [N, 1] and feed it through the model in one forward pass
        input_ids = torch.tensor(last_tokens, dtype=torch.long).to(self.device)

        pos_id_rows = []
        for L in lengths:
            pos_id_rows.append([L])
        pos_ids = torch.tensor(pos_id_rows, dtype=torch.long).to(self.device)

        if max_L > 0:
            # Build a batched KV cache and run the model
            # Left-pads shorter caches with 0s all rows are max_L long and stacks them into [batch, heads, max_L, head_dim] tensors
            batched_past = self._build_batched_cache(pasts, lengths, max_L)
            attn_mask = torch.zeros(batch, max_L + 1, dtype=torch.long).to(self.device)
            for i, L in enumerate(lengths):
                attn_mask[i, max_L - L:] = 1
            with torch.no_grad():
                output = self.model(
                    input_ids=input_ids,
                    cache=batched_past,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=True,
                )
        else: # handles the rare case where every request has a None cache -> single-token prompts, so max_L = 0
            with torch.no_grad():
                output = self.model(
                    input_ids=input_ids,
                    position_ids=pos_ids,
                    use_cache=True,
                )

        # Extract results for each request in the batch and update their state
        out_cache = output.cache  # mutated in place (same object as batched_past)
        finished = []
        for i, (req, L) in enumerate(zip(requests, lengths)):
            rid = req.request_id
            # For each request we read the ith row's output logit, and argmax gives the next token
            next_token = int(output.logits[i, -1].argmax())
            self._generated_ids[rid].append(next_token)
            self._last_token[rid] = next_token
            self._cache[rid] = self._extract_single_cache(out_cache, i, L, max_L)
            if next_token in self.eos_token_ids:
                req.tokens_generated = req.output_len
            else:
                req.tokens_generated += 1
            if req.is_finished:
                req.finish_time = time.monotonic()
                finished.append(req)
        return finished

    def _build_batched_cache(self, pasts, lengths, max_L):
        # Grab shape metadata from any non-None cache
        # like the number of layers (28 for Qwen3-0.6B), number of KV heads, head dimension, and dtype
        ref = next(p for p in pasts if p is not None)
        num_layers = len(ref.layers)
        heads = ref.layers[0].keys.shape[1]
        head_dim = ref.layers[0].keys.shape[3]
        kv_dtype = ref.layers[0].keys.dtype

        batched = DynamicCache()
        # For each layer, loop over each request's cache
        for layer_idx in range(num_layers):
            keys_list, vals_list = [], []
            for past, L in zip(pasts, lengths):
                pad = max_L - L
                # If the request has a real cache, left-pad it with pad = max_L - L zero columns along the sequence dimension so it reaches max_L
                if past is None:
                    k = torch.zeros(1, heads, max_L, head_dim, dtype=kv_dtype).to(self.device)
                    v = torch.zeros(1, heads, max_L, head_dim, dtype=kv_dtype).to(self.device)
                # If its a single-token prompt, no prior KV, then create a full block of 0s of shape [1, heads, max_L, head_dim]
                else:
                    k = F.pad(past.layers[layer_idx].keys, (0, 0, pad, 0))
                    v = F.pad(past.layers[layer_idx].values, (0, 0, pad, 0))
                keys_list.append(k)
                vals_list.append(v)
            batched.update(
                # Stack all requests' tensors along the batch dimension into [batch, heads, max_L, head_dim]
                torch.cat(keys_list, dim=0),
                torch.cat(vals_list, dim=0),
                layer_idx=layer_idx,
            )
        return batched

    # After the forward pass, the model has appended the new decode step's KV entries to batched_cache in place
    def _extract_single_cache(self, batched_cache, batch_idx, L_i, max_L):
        # DynamicCache is a HuggingFace object that holds the KV cache for a sequence (KV tensors for every transformer layer)
        # Each layer stores its own keys and values as tensors of shape [batch, heads, seq_len, head_dim]
        # Model reads from it at the start of a forward pass and appends new entries to it at its end
        new_cache = DynamicCache()
        for layer_idx in range(len(batched_cache.layers)):
            # For request i, the real entries start at column max_L - L_i, so the slice cuts out just that request's row and strips the padding
            k = batched_cache.layers[layer_idx].keys[batch_idx:batch_idx+1, :, (max_L - L_i):, :].clone()
            v = batched_cache.layers[layer_idx].values[batch_idx:batch_idx+1, :, (max_L - L_i):, :].clone()
            new_cache.update(k, v, layer_idx=layer_idx)
        return new_cache

    # Returns the list of generated token IDs for a completed request
    def get_generated_ids(self, request_id: int) -> list[int]:
        return list(self._generated_ids.get(request_id, []))
