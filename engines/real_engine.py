"""
TransformersEngine performs a single-request prefill + greedy decode for Qwen3-0.6B.
and it satisfies the Engine Protocol from engines/base.py.

EOS token IDs (Qwen3-0.6B):
tokenizer.eos_token_id = 151645
model.generation_config.eos_token_id = [151645, 151643]
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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

    # Single-request only
    # Feeds the last token through the model at the correct position, reads the KV cache back via output.cache, and
    # appends the argmax token to _generated_ids. And on EOS, sets tokens_generated = output_len to signal copletion without extra decode steps.
    async def decode_step(self, requests: list[Request]) -> list[Request]:
        if len(requests) != 1:
            raise NotImplementedError(
                "Batched decode not yet implemented — coming in Task 5"
            )
        req = requests[0]
        req_id = req.request_id
        past = self._cache[req_id]

        input_ids = torch.tensor(
            [[self._last_token[req_id]]], dtype=torch.long
        ).to(self.device)

        # pos_id = how many tokens are already in the KV cache, which is how Qwen knows which position this new token is at
        pos_id = past.get_seq_length() if past is not None else 0

        # position_ids is used to tell the model which position in the sequence this token is at, so that it can apply the correct positional embedding
        # and Qwen uses RoPE to encode position, so we need to pass the correct position_id for the last token
        
        # and position_ids is just a single value which is simply how many tokens are already in the KV cache (pos_id)
        position_ids = torch.tensor([[pos_id]], dtype=torch.long).to(self.device)
        # at a high level RoPE works by rotating that vector based on position_ids
        # and during attention, the model computes it between this token's Q vector and all the K vectors in the KV cache which were each encoded w/ their own positions during prefill
        # aka the position info is already baked into the Ks from when they were computed

        with torch.no_grad():
            output = self.model(
                input_ids=input_ids,
                cache=past, # running the model with cache=past, it processes the new input token and appends its KV to the cache and returns the updated cache
                position_ids=position_ids,
                use_cache=True,
            )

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

    # Returns the list of generated token IDs for a completed request
    def get_generated_ids(self, request_id: int) -> list[int]:
        return list(self._generated_ids.get(request_id, []))
