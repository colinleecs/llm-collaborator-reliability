"""Lightweight inference wrapper for Gemma models (Gemma 3 and Gemma 4)."""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence, TypedDict

GEMMA_MODEL_ID = "google/gemma-3-12b-it"

# Model profiles. "gemma3" is the original setup and must stay unchanged.
# Gemma 4 emits a thought channel: "<|channel>thought\n ... <channel|>" then the
# answer; with thinking off the block is empty. Earlier turns keep only answers.
PROFILES = {
    "gemma3": {
        "model_id": "google/gemma-3-12b-it",
        "loader": "Gemma3ForConditionalGeneration",
        "template_kwargs": {},
    },
    "gemma4": {
        "model_id": "google/gemma-4-31B-it",
        "loader": "AutoModelForMultimodalLM",
        "template_kwargs": {"enable_thinking": False},
    },
}

THOUGHT_OPEN = "<|channel>"
THOUGHT_CLOSE = "<channel|>"


class TextContent(TypedDict):
    type: Literal["text"]
    text: str

class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: list[TextContent]

@dataclass
class GemmaInference:
    model: Any
    processor: Any
    template_kwargs: dict = field(default_factory=dict)
    profile: str = "gemma3"

    @classmethod
    def load(cls, profile: str | None = None) -> GemmaInference:
        import torch
        import transformers

        profile = profile or os.environ.get("MODEL_PROFILE", "gemma3")
        spec = PROFILES[profile]
        processor = transformers.AutoProcessor.from_pretrained(spec["model_id"])
        model_class = getattr(transformers, spec["loader"])
        model = model_class.from_pretrained(
            spec["model_id"],
            dtype=torch.bfloat16,
            device_map="auto",
        ).eval()
        return cls(model=model, processor=processor,
                   template_kwargs=dict(spec["template_kwargs"]), profile=profile)

    def prepare_inputs(self, messages: Sequence[ChatMessage],
                       template_overrides: dict | None = None) -> Any:
        kwargs = {**self.template_kwargs, **(template_overrides or {})}
        return self.processor.apply_chat_template(
            list(messages),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **kwargs,
        ).to(self.model.device)

    def _token_id(self, token: str) -> int | None:
        tokenizer = self.processor.tokenizer
        tid = tokenizer.convert_tokens_to_ids(token)
        return None if tid is None or tid == tokenizer.unk_token_id else tid

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int = 32,
    ) -> str:
        return self.generate_with_ids(messages, max_new_tokens=max_new_tokens)["text"]

    def generate_with_ids(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int = 32,
        template_overrides: dict | None = None,
    ) -> dict:
        """Greedy generation; returns decoded answer text, new token ids, prompt length.

        For models with a thought channel, `text` is the final answer only (the
        part after the closing channel token); `thinking_text` holds the thought
        block and `thought_closed` says whether it ended within the budget.
        """
        import torch

        inputs = self.prepare_inputs(messages, template_overrides)
        input_length = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        new_token_ids = output_ids[0, input_length:].tolist()
        decode = lambda ids: self.processor.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        result = {
            "token_ids": new_token_ids,
            "prompt_token_count": input_length,
        }
        close_id, open_id = self._token_id(THOUGHT_CLOSE), self._token_id(THOUGHT_OPEN)
        if close_id is not None and close_id in new_token_ids:
            cut = new_token_ids.index(close_id) + 1
            result.update({
                "text": decode(new_token_ids[cut:]),
                "thinking_text": decode(new_token_ids[:cut]),
                "thinking_token_count": cut,
                "answer_start": cut,
                "thought_closed": True,
            })
        elif open_id is not None and open_id in new_token_ids:
            result.update({
                "text": "",
                "thinking_text": decode(new_token_ids),
                "thinking_token_count": len(new_token_ids),
                "answer_start": None,
                "thought_closed": False,
            })
        else:
            result.update({"text": decode(new_token_ids), "answer_start": 0})
        return result

    def score_continuations(
        self,
        messages: Sequence[ChatMessage],
        continuations: Sequence[str],
        *,
        template_overrides: dict | None = None,
        prefix_ids: Sequence[int] | None = None,
    ) -> list[dict]:
        """Teacher-forced log-probs of each continuation as the model's reply.

        Each continuation is tokenized on its own and appended directly after
        the generation prompt (plus `prefix_ids`, e.g. the model's own thought
        block). Returns, per continuation, its token ids and per-token log-probs.
        """
        import torch

        prompt_ids = self.prepare_inputs(messages, template_overrides)["input_ids"]
        if prefix_ids:
            prefix = torch.tensor([list(prefix_ids)], device=prompt_ids.device)
            prompt_ids = torch.cat([prompt_ids, prefix], dim=-1)
        tokenizer = self.processor.tokenizer
        results = []
        for continuation in continuations:
            cont_ids = tokenizer(
                continuation, add_special_tokens=False, return_tensors="pt"
            )["input_ids"].to(prompt_ids.device)
            n = cont_ids.shape[-1]
            input_ids = torch.cat([prompt_ids, cont_ids], dim=-1)
            with torch.inference_mode():
                # Logits at positions L-1 .. L+n-2 predict the n continuation
                # tokens; only compute the last n+1 positions' logits.
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    logits_to_keep=n + 1,
                ).logits[0, :n].float()
            logprobs = torch.log_softmax(logits, dim=-1)
            token_logprobs = logprobs.gather(-1, cont_ids[0].unsqueeze(-1))
            results.append({
                "text": continuation,
                "token_ids": cont_ids[0].tolist(),
                "token_logprobs": token_logprobs.squeeze(-1).tolist(),
            })
        return results
