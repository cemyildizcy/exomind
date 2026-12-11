"""Frozen LLM backends: local Ollama (llama.cpp) and HuggingFace 4-bit NF4."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLMBackend(Protocol):
    """Common deterministic generation protocol for all frozen LLM backends."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> tuple[str, float]:
        """Generate a response and return ``(response_text, latency_ms)``."""
        ...


class OllamaLlamaCppBackend:
    """HTTP client for local Ollama (llama.cpp 4-bit GGUF) frozen models.

    Supports ``llama3:8b``, ``qwen2.5:7b``, and Risk R1 3B controls
    (``llama3.2:3b``, ``qwen2.5:3b``).
    """

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 120.0,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> tuple[str, float]:
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "seed": int(seed),
                "temperature": float(temperature),
                "num_predict": int(max_tokens),
            },
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise RuntimeError(
                f"Ollama HTTP error {exc.code} for model={self.model_name}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach Ollama at {self.base_url}: {exc.reason}"
            ) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0

        data = json.loads(raw)
        message = data.get("message")
        if isinstance(message, dict) and "content" in message:
            text = str(message["content"])
        else:
            text = str(data.get("response", ""))
        return text, latency_ms


class HuggingFaceNF4Backend:
    """HuggingFace Transformers 4-bit NF4 backend for Linux/cloud reproduction."""

    def __init__(
        self,
        model_id: str,
        *,
        device_map: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.device_map = device_map
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=quant_config,
            device_map=self.device_map,
        )
        self._model.eval()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> tuple[str, float]:
        self._ensure_loaded()
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self._tokenizer, "apply_chat_template") and getattr(
            self._tokenizer, "chat_template", None
        ):
            prompt_text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"

        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        generated_ids = output_ids[0][prompt_len:]
        text = str(self._tokenizer.decode(generated_ids, skip_special_tokens=True))
        return text, latency_ms
