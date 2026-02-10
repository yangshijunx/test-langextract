"""Custom OpenAI-compatible API provider for LangExtract.

This provider enables using any OpenAI-compatible API with LangExtract.
Supports DeepSeek, Kimi, Qwen, Claude, and other OpenAI-compatible services.

Usage:
    import langextract as lx
    from custom_provider import OpenAICompatibleLanguageModel

    # Create provider instance
    model = OpenAICompatibleLanguageModel(
        model_id="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key="your-api-key",
    )

    # Use with extract
    result = lx.extract(
        text_or_documents="Your text here",
        model=model,
        prompt_description="Extract information",
        examples=[example],
    )

Or register via entry point in pyproject.toml:
    [project.entry-points."langextract.providers"]
    openai_compatible = "custom_provider:OpenAICompatibleLanguageModel"
"""

from __future__ import annotations

import dataclasses
import logging
import os
from collections.abc import Iterator, Sequence
from typing import Any
import urllib.parse

import requests

from langextract.core import base_model
from langextract.core import exceptions
from langextract.core import schema
from langextract.core import types as core_types
from langextract.providers import router

# Setup logging
logger = logging.getLogger(__name__)


# Default configuration (from environment or fallback values)
_DEFAULT_TIMEOUT = 120
_DEFAULT_TEMPERATURE = 0.1
_DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "sk-AkM0OqNgE92AU7uzxhsauQ")
_DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://llm.xk-devops.com")
_DEFAULT_MODEL = os.environ.get("ANALYSIS_LLM_MODEL", "claude-sonnet-4-5-thinking")


@router.register(
    r"deepseek-.*",
    r"kimi-.*",
    r"qwen-.*",
    r"moonshot-.*",
    r"baichuan-.*",
    r"chatglm-.*",
    r"yi-.*",
    r"minimax-.*",
    r"openai-compatible-.*",
    priority=10,  # Higher priority than default providers
)
@dataclasses.dataclass(init=False)
class OpenAICompatibleLanguageModel(base_model.BaseLanguageModel):
    """Language model provider for OpenAI-compatible APIs.

    Supports any API that follows the OpenAI chat completions format,
    including DeepSeek, Kimi, Qwen, and other Chinese LLM providers.

    Args:
        model_id: The model identifier (e.g., "deepseek-chat", "moonshot-v1-8k").
        base_url: The base URL of the API (e.g., "https://api.deepseek.com/v1").
        api_key: The API key for authentication.
        timeout: Request timeout in seconds. Defaults to 120.
        temperature: Sampling temperature. Defaults to 0.1.
        max_tokens: Maximum tokens to generate.
        **kwargs: Additional parameters passed to the API.
    """

    _model: str
    _base_url: str
    _api_key: str | None
    _timeout: int
    _temperature: float
    _max_tokens: int | None
    _extra_kwargs: dict[str, Any]
    format_type: core_types.FormatType = core_types.FormatType.JSON

    def __repr__(self) -> str:
        api_key_display = '[REDACTED]' if self._api_key else None
        return (
            f'{self.__class__.__name__}('
            f'model={self._model!r}, '
            f'base_url={self._base_url!r}, '
            f'api_key={api_key_display})'
        )

    def __init__(
        self,
        model_id: str,
        base_url: str,
        api_key: str | None = None,
        timeout: int = _DEFAULT_TIMEOUT,
        temperature: float = _DEFAULT_TEMPERATURE,
        max_tokens: int | None = None,
        format_type: core_types.FormatType | None = None,
        constraint: schema.Constraint = schema.Constraint(),
        **kwargs,
    ) -> None:
        """Initialize the OpenAI-compatible language model.

        Args:
            model_id: The model identifier.
            base_url: Base URL of the API (e.g., "https://api.deepseek.com/v1").
            api_key: API key for authentication.
            timeout: Request timeout in seconds.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            format_type: Output format (JSON or YAML).
            constraint: Schema constraints.
            **kwargs: Additional parameters.
        """
        # Normalize base_url
        self._base_url = base_url.rstrip('/')
        if not self._base_url.endswith('/chat/completions'):
            self._base_url = f"{self._base_url}/chat/completions"

        self._model = model_id
        self._api_key = api_key
        self._timeout = timeout
        self._temperature = temperature
        self._max_tokens = max_tokens
        self.format_type = format_type or core_types.FormatType.JSON

        # Store additional kwargs
        self._extra_kwargs = kwargs

        super().__init__(constraint=constraint)

    @classmethod
    def get_schema_class(cls) -> type[schema.BaseSchema] | None:
        """Return the schema class for JSON output support.

        Returns:
            The FormatModeSchema class for JSON mode support.
        """
        return schema.FormatModeSchema

    def infer(
        self, batch_prompts: Sequence[str], **kwargs
    ) -> Iterator[Sequence[core_types.ScoredOutput]]:
        """Run inference on prompts via OpenAI-compatible API.

        Args:
            batch_prompts: A list of string prompts.
            **kwargs: Additional generation parameters.

        Yields:
            Lists of ScoredOutputs.
        """
        # Merge runtime kwargs with stored kwargs
        combined_kwargs = self.merge_kwargs(kwargs)

        for prompt in batch_prompts:
            try:
                response = self._api_request(
                    prompt=prompt,
                    **combined_kwargs,
                )
                yield [core_types.ScoredOutput(score=1.0, output=response)]
            except exceptions.InferenceRuntimeError:
                raise
            except Exception as e:
                raise exceptions.InferenceRuntimeError(
                    f'OpenAI-compatible API error: {str(e)}',
                    original=e,
                    provider=self._model,
                ) from e

    def _api_request(
        self,
        prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs,
    ) -> str:
        """Send request to OpenAI-compatible API.

        Args:
            prompt: The prompt to send.
            temperature: Sampling temperature override.
            max_tokens: Max tokens override.
            **kwargs: Additional parameters.

        Returns:
            The generated text response.

        Raises:
            InferenceRuntimeError: If the request fails.
        """
        # Prepare request
        temperature = temperature if temperature is not None else self._temperature
        max_tokens = max_tokens if max_tokens is not None else self._max_tokens

        # Build messages
        messages = [{"role": "user", "content": prompt}]

        # Build request payload
        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
        }

        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        # Note: NOT using response_format for JSON as it may not be supported
        # The model will return JSON in markdown code blocks which langextract handles

        # Merge additional kwargs
        for key, value in kwargs.items():
            if value is None:
                continue
            if key not in payload:
                payload[key] = value

        # Prepare headers
        headers = {
            "Content-Type": "application/json",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            logger.info(f"[API Request] Model: {self._model}, Prompt length: {len(prompt)} chars")
            response = requests.post(
                self._base_url,
                headers=headers,
                json=payload,
                timeout=self._timeout,
            )
            response.raise_for_status()

            data = response.json()

            # Extract content from response
            if "choices" in data and len(data["choices"]) > 0:
                content = data["choices"][0]["message"]["content"]
                logger.info(f"[API Response] Status: {response.status_code}, Content length: {len(content)} chars")
                logger.debug(f"[API Response] Content preview: {content[:200]}...")
                return content
            else:
                raise exceptions.InferenceRuntimeError(
                    f"Unexpected response format: {data}"
                )

        except requests.exceptions.Timeout as e:
            raise exceptions.InferenceRuntimeError(
                f"Request timed out after {self._timeout}s",
                original=e,
                provider=self._model,
            ) from e
        except requests.exceptions.HTTPError as e:
            error_detail = str(e)
            try:
                error_data = e.response.json()
                if "error" in error_data:
                    error_detail = error_data["error"].get("message", str(e))
            except Exception:
                pass
            raise exceptions.InferenceRuntimeError(
                f"HTTP error: {error_detail}",
                original=e,
                provider=self._model,
            ) from e
        except requests.exceptions.RequestException as e:
            raise exceptions.InferenceRuntimeError(
                f"Request failed: {str(e)}",
                original=e,
                provider=self._model,
            ) from e


# Pre-configured instances for common providers

def create_deepseek_provider(
    model_id: str = "deepseek-chat",
    api_key: str | None = None,
    **kwargs,
) -> OpenAICompatibleLanguageModel:
    """Create a DeepSeek provider instance.

    Args:
        model_id: Model ID (default: "deepseek-chat").
        api_key: DeepSeek API key.
        **kwargs: Additional parameters.

    Returns:
        Configured provider instance.
    """
    return OpenAICompatibleLanguageModel(
        model_id=model_id,
        base_url="https://api.deepseek.com/v1",
        api_key=api_key,
        **kwargs,
    )


def create_kimi_provider(
    model_id: str = "moonshot-v1-8k",
    api_key: str | None = None,
    **kwargs,
) -> OpenAICompatibleLanguageModel:
    """Create a Kimi (Moonshot) provider instance.

    Args:
        model_id: Model ID (default: "moonshot-v1-8k").
        api_key: Moonshot API key.
        **kwargs: Additional parameters.

    Returns:
        Configured provider instance.
    """
    return OpenAICompatibleLanguageModel(
        model_id=model_id,
        base_url="https://api.moonshot.cn/v1",
        api_key=api_key,
        **kwargs,
    )


def create_qwen_provider(
    model_id: str = "qwen-plus",
    api_key: str | None = None,
    **kwargs,
) -> OpenAICompatibleLanguageModel:
    """Create a Qwen (Alibaba) provider instance.

    Args:
        model_id: Model ID (default: "qwen-plus").
        api_key: DashScope API key.
        **kwargs: Additional parameters.

    Returns:
        Configured provider instance.
    """
    return OpenAICompatibleLanguageModel(
        model_id=model_id,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=api_key,
        **kwargs,
    )


def create_default_provider(
    model_id: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    **kwargs,
) -> OpenAICompatibleLanguageModel:
    """Create a provider with default configuration from environment variables.

    This is the recommended way to create a provider for this project.
    Uses the following defaults (can be overridden via environment variables):
        - API Key: OPENAI_API_KEY (or fallback key)
        - Base URL: OPENAI_BASE_URL (or http://llm.xk-devops.com)
        - Model: ANALYSIS_LLM_MODEL (or claude-sonnet-4-5-thinking)

    Args:
        model_id: Model ID override (uses ANALYSIS_LLM_MODEL if not specified).
        api_key: API key override (uses OPENAI_API_KEY if not specified).
        base_url: Base URL override (uses OPENAI_BASE_URL if not specified).
        **kwargs: Additional parameters.

    Returns:
        Configured provider instance.

    Example:
        >>> provider = create_default_provider()
        >>> # Or with overrides
        >>> provider = create_default_provider(
        ...     model_id="claude-opus-4-5-20251101",
        ...     temperature=0.2
        ... )
    """
    return OpenAICompatibleLanguageModel(
        model_id=model_id or _DEFAULT_MODEL,
        base_url=base_url or _DEFAULT_BASE_URL,
        api_key=api_key or _DEFAULT_API_KEY,
        **kwargs,
    )
