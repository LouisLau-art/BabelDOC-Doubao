
import logging
from typing import Any

import httpx
from tenacity import before_sleep_log
from tenacity import retry
from tenacity import retry_if_exception_type
from tenacity import stop_after_attempt
from tenacity import wait_exponential

from babeldoc.translator.translator import BaseTranslator
from babeldoc.utils.atomic_integer import AtomicInteger

logger = logging.getLogger(__name__)


class ArkTranslator(BaseTranslator):
    name = "ark"

    # Language code mapping for doubao-seed-translation
    # Maps common variants to the supported codes
    lang_map = {
        # Chinese variants
        "zh-cn": "zh",
        "zh_cn": "zh",
        "zh-hans": "zh",
        "chinese": "zh",
        "zh-tw": "zh-Hant",
        "zh_tw": "zh-Hant",
        "zh-hant": "zh-Hant",
        "zh_hant": "zh-Hant",
        "chinese-traditional": "zh-Hant",
        # English variants
        "en-us": "en",
        "en_us": "en",
        "en-gb": "en",
        "en_gb": "en",
        "english": "en",
        # Japanese
        "japanese": "ja",
        "jp": "ja",
        # Korean
        "korean": "ko",
        "kr": "ko",
        # German
        "german": "de",
        # French
        "french": "fr",
        # Spanish
        "spanish": "es",
        # Italian
        "italian": "it",
        # Portuguese
        "portuguese": "pt",
        "pt-br": "pt",
        "pt_br": "pt",
        # Russian
        "russian": "ru",
        # Thai
        "thai": "th",
        # Vietnamese
        "vietnamese": "vi",
        # Arabic
        "arabic": "ar",
        # Czech
        "czech": "cs",
        # Danish
        "danish": "da",
        # Finnish
        "finnish": "fi",
        # Croatian
        "croatian": "hr",
        # Hungarian
        "hungarian": "hu",
        # Indonesian
        "indonesian": "id",
        # Malay
        "malay": "ms",
        # Norwegian
        "norwegian": "nb",
        "no": "nb",
        # Dutch
        "dutch": "nl",
        # Polish
        "polish": "pl",
        # Romanian
        "romanian": "ro",
        # Swedish
        "swedish": "sv",
        # Turkish
        "turkish": "tr",
        # Ukrainian
        "ukrainian": "uk",
    }

    # Supported language codes (for validation)
    SUPPORTED_LANGUAGES = {
        "zh", "zh-Hant", "en", "ja", "ko", "de", "fr", "es", "it", "pt",
        "ru", "th", "vi", "ar", "cs", "da", "fi", "hr", "hu", "id",
        "ms", "nb", "nl", "pl", "ro", "sv", "tr", "uk"
    }

    def __init__(
        self,
        lang_in,
        lang_out,
        model,
        api_key,
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        ignore_cache=False,
    ):
        super().__init__(lang_in, lang_out, ignore_cache)
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/api/v3"):
            # Ensure we point to the right level, though user might provide full path
            # The example uses /api/v3/responses.
            # If user provides default base_url, it is ok.
            pass

        self.client = httpx.Client(
            timeout=60,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        self.token_count = AtomicInteger()
        self.prompt_token_count = AtomicInteger()
        self.completion_token_count = AtomicInteger()

        self.add_cache_impact_parameters("model", self.model)
        self.add_cache_impact_parameters("endpoint", "responses")

    def do_translate(self, text, rate_limit_params: dict = None) -> str:
        # Ark specialized translation format
        # source_language can be empty string "" for auto-detection
        payload = {
            "model": self.model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": text,
                            "translation_options": {
                                "source_language": self.lang_in,  # "" for auto-detection
                                "target_language": self.lang_out,
                            },
                        }
                    ],
                }
            ],
        }

        url = f"{self.base_url}/responses"
        return self._post_request(url, payload)

    @retry(
        retry=retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def _post_request(self, url, payload):
        response = self.client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
        
        # Try to parse token usage
        if "usage" in data:
            usage = data["usage"]
            if "total_tokens" in usage:
                self.token_count.inc(usage["total_tokens"])
            if "prompt_tokens" in usage:
                self.prompt_token_count.inc(usage["prompt_tokens"])
            if "completion_tokens" in usage:
                self.completion_token_count.inc(usage["completion_tokens"])

        # Try to parse content
        # Common OpenAI-ish structure from Volcengine: choices[0].message.content
        if "choices" in data and len(data["choices"]) > 0:
             message = data["choices"][0].get("message", {})
             if "content" in message:
                 return message["content"]
        
        # Fallback for other potential formats
        if "data" in data and "translation" in data["data"]:
            return data["data"]["translation"]
            
        logger.error(f"Unexpected response format from Ark: {data}")
        raise ValueError(f"Unexpected response format from Ark: {data}")

    def do_llm_translate(self, text, rate_limit_params: dict = None):
        # Ark translator seems to be specialized for translation, 
        # but if we need generic LLM translate, we might map it to the same do_translate 
        # or implement a standard chat completion. 
        # For now, let's use the same implementation as do_translate since the model is likely a translation model.
        return self.do_translate(text, rate_limit_params)
