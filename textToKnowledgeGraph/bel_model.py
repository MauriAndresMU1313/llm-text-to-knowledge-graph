import warnings
from typing import List
from pydantic import BaseModel, Field
from .llm_backend import get_chat_model
warnings.filterwarnings("ignore")


# Updated model schema for BEL extraction
class BELInteraction(BaseModel):
    """BEL interaction extracted from the sentence."""
    bel_statement: str = Field(..., description="A BEL formatted statement representing an interaction.")
    evidence: str = Field(
        default="",   # optional: a truncated/omitted evidence no longer fails validation
        description="The exact sentence from which the interacting subject and object is taken from"
    )


class BELInteractions(BaseModel):
    """BEL interaction collection for a sentence."""
    interactions: List[BELInteraction]


# Provider-agnostic BEL extraction model (Ollama / Anthropic / OpenAI via llm_backend).
# `with_structured_output` replaces the legacy OpenAI function-calling binding and works
# across providers (the model must support tool-calling, e.g. gpt-oss, llama3.1, qwen2.5).
def get_bel_extraction_model(api_key=None, model="gpt-4o-mini"):
    """Return a chat model that yields a BELInteractions object."""
    chat = get_chat_model(api_key=api_key, model=model)
    return chat.with_structured_output(BELInteractions)
