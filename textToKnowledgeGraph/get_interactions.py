import warnings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from .bel_model import get_bel_extraction_model
from importlib.resources import files
warnings.filterwarnings("ignore")


def get_prompt(identifier, filepath):
    # Determine the directory of the package
    content = files("textToKnowledgeGraph").joinpath(filepath).read_text(encoding="utf-8")

    # Check for BOM and remove it
    if content.startswith("﻿"):
        content = content.lstrip("﻿")

    # split into lines (no .decode needed)
    lines = content.splitlines()
    prompt = []
    capture = False
    for line in lines:
        if line.strip().startswith('#') and identifier in line:
            capture = True
            continue
        if capture:
            if line.strip().startswith('#') and len(prompt) > 0:
                break
            prompt.append(line)
    return ''.join(prompt)


def load_prompt(prompt_file="prompt_file_v7.txt",
                prompt_identifier="general prompt") -> str:
    """Return just the system‑prompt text (one string)."""
    return get_prompt(prompt_identifier, prompt_file)


def build_bel_extraction_chain(prompt_text: str, api_key: str = None, model: str = "gpt-4o-mini"):
    """
    Creates and returns a BEL (Biological Expression Language) extraction processing chain.

    The chain runs the annotated text through a provider-agnostic structured-output model
    and returns the list of extracted interactions (each a dict with bel_statement/evidence).
    """
    ann_prompt = ChatPromptTemplate.from_messages([
        ("system", prompt_text),
        ("human", "{text} | Annotations: {annotations}")
    ])

    bel_extraction_model = get_bel_extraction_model(api_key, model)
    if bel_extraction_model is None:
        raise ValueError("BEL extraction model could not be loaded. Please check your model/backend configuration.")
    else:
        print("BEL extraction model loaded successfully.")

    # with_structured_output returns a BELInteractions object; expose its .interactions
    # as a list of dicts, matching what the old JsonKeyOutputFunctionsParser produced.
    return ann_prompt | bel_extraction_model | RunnableLambda(
        lambda r: [i.model_dump() for i in r.interactions] if r else []
    )
