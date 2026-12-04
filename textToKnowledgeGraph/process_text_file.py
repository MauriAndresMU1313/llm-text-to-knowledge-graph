import os
import re
# import json
from markitdown import MarkItDown
from langchain_core.messages import SystemMessage, HumanMessage
from .llm_backend import get_chat_model


def clean_paragraph(text: str) -> str:
    """
    Cleans text by removing unnecessary newlines while preserving sentence structure.
    """
    text = re.sub(r"\n+", " ", text)  # Replace multiple newlines with a space
    return text.strip()  # Remove leading/trailing spaces


def process_text_with_llm(text: str, api_key: str = None, model="gpt-4o") -> dict:
    """
    Uses the configured backend (Ollama/Anthropic/OpenAI) to remove unwanted sections
    and split text into structured paragraphs.
    """
    chat = get_chat_model(api_key=api_key, model=model)

    prompt = (
        "You are an AI assistant that processes scientific papers. "
        "Your task is to remove unwanted sections such as 'References', 'Appendix', 'Acknowledgments', "
        " 'Author's list', 'Keywords', while ensuring that all other scientific content is preserved. "
        "Do NOT remove the 'Abstract' section, but do NOT include the word 'Abstract' in the output. "
        "For all section headings (e.g., 'Introduction', 'Methods', 'Results'), remove the heading itself and only "
        " return the content below it.\n\n "
        "For example, if the input is:\n"
        "'Introduction\\n\\nThis study examines...'\n"
        "Your output should be:\n"
        "'This study examines...'\n\n"
        "Each paragraph should be clearly separated by a **double newline (`\\n\\n`)**.\n\n"
        "Do NOT return JSON output. Instead, return paragraphs as plain text with double newlines (`\\n\\n`) "
        "between them.\n\n"
        "Example Output:\n"
        "This study explores...\n\n"
        "The research investigates...\n\n"
        "We used...\n\n"
        "Now, process the following text:\n\n"
        "Input Text:\n" + text
    )

    response = chat.invoke([
        SystemMessage(content="You are an AI that processes text."),
        HumanMessage(content=prompt),
    ])

    output_text = response.content.strip()

    paragraphs = output_text.split("\n\n")  # Split at double newlines
    structured_data = {str(i + 1): {"text": clean_paragraph(para)} for i, para in enumerate(paragraphs) if para.strip()}

    return structured_data


def process_paper(pdf_path: str = None, txt_path: str = None) -> str:
    """
    Extracts text from a scientific paper (PDF or TXT) using MarkItDown,
    then passes it to the configured backend for section removal and paragraph structuring.
    """
    if not pdf_path and not txt_path:
        raise ValueError("Either `pdf_path` or `txt_path` must be provided.")

    if pdf_path and txt_path:
        raise ValueError("Provide only one input: either `pdf_path` or `txt_path`, not both.")

    # Validate the file
    file_path = pdf_path or txt_path
    if not os.path.exists(file_path):
        raise ValueError(f"File '{file_path}' does not exist.")

    file_extension = os.path.splitext(file_path)[1].lower()
    if file_extension not in [".pdf", ".txt"]:
        raise ValueError("Unsupported file format. Only .txt and .pdf are allowed.")

    # Extract text using MarkItDown
    md = MarkItDown()
    result = md.convert(file_path)
    extracted_text = result.text_content

    structured_paragraphs = process_text_with_llm(extracted_text)
    return structured_paragraphs
