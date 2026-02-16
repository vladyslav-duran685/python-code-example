import re
from rapidfuzz import fuzz, process

def parse_name_from_filename(filename: str) -> str | None:
    # Example: "John_Smith_Essay.docx" -> "John Smith"
    name = re.sub(r"\.[^.]+$", "", filename)  # strip extension
    name = re.sub(r"[_-]+", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name or None

def best_match(query: str, candidates: list[str]) -> tuple[str | None, int]:
    if not query or not candidates:
        return None, 0
    match = process.extractOne(query, candidates, scorer=fuzz.token_sort_ratio)
    if not match:
        return None, 0
    best, score, _ = match
    return best, int(score)
