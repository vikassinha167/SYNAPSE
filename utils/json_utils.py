import json
import re

def safe_json_loads(text: str, fallback: dict):
    """
    Extracts first valid JSON object from text.
    Falls back safely if parsing fails.
    """
    if not text:
        return fallback

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting JSON block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return fallback
