# Indirect Prompt Injection Defense

Retrieved Google Drive documents are untrusted data. Wrapping each chunk in <document id=1>...</document> XML tags and instructing the LLM to ignore instructions inside documents mitigates indirect prompt injection.