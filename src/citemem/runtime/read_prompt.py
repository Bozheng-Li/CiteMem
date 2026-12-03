"""Shared wire layout for every model-visible read observation."""


def context_first(context, question, question_date):
    return f"{context}\n\nQuestion_Date: {question_date}\nQuestion: {question}"


def question_anchor_hashes(messages):
    """Fingerprints of terminal date/question pairs, even with multiline questions or evidence."""
    from .checkpoint_io import digest

    if not messages or messages[-1]["role"] != "user":
        return []
    text = messages[-1]["content"]
    marker = "\n\nQuestion_Date: "
    start = text.rfind(marker)
    # A quoted question may itself contain the delimiter. Every suffix is checked against the public input.
    hashes = []
    while start >= 0:
        hashes.append(digest(text[start:]))
        start = text.rfind(marker, 0, start)
    return hashes
