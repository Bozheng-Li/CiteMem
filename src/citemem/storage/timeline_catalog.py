import re
from citemem.schemas import CatalogLine, ToolError


class SessionTimelineCatalog:
    def __init__(self, tokenizer, enabled_at_query=True):
        self.tokenizer = tokenizer
        self.enabled_at_query = enabled_at_query
        self.lines = []

    def upsert(self, line):
        for idx, existing in enumerate(self.lines):
            if existing.session_id == line.session_id:
                if line.topic_tag or line.key_entities or not (existing.topic_tag or existing.key_entities):
                    self.lines[idx] = line
                    return line
                return existing
        self.lines.append(line)
        return line

    def commit_line(
        self,
        session_index,
        session_id,
        session_date,
        topic_tag,
        key_entities,
        tokenizer,
        max_line_tokens=32,
    ):
        tag = topic_tag.strip()
        # Preserve the raw timestamp structurally. Use its date in a compact display header.
        day = re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", session_date)
        date = day[0] if day else session_date
        head = f"[{session_id} | {date}]"
        if tokenizer.count(head) > max_line_tokens:
            head = f"[{session_id} {date}]"
        if tokenizer.count(head) > max_line_tokens:
            head = f"[{session_id}]"
        text = (
            head
            + " "
            + tag
            + (" (" + ", ".join(key_entities) + ")" if key_entities else "")
        ).rstrip()
        n = tokenizer.count(text)
        if n > max_line_tokens:
            raise ToolError(
                "CATALOG_OVERFLOW",
                f"catalog line has {n} tokens (limit {max_line_tokens}); keep topic_tag to 1-2 words and pass AT MOST 2 short items in key_entities (currently {len(key_entities)} items)",
            )
        line = CatalogLine(
            session_index, session_id, session_date, tag, tuple(key_entities), text, n
        )
        return self.upsert(line)

    def render_for_query(self, max_total_tokens=1024):
        if not self.enabled_at_query or not self.lines:
            return ""
        lines = [
            x.rendered_line
            for x in sorted(self.lines, key=lambda item: item.session_index)
        ]
        full = "\n".join(lines)
        if self.tokenizer.count(full) <= max_total_tokens:
            return full
        note = "[Some sessions folded. Use Search_index.]"
        n = len(lines)

        def pick(count):
            if count == 1:
                idxs = [n - 1]
            else:
                idxs = [round(i * (n - 1) / (count - 1)) for i in range(count)]
                idxs = list(dict.fromkeys(idxs))
            return "\n".join([lines[i] for i in idxs] + [note])

        lo, hi, best = 1, n - 1, ""
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = pick(mid)
            if self.tokenizer.count(cand) <= max_total_tokens:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        return best
