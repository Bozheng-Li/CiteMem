import math
import re
from collections import Counter, defaultdict


# A match on an English article alone should not supply a second RRF vote.
# Keep negation, proper nouns, numerals and non-English terms intact.
_STOPWORDS = frozenset(
    "a an the is are was were be been am to of at in on for and or with by as it".split()
)


def terms(text):
    return [
        w
        for w in re.findall(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", text.casefold())
        if w not in _STOPWORDS
    ]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)
        self.lengths = []
        for i, text in enumerate(texts):
            counts = Counter(terms(text))
            self.lengths.append(sum(counts.values()))
            for term, n in counts.items():
                self.postings[term].append((i, n))
        self.avg = sum(self.lengths) / max(1, len(self.lengths)) or 1

    def scores(self, query):
        scores = defaultdict(float)
        for term in sorted(set(terms(query))):
            hits = self.postings.get(term, ())
            idf = math.log1p((len(self.lengths) - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, n in hits:
                norm = 1 - self.b + self.b * self.lengths[i] / self.avg
                scores[i] += idf * n * (self.k1 + 1) / (n + self.k1 * norm)
        return scores
