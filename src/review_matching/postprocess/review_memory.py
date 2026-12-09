"""Review TF-IDF bags and vectors used by the sibling-review evidence features."""

from collections import Counter
import re

import numpy as np
import scipy.sparse as sp


def review_bags(rows, pattern):
    """Lowercased token counts of each query's five reviews joined by spaces."""
    token = re.compile(pattern)
    return [Counter(token.findall(" ".join(review["text"] for review in row["reviews"]).lower()))
            for row in rows]


def tfidf_vocabulary(bags, min_df, max_df_fraction):
    """Fit the fit_tfidf vocabulary {word: column} and IDF weights [V] on [N] bags."""
    doc_freq = Counter()
    for bag in bags:
        doc_freq.update(bag.keys())
    words = sorted(w for w, c in doc_freq.items() if min_df <= c <= max_df_fraction * len(bags))
    idf = np.log((len(bags) + 1) / (np.asarray([doc_freq[w] for w in words], dtype=np.float64) + 1)) + 1
    return {word: j for j, word in enumerate(words)}, idf


def tfidf_rows(bags, vocab, idf):
    """Bags -> L2-normalized CSR [N, V] under a fitted vocabulary. Unknown words are dropped."""
    rows, cols, values = [], [], []
    for r, bag in enumerate(bags):
        for word, count in bag.items():
            j = vocab.get(word)
            if j is not None:
                rows.append(r)
                cols.append(j)
                values.append((1.0 + np.log(count)) * idf[j])
    matrix = sp.csr_matrix((np.asarray(values, dtype=np.float64), (rows, cols)), shape=(len(bags), len(vocab)))
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms).dot(matrix).tocsr()
