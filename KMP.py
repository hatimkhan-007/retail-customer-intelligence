"""Knuth-Morris-Pratt substring search implementation."""

from collections.abc import Sequence


def compute_lps(pattern: Sequence[str]) -> list[int]:
    lps = [0] * len(pattern)

    length = 0
    i = 1

    while i < len(pattern):

        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1

        else:
            if length != 0:
                length = lps[length - 1]
            else:
                lps[i] = 0
                i += 1

    return lps


def kmp_search(text: Sequence[str], pattern: Sequence[str]) -> list[int]:
    """Return every start index where ``pattern`` occurs in ``text``.

    An empty pattern matches at every boundary. The function has no printing
    side effects.
    """
    if not pattern:
        return list(range(len(text) + 1))

    lps = compute_lps(pattern)
    i = 0
    j = 0
    matches = []

    while i < len(text):
        if text[i] == pattern[j]:
            i += 1
            j += 1

        if j == len(pattern):
            matches.append(i - j)
            j = lps[j - 1]
        elif i < len(text) and text[i] != pattern[j]:
            if j != 0:
                j = lps[j - 1]
            else:
                i += 1

    return matches


if __name__ == "__main__":
    sample_text = "ABABDABABCABAB"
    sample_pattern = "ABABCABAB"
    print(kmp_search(sample_text, sample_pattern))