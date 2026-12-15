"""Select complete, distinct instruction/answer pairs on either side of raw length."""
import math


def select_brackets(lengths, raw_length, tolerance=0.1):
    """Return closest strictly lower/higher subsets, or None if either is absent.

    Exact subset sum via integer bitsets; each pair can be used at most once.
    Input order breaks ties deterministically. The two subsets may overlap but
    need not be nested. Lengths include the fixed rendering and EOS.
    """
    if not 0 < tolerance < 1 or raw_length <= 0 or any(n <= 0 for n in lengths):
        raise ValueError("Require positive token lengths and 0 < tolerance < 1")
    minimum = max(1, math.ceil(raw_length * (1 - tolerance)))
    maximum = min(sum(lengths), math.floor(raw_length * (1 + tolerance)))
    if maximum <= raw_length:
        return None
    reachable = 1  # Empty subset.
    history = []
    mask = (1 << (maximum + 1)) - 1
    for length in lengths:
        history.append(reachable)
        if length <= maximum:
            reachable |= (reachable << length) & mask
    lower = (reachable & ((1 << raw_length) - 1)).bit_length() - 1
    above = reachable >> (raw_length + 1)
    if lower < minimum or not above:
        return None
    higher = raw_length + 1 + (above & -above).bit_length() - 1

    def reconstruct(total):
        selected = []
        for index in range(len(lengths) - 1, -1, -1):
            if not (history[index] >> total) & 1:
                selected.append(index)
                total -= lengths[index]
        assert total == 0
        return list(reversed(selected))

    return {"sft_low": reconstruct(lower), "sft_high": reconstruct(higher)}
