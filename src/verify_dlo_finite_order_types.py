from fractions import Fraction

def candidate_values(env: dict[str, Fraction]) -> list[Fraction]:
    """Represent every point/interval order type relative to the current environment."""

    values = sorted(set(env.values()))
    if not values:
        return [Fraction(0)]
    candidates = [values[0] - 1]
    for index, value in enumerate(values):
        candidates.append(value)
        if index + 1 < len(values):
            candidates.append((value + values[index + 1]) / 2)
    candidates.append(values[-1] + 1)
    return candidates
