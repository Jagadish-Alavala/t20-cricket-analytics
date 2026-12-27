"""Create and verify a playable sequence for a standard 20-over innings."""
from functools import lru_cache


def default_plan(names, phases, capacities, score):
    """Fill overs in order, favouring strong phase fit and preserving future options."""
    used = {b: 0 for b in names}
    plan = {b: dict.fromkeys(phases, 0) for b in names}
    last = None
    left = sum(capacities.values())
    for phase in phases:
        for _ in range(capacities[phase]):
            def feasible(candidate):
                if candidate == last or used[candidate] >= 4:
                    return False
                # After the proposed over, at most every other slot is available.
                slots = left - 1
                capacity = sum(min(4 - used[b] - int(b == candidate),
                                   (slots + int(b != candidate)) // 2) for b in names)
                return capacity >= slots

            options = [b for b in names if feasible(b)]
            if not options:
                raise ValueError("Insufficient available overs")
            last = max(options, key=lambda b: score(b, phase) - 0.15 * plan[b][phase])
            plan[last][phase] += 1
            used[last] += 1
            left -= 1
    return plan


def sequence(plan, phases, capacities):
    """Find a feasible sequence for fixed counts, including across phase boundaries."""
    names = tuple(plan)
    counts = [tuple(plan[b][p] for b in names) for p in phases]
    if any(sum(row) != capacities[p] for row, p in zip(counts, phases)):
        return None
    if any(sum(plan[b].values()) > 4 for b in names):
        return None
    if any(int(n) != n or n < 0 for row in counts for n in row):
        return None

    @lru_cache(None)
    def fill(j, previous, remaining):
        if not any(remaining):
            return () if j + 1 == len(counts) else fill(j + 1, previous, counts[j + 1])
        for i, n in enumerate(remaining):
            if n and i != previous:
                new = remaining[:i] + (n - 1,) + remaining[i + 1:]
                tail = fill(j, i, new)
                if tail is not None:
                    return (names[i],) + tail
        return None
    return fill(0, -1, counts[0])
