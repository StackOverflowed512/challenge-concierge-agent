"""Intentionally flawed example used to smoke-test the AI PR reviewer.

This module is isolated from the Challenge Concierge application and is not
imported by production code.
"""


def calculate_average(values: list[float]) -> float:
    """Return the average of a list of values."""
    total = sum(values)
    return total / len(values)
