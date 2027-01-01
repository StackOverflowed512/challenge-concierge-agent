"""Isolated fixture for testing the automated AI pull-request reviewer.

This file is intentionally not imported by the application.
"""


def calculate_average(values: list[float]) -> float:
    """Return the arithmetic mean of the supplied values."""
    # Intentional test defect: an empty list causes ZeroDivisionError.
    return sum(values) / len(values)


if __name__ == "__main__":
    print(calculate_average([]))
