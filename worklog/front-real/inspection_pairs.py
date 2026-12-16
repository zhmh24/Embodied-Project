"""Pair inspection trials with the same checks as release trials."""
from release_pairs import compare

if __name__ == "__main__":
    compare("oldref","greenref",8600,"inspection-pairs.csv")
