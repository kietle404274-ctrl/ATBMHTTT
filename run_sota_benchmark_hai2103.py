"""Compatibility entry point for the chronological evaluation protocol."""
from run_protocol import ORDER, main


def run_benchmark():
    main(["hai2103"], ORDER[:3] + ORDER[4:])


if __name__ == "__main__":
    run_benchmark()
