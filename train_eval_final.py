"""Compatibility entry point for the chronological evaluation protocol."""
from run_protocol import ORDER, main


def run_final_experiments():
    main(["hai2103"], ["dnn", "hybrid", "mamba", "itrans"])


if __name__ == "__main__":
    run_final_experiments()
