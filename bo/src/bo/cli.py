"""
CLI entry point for BO Python.

Usage:
    uv run bo examples/coldplasma/parameters.toml
"""

import sys
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="BO: Plasma waves and instabilities analysis tool"
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="examples/coldplasma/parameters.toml",
        help="Path to TOML configuration file",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: config file not found: {config_path}")
        sys.exit(1)

    from bo.simulation import run_simulation

    run_simulation(str(config_path))


if __name__ == "__main__":
    main()
