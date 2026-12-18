#!/usr/bin/env python3
"""Rebuild all generated examples in memory and check them against this checkout."""
import json
from pathlib import Path

import make_locomotion
import make_parametric_toys
import make_tentacles


def main():
    examples = Path(__file__).resolve().parents[1]
    changes = []
    names = set()
    for module in (make_locomotion, make_parametric_toys, make_tentacles):
        for name, generate in module.SCENES.items():
            if name in names:
                raise ValueError(f"Duplicate generator for {name}")
            names.add(name)
            path = examples / (name + ".json")
            actual = json.dumps(generate(), indent=1) + "\n"
            if not path.is_file() or actual != path.read_text(encoding="utf-8"):
                changes.append(f"{module.__name__} produced a different {path.name}")
    if changes:
        raise SystemExit("\n".join(changes))
    print(f"All {len(names)} generated examples match the checked-in files.")


if __name__ == "__main__":
    main()
