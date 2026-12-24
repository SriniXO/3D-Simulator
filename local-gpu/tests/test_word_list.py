# Run: python local-gpu/tests/test_word_list.py   (no GPU, no model; needs Pillow)
"""The AI's lines become a short, clean list of new search words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from word_list import MOST, PER_PART, tidy

KNOWN = {"chair", "sofa", "bag", "cushion", "television", "bottle", "wall calendar", "cloth", "rolled paper"}


def main():
    got = tidy(["Chair, plastic chair, a backpack, Scale, tiled floor, wall outlet, charger cable",
                "TV, lotion bottle, couch, calendar, towel, power strip, scales.", "rolled paper, person, , 12"], KNOWN)
    runaway = tidy([", ".join(f"thing{chr(97 + i)}" for i in range(26))], KNOWN)
    many = tidy([", ".join(f"{chr(97 + j)}{chr(97 + i)}x" for i in range(PER_PART)) for j in range(8)], KNOWN)
    checks = [("known things in other words are left out", not {"plastic chair", "backpack", "tv", "couch", "lotion bottle", "calendar"} & set(got)),
              ("parts of the room and people are left out", not {"tiled floor", "wall outlet", "person", "charger cable"} & set(got)),
              ("new things stay", {"scale", "towel", "power strip"} <= set(got)),
              ("a towel is cloth, an unknown word keeps its name", got.get("towel") == "soft" and got.get("power strip") == "power strip"),
              ("a line that never ends is cut", len(runaway) <= PER_PART), ("not too many words", len(many) == MOST)]
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    print(got)
    return all(ok for _n, ok in checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
