"""The other side of --llm handoff: for whoever plays the model.

    python -m exception_agent.handoff next <folder>          # waits for the next open request, prints it
    python -m exception_agent.handoff answer <folder> <n>    # reads the answer JSON from stdin

`next` prints the turn's text, then the pictures (label and path) to look at, in order. It prints
FINISHED when the run is over. The rules of the task are in <folder>/system.md.
"""
import json
import sys
import time
from pathlib import Path


def open_request(folder: Path) -> dict | None:
    for path in sorted(folder.glob("request_*.json")):
        request = json.loads(path.read_text())
        if not Path(request["answer_file"]).exists():
            return request
    return None


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] not in ("next", "answer"):
        print(__doc__)
        return 2
    folder = Path(argv[1])
    if argv[0] == "answer":
        text = sys.stdin.read().strip()
        json.loads(text)                                    # the answer must at least be JSON
        part = folder / f"answer_{int(argv[2]):03d}.part"
        part.write_text(text)
        part.replace(folder / f"answer_{int(argv[2]):03d}.json")
        print(f"answer {int(argv[2])} handed over")
        return 0
    waited, limit = 0.0, float(argv[2]) if len(argv) > 2 else 900.0
    while waited <= limit:
        request = open_request(folder)
        if request:
            print(f"REQUEST {request['n']} (building {request['building_id']})\n")
            print(request["user"])
            print("\nPICTURES, in this order (look at every one before answering):")
            for label, path in request["images"]:
                print(f"- {label} {path}")
            print(f"\nAnswer: one JSON object on stdin of: python -m exception_agent.handoff answer {folder} {request['n']}")
            return 0
        if (folder / "finished").exists():
            print("FINISHED")
            return 0
        time.sleep(1.0)
        waited += 1.0
    print("WAITING: no request yet; run this command again")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
