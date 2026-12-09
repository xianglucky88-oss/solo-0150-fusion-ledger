import argparse
import json
from . import scenarios

WORKFLOWS = {
    "predict": scenarios.predict,
    "assimilate": scenarios.assimilate,
    "coincident": scenarios.coincident,
    "gate": scenarios.gate,
    "late": scenarios.late,
    "rollback": scenarios.rollback,
    "smooth": scenarios.smooth,
    "forecast": scenarios.forecast,
    "score": scenarios.score,
    "reconcile": scenarios.reconcile,
    "handover": scenarios.handover,
    "scheduled": scenarios.scheduled,
    "segmented": scenarios.segmented,
}


def main():
    parser = argparse.ArgumentParser(description="Run a production API example")
    parser.add_argument("workflow", nargs="?", choices=WORKFLOWS)
    name = parser.parse_args().workflow
    if name is None:
        result = {key: example() for key, example in WORKFLOWS.items()}
    else:
        result = WORKFLOWS[name]()
    print(json.dumps(result, sort_keys=True, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
