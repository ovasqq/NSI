import json
import sys
from pathlib import Path
from time import monotonic, sleep

run = Path(sys.argv[1])
deadline = monotonic() + 90 * 60
while monotonic() < deadline:
    try:
        result = json.loads((run / "results" / "results.json").read_text())
        trials = result["phases"]["end_to_end"]["gql"]["runs"]
        if trials == 200:
            print("Size 32 finished both timing passes.", flush=True)
            break
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        pass
    if "Traceback (most recent call last)" in (run / "run.log").read_text():
        print("Size 32 stopped with an error. Continuing with sizes 16 and 24.", flush=True)
        break
    sleep(10)
else:
    raise SystemExit("Size 32 did not finish within 90 minutes. Follow-up was not started.")
