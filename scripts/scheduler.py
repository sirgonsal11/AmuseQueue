"""Local stand-in for EventBridge: call the collector every 5 minutes.

Runs inside the scheduler container, using only the standard library.
"""

import json
import time
import urllib.request

URL = "http://collector:8080/2015-03-31/functions/function/invocations"
INTERVAL_SECONDS = 300


def invoke() -> str:
    request = urllib.request.Request(URL, data=b"{}", method="POST")
    with urllib.request.urlopen(request, timeout=240) as response:
        return response.read().decode()


def main() -> None:
    time.sleep(5)  # give the collector a moment to start
    next_run = time.monotonic()
    while True:
        try:
            result = invoke()
            # The emulator answers 200 even when the function raised an error.
            failed = "errorMessage" in json.loads(result)
            print("FAILED" if failed else "OK", result, flush=True)
        except (OSError, ValueError) as error:
            print("FAILED", error, flush=True)
        # Count from the last planned time, so the schedule does not drift.
        next_run = max(next_run + INTERVAL_SECONDS, time.monotonic())
        time.sleep(next_run - time.monotonic())


if __name__ == "__main__":
    main()
