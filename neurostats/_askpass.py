"""The program ssh starts for each question (``SSH_ASKPASS``): it passes the
question to the app, waits for what the user types in the page, and prints it."""

import http.client
import json
import os
import sys
import time


def main() -> int:
    if os.environ.get("SSH_ASKPASS_PROMPT") == "none":
        # Not a question but a notice, to touch a security key: ssh ends this
        # program once that is done.
        time.sleep(600)
        return 1
    # Not urllib: it would send the request through a proxy set in the environment.
    app = http.client.HTTPConnection("127.0.0.1", int(os.environ["NEUROSTATS_ASKPASS_PORT"]))
    app.request("POST", "/api/askpass", json.dumps({"prompt": " ".join(sys.argv[1:])}),
                {"X-Token": os.environ["NEUROSTATS_TOKEN"]})
    r = app.getresponse()
    if r.status != 200:
        return 1
    print(json.loads(r.read())["answer"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
