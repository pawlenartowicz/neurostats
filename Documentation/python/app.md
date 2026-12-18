# The app

A page in the browser for brain-behaviour analysis: choose the data, run the analysis, look at the maps. It runs in your own Python, at full speed and with all its memory.

```bash
pip install neurostats
```

```python
import neurostats as ns
ns.app()
```

From a shell: `python -m neurostats`. The app prints a link and opens it. Ctrl+C ends it. The page ships with the package and works offline.

The app works in the folder it was started from: the script runs there, the file lists open there, and a file you choose below it goes into the code as a path relative to it. Start the app in your study folder and the exported script runs from that folder unchanged.

The link holds a random token. Whoever has the link can run Python code as you, so do not share it.

## The page

The analysis is one Python script in six parts. You see it as a script, as steps, or both. The steps write the code; you can edit it or write your own.

| Part | Makes |
|---|---|
| My code | your own functions and loaders |
| Brain data | `brain`, a `Volume` |
| Behaviour | `behavior`, a `Behavior` |
| Check data | a report of how the rows pair up |
| Analysis | `res`, a `Results` or `BcaResult` |
| Visualise | the maps in the viewer |

The three names `brain`, `behavior` and `res` are fixed. How a part makes its object does not matter: `brain = ns.Volume(my_array, my_masker)` works as well as the code the page writes. The value of the last line of a part is printed, as in a notebook.

- **Colours.** Green: in memory, made by the code shown. Yellow: in memory, but the code has changed since. Red: the last run failed. Grey: not in memory.
- **Running.** Running brain data or behaviour clears the results made from them. Running a part whose data have changed asks whether to load them again first. While brain data load or an analysis runs, a progress bar shows where the run was started: on the step's button, or in the cell's output when the cell's Run was clicked. Stop ends a run and keeps what the other parts made; a stopped or failed analysis keeps the result before it.
- **Libraries** adds imports to the top of the script. Packages must be installed in the Python that runs the app.
- **Export script** saves the script as one `.py` file. **Export results** saves the maps as NIfTI, the result file of `res.save()` and the printed summary.

The browser keeps the script of an open app, so a reload brings it back. A new app starts with an empty one: export a script you want to keep.

## Data on a server

**Connect to server** runs the app on the server, next to the data, and shows its page in your browser. It needs OpenSSH 8.4 or newer on your computer, and neurostats in a Python on the server. Give that Python when it is not `python3`, for example `/home/you/venv/bin/python`. **Folder on the server** is the folder the app works in there; blank means your home folder. An app that is already running keeps its folder: stop it to start in another.

The server needs Python 3.11 or newer, and the same 0.X version of neurostats as your computer, with an equal or newer last number: 0.4.0 here works with 0.4.0 or 0.4.3 there. When that is not so, or neurostats is missing, the page says on which computer to install or update it, and gives the command.

The connection uses your own `ssh` program, so your keys and `~/.ssh/config` apply. Passwords and other questions of ssh show in the page and are never stored.

- The app on the server does not depend on the connection. When it drops, a run goes on, and the app on your computer connects again by itself.
- **Disconnect** leaves the app running. Connect again to go on where you were. **Stop app** ends it and frees its memory.
- The app stops by itself after 1 hour with nothing running and no page open.
- The script and the last result are kept in your cache folder on the server (`~/.cache/neurostats/remote/` on Linux), readable only by you. A new app brings both back. The brain data and the behaviour have to be loaded again.

The server has to run Linux or macOS.

### By hand

```bash
ssh -L 8000:localhost:8000 you@lab
python -m neurostats --port 8000 --no-browser    # on the server
```

Open the printed link in the browser of your computer. An app started this way ends with its terminal; `tmux` keeps it.

### Clusters

Connect to server runs the app on the login node. To run it on a compute node, start it there in a job with `--port 8000 --no-browser` and make the tunnel through the login node:

```bash
ssh -J you@login -L 8000:localhost:8000 you@node7
```
