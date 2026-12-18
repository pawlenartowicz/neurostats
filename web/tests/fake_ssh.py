"""Stands in for ssh: asks for a password, runs the command on this computer
and forwards the port, so the page can be tested without a server."""

import os
import socket
import subprocess
import sys
import threading


def copy(a, b):
    try:
        while data := a.recv(65536):
            b.sendall(data)
    except OSError:
        pass
    for s in (a, b):
        try:
            s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def forward(server, link):
    while True:
        here, _ = server.accept()
        there = socket.socket(socket.AF_UNIX)
        try:
            there.connect(link)
        except OSError:
            here.close()
            continue
        for pair in ((here, there), (there, here)):
            threading.Thread(target=copy, args=pair, daemon=True).start()


def feed(stdin):
    """What the app writes to ssh goes on to the command, as ssh does."""
    try:
        for line in sys.stdin:
            stdin.write(line)
            stdin.flush()
        stdin.close()
    except OSError:
        pass


def main():
    with open(os.environ["FAKE_SSH_PIDS"], "a") as f:
        f.write(f"{os.getpid()}\n")
    _, port, link = sys.argv[sys.argv.index("-L") + 1].split(":")
    answer = subprocess.run([os.environ["SSH_ASKPASS"], "you@lab's password: "], capture_output=True, text=True)
    if answer.stdout != "secret\n":
        sys.exit("you@lab: Permission denied (password).")
    server = socket.create_server(("127.0.0.1", int(port)))
    threading.Thread(target=forward, args=(server, link), daemon=True).start()
    # Pipes of its own, so that the command sees the end of this process as a
    # command on a server sees the end of the connection.
    command = subprocess.Popen(sys.argv[-1], shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                               env={**os.environ, "SSH_CONNECTION": "x"})
    threading.Thread(target=feed, args=(command.stdin,), daemon=True).start()
    for line in command.stdout:
        print(line, end="", flush=True)
    sys.exit(command.wait())


if __name__ == "__main__":
    main()
