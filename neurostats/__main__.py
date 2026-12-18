"""The app from a shell: ``python -m neurostats``. Inside Python it is
``neurostats.app()``."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m neurostats",
                                     description="The neurostats app. Prints a link; open it in a browser.")
    parser.add_argument("--port", type=int, default=0, help="the port to listen on (default: a free one)")
    parser.add_argument("--no-browser", action="store_true", help="only print the link")
    # Both are used by "Connect to server".
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--detached", action="store_true", help=argparse.SUPPRESS)
    how.add_argument("--attach", metavar="LINK", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.attach:
        from ._remote import attach

        attach(args.attach)
    else:
        from ._app import serve

        serve(port=args.port, open_browser=False if args.no_browser else None, detached=args.detached)


if __name__ == "__main__":
    main()
