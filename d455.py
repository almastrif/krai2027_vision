import os

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

from krai_vision.cli import main

if __name__ == "__main__":
    raise SystemExit(main())


