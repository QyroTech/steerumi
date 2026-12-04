"""Device intake, relay, and alignment in one process."""

__all__ = ["main"]


def main(argv=None):
    from .service import main as _main

    _main(argv)
