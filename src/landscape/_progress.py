from collections.abc import Callable
import sys


Progress = bool | Callable[[int, int], None]


def progress_callback(progress: Progress) -> Callable[[int, int], None] | None:
    if callable(progress):
        return progress
    if not isinstance(progress, bool):
        raise TypeError("progress must be a bool or a callable (done, total)")
    stream = sys.stderr
    if not progress or not stream.isatty():
        return None

    def report(done: int, total: int) -> None:
        print(f"\r{done}/{total}", end="\n" if done == total else "", file=stream, flush=True)

    return report
