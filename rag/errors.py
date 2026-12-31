"""One kind of error for problems the person can fix, with a clear message."""

import sys


class RagError(Exception):
    """A problem we expected could happen, such as a missing file or API key.

    Any other kind of error is a bug, so we let it show its full details.
    """


def run(main):
    """Run a program, turning a RagError into a short message.

    Parameters:
        main: the function to run
    """
    try:
        main()
    except RagError as error:
        sys.exit(f"\nProblem: {error}")
    except (KeyboardInterrupt, EOFError):   # Ctrl+C or Ctrl+D
        sys.exit("\nStopped.")
