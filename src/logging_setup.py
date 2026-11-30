"""
COMPONENT : Logging setup
PURPOSE   : One place to configure log output for every `python -m src.*`
            command.
INPUTS    : None
OUTPUTS   : Configures the root logger (UTF-8, message-only format)
DEPENDS ON: Standard library only
WHY       : On Windows the console defaults to cp1252, so airport names such
            as "Atatürk" printed as garbage. Forcing UTF-8 on the log stream
            fixes the display; the data itself was always stored correctly.
"""

import logging
import sys


def configure_logging(level: int = logging.INFO) -> None:
    """Send INFO logs to stderr as UTF-8, one plain message per line."""
    stream = sys.stderr
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=level, format="%(message)s", stream=stream, force=True)
