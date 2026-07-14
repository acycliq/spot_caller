"""Library-friendly logging.

spot_caller only *emits* through the "spot_caller" logger; it never configures logging at import
time. So importing the package is silent and does not touch the root logger or a host
application's logging setup. A NullHandler is attached so there is no "no handler" noise and no
last-resort stderr output when nobody has configured logging.

Two cases:

  1. spot_caller embedded in a bigger app: do nothing here. Configure your own logging as usual;
     spot_caller's records propagate to it like any other library's.

  2. spot_caller as the top-level app (a script/notebook): call setup_logging() once. It attaches
     a stdout handler to the "spot_caller" logger ONLY (never the root logger) and turns off
     propagation, so it renders progress without disturbing anyone else's handlers.
"""
import logging
import sys

LOGGER_NAME = "spot_caller"

# Library default: attach a NullHandler so import is silent and non-intrusive.
logging.getLogger(LOGGER_NAME).addHandler(logging.NullHandler())


def get_logger(name=None):
    """Return the package logger, or a child of it (e.g. get_logger('train'))."""
    return logging.getLogger(LOGGER_NAME if not name else f"{LOGGER_NAME}.{name}")


def setup_logging(level=logging.INFO):
    """Opt-in console logging for when spot_caller is the top-level app.

    Attaches a coloured stdout handler to the "spot_caller" logger only, never the root logger,
    so it cannot wipe or override a host application's logging. Idempotent: repeated calls
    replace spot_caller's own handler rather than stacking duplicates. Do NOT call this when
    embedding spot_caller in a bigger app; configure your own logging instead.

    Colour needs the optional `colorlog` package; without it the output is plain.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)

    # drop a previous spot_caller handler so repeated calls don't duplicate lines
    for h in [h for h in logger.handlers if getattr(h, "_spot_caller", False)]:
        logger.removeHandler(h)

    handler = logging.StreamHandler(sys.stdout)
    handler._spot_caller = True
    fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    datefmt = "%H:%M:%S"
    try:
        import colorlog
        handler.setFormatter(colorlog.ColoredFormatter(
            "%(log_color)s" + fmt, datefmt=datefmt,
            log_colors={"DEBUG": "cyan", "INFO": "green", "WARNING": "yellow",
                        "ERROR": "red", "CRITICAL": "red,bg_white"}))
    except ImportError:
        handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))

    logger.addHandler(handler)
    logger.propagate = False        # we render our own; do not also bubble up to root
    return logger
