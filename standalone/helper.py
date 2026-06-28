"""
Helper Module

Plumbing functions.
"""

from datetime import datetime
import time
START_TIME = time.time()


def ts():
    """Return a timestamp string containing current date-time and elapsed time since start."""
    return f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}-{(time.time() - START_TIME):.1f}"
