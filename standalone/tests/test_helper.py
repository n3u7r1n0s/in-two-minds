import pytest
import time
from helper import ts

def test_ts_format():
    """Test if ts() returns a string in the expected format (YYYY-MM-DD HH:MM:SS-Elapsed)."""
    timestamp = ts()
    assert isinstance(timestamp, str)
    # Format: 2026-01-04 12:34:56-0.0
    parts = timestamp.split('-')
    assert len(parts) >= 4  # date (3 parts) + time + elapsed
    
    # Check elapsed time is a float-like string
    try:
        float(parts[-1])
    except ValueError:
        pytest.fail("Elapsed time part of timestamp is not a valid float")

def test_ts_increment():
    """Test if ts() increments the elapsed time correctly."""
    ts1 = ts()
    time.sleep(0.1)
    ts2 = ts()
    
    elapsed1 = float(ts1.split('-')[-1])
    elapsed2 = float(ts2.split('-')[-1])
    
    assert elapsed2 > elapsed1
