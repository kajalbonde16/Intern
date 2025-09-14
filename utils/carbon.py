from contextlib import contextmanager
import time

try:
    from codecarbon import EmissionsTracker
except Exception:
    EmissionsTracker = None

@contextmanager
def track_emissions(project_name: str = "coastguard"):
    if EmissionsTracker is None:
        yield None
        return
    tracker = EmissionsTracker(project_name=project_name, log_level="warning")
    tracker.start()
    try:
        yield tracker
    finally:
        tracker.stop()
