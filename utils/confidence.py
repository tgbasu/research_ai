from datetime import datetime, timezone

# Distance below this = semantically close enough to trust memory
DISTANCE_THRESHOLD = 0.8

# Memory older than this is considered stale even if distance is good
MAX_AGE_DAYS = 30


def confidence_check(distance: float, timestamp: str) -> str:
    """
    Returns 'HIGH' or 'LOW'.

    HIGH → memory is close enough AND fresh enough → use Option B
           (answer from memory + one web freshen, skip full pipeline)

    LOW  → memory is too different or too old → run full research pipeline
    """
    if distance > DISTANCE_THRESHOLD:
        return "LOW"

    if timestamp:
        try:
            ts = datetime.fromisoformat(timestamp)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_days = (datetime.now(timezone.utc) - ts).days
            if age_days > MAX_AGE_DAYS:
                return "LOW"
        except Exception:
            pass

    return "HIGH"
