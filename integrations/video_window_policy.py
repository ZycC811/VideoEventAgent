"""Local video processing limits; changes require a new stream run plan."""

MAX_PROCESSING_SECONDS = 22
MAX_MERGES_PER_BATCH = 1
MAX_SOURCE_WINDOWS = MAX_MERGES_PER_BATCH + 1
