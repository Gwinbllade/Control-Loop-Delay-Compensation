"""Writing CSV in a background thread: the frame processing loop never waits for the disk."""

import csv
import queue
import threading
import time

FLUSH_PERIOD_S = 0.5


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if value != value:  # nan
            return ""
        # 6 digits -- microseconds for clock.now() time; trailing zeros are stripped.
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return value


class AsyncCsvWriter:
    """Several CSV files, one background thread.

    put() only puts a row into the queue (O(1), non-blocking); the thread writes
    rows to the files and flushes the buffers to disk once per FLUSH_PERIOD_S.
    """

    def __init__(self, files):
        """files: {key: (path, list of columns)}."""
        self._queue = queue.SimpleQueue()
        self._handles = {}
        self._writers = {}
        for key, (path, fields) in files.items():
            fh = open(path, "w", newline="", encoding="utf-8")
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            self._handles[key] = fh
            self._writers[key] = writer
        self.counts = {key: 0 for key in files}
        self._thread = threading.Thread(target=self._loop, name="csv-writer", daemon=True)
        self._thread.start()

    def put(self, key, row):
        self._queue.put((key, row))

    def close(self):
        self._queue.put(None)
        self._thread.join()
        for fh in self._handles.values():
            fh.close()

    def _loop(self):
        last_flush = time.monotonic()
        while True:
            try:
                item = self._queue.get(timeout=FLUSH_PERIOD_S)
            except queue.Empty:
                self._flush()
                continue
            if item is None:
                self._flush()
                return
            key, row = item
            self._writers[key].writerow({k: _cell(v) for k, v in row.items()})
            self.counts[key] += 1
            if time.monotonic() - last_flush > FLUSH_PERIOD_S:
                self._flush()
                last_flush = time.monotonic()

    def _flush(self):
        for fh in self._handles.values():
            fh.flush()
