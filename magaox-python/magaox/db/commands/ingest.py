import datetime
import glob
import logging
import os
import os.path
import pathlib
import queue
import subprocess
import threading
import time

import psycopg
import xconf
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer, BaseObserverSubclassCallable

from ._base import BaseDbCommand
from .. import ingest
from ..log_tables import LogTable, warn_table_mismatch
from ..records import Telem, FileOrigin, UserLog
from ...constants import DEFAULT_PREFIX
from ...utils import creation_time_from_filename

log = logging.getLogger(__name__)

class TimeoutError(Exception):
    pass

class QueryCancellationWatchdog(threading.Thread):
    dt_sec : float = 0.1
    def __init__(self, conn: psycopg.Connection, timeout_sec=30.0):
        self.exit = False
        self.conn = conn
        self.timeout_sec = timeout_sec
        super().__init__(target=self.run)
    def complete(self):
        self.exit = True
    def run(self):
        total_wait_sec = 0.0
        while not self.exit and total_wait_sec < self.timeout_sec:
            time.sleep(self.dt_sec)
            total_wait_sec += self.dt_sec
        if self.exit:
            return
        else:
            self.conn.cancel_safe()
            raise TimeoutError()

class NewXFilesHandler(FileSystemEventHandler):
    def __init__(self, host, events_queue, log_name):
        self.host = host
        self.events_queue = events_queue
        self.log = logging.getLogger(log_name)

    def construct_message(self, stat_result, event, is_new_file=False):
        return FileOrigin(
            origin_host=self.host,
            origin_path=event.src_path,
            creation_time=creation_time_from_filename(event.src_path, stat_result=stat_result),
            modification_time=datetime.datetime.fromtimestamp(stat_result.st_mtime, tz=datetime.timezone.utc),
            size_bytes=stat_result.st_size,
        )

    def on_created(self, event):
        if event.is_directory:
            return
        try:
            stat_result = os.stat(event.src_path)
        except FileNotFoundError:
            return
        self.events_queue.put(self.construct_message(stat_result, event, is_new_file=True))

    def on_modified(self, event):
        if event.is_directory:
            return
        try:
            stat_result = os.stat(event.src_path)
        except FileNotFoundError:
            return
        self.events_queue.put(self.construct_message(stat_result, event, is_new_file=False))

RETRY_WAIT_SEC = 2

def _run_logdump_thread(logger_name, logdump_dir, logdump_args, name, message_queue, record_class):
    log = logging.getLogger(logger_name)
    while True:
        try:
            args = logdump_args + ('--dir='+logdump_dir, '-J', '-f', name)
            log.debug(f"Running logdump command {repr(' '.join(args))} for {name} in follow mode")
            p = subprocess.Popen(args, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
            for line in p.stdout:
                message = record_class.from_json(name, line)
                message_queue.put(message)
            p.wait()  # stdout is over when the process exits
            if p.returncode != 0:
                raise RuntimeError(f"{name} logdump exited with {p.returncode} ({repr(' '.join(args))})")
        except Exception:
            glob_pattern = logdump_dir + f"/{name}/*/{name}_*"
            if len(glob.glob(glob_pattern + ".ndjson.gz")):
                log.info(f"Looks like {name} is a Python app; support is TODO")
                return
            if len(glob.glob(glob_pattern)):
                log.exception(f"Exception in log/telem follower for {name}")
            else:
                log.info(f"No files found for {name}, waiting for them to appear")
            while not len(glob.glob(glob_pattern)):
                time.sleep(RETRY_WAIT_SEC)

def _drain(q: queue.Queue) -> list:
    items = []
    try:
        while rec := q.get(timeout=0.1):
            items.append(rec)
    except queue.Empty:
        pass
    return items

@xconf.config
class Ingest(BaseDbCommand):
    '''Follow telemetry (and user logs) of the devices in this computer's process list, and changes to
    files in the data directories, and ingest them into the configured databases until stopped
    '''
    proclist : str = xconf.field(default="/opt/MagAOX/config/proclist_%s.txt", help="Path to process list file, %s will be replaced with the value of $MAGAOX_ROLE (or an empty string if absent from the environment)")
    common_path_prefix : pathlib.Path = xconf.field(default=DEFAULT_PREFIX, help="Prefix for the telem, logs, and data directories")
    user_log_devices : list[str] = xconf.field(default_factory=lambda: ['observers'], help="Devices whose .binlog logs are followed for the event codes stored in tables (see extra_log_codes)")
    query_timeout_sec : float = xconf.field(default=30.0, help="Number of seconds after which to (attempt to) cancel an insert query under the assumption the connection's gone bad")
    logdump_exe : str = xconf.field(default="/opt/MagAOX/bin/logdump", help="logdump (a.k.a. teldump) executable to use")
    status_interval_sec : float = xconf.field(default=60.0, help="Seconds between log messages reporting the number of records ingested")

    def _launch_follower(self, dev, subdir, ext, records_queue, record_class):
        args = log.name + '.' + dev, str(self.common_path_prefix / subdir), (self.logdump_exe, ext), dev, records_queue, record_class
        threading.Thread(target=_run_logdump_thread, args=args, daemon=True).start()
        log.debug(f"Watching {dev} for incoming {subdir}")

    def _device_names(self) -> set[str]:
        role = os.environ.get('MAGAOX_ROLE', '')
        proclist = pathlib.Path(self.proclist.replace('%s', role))
        if not proclist.exists():
            raise RuntimeError(f"No process list at {proclist}")

        device_names = set()
        with proclist.open() as fh:
            for line in fh:
                if not line.strip() or line.strip()[0] == '#':
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2:
                    raise RuntimeError(f"Got malformed proclist line: {repr(line)}")
                device_names.add(parts[0])
        return device_names

    def _start(self):
        self._log_tables : dict[str, LogTable] = self.log_tables()
        self._connections : dict[str, psycopg.Connection] = {}
        self._connections_to_attempt : set[str] = set(self.databases.keys())

        self.telem_queue = queue.Queue()
        self.user_log_queue = queue.Queue()
        for dev in self._device_names():
            self._launch_follower(dev, 'telem', '--ext=.bintel', self.telem_queue, Telem)
            if dev in self.user_log_devices:
                self._launch_follower(dev, 'logs', '--ext=.binlog', self.user_log_queue, UserLog)

        self.fs_queue = queue.Queue()
        event_handler = NewXFilesHandler(self.hostname, self.fs_queue, log.name + '.fs_observer')
        self.fs_observer : BaseObserverSubclassCallable = Observer()
        for dirname in self.data_dirs:
            dirpath = self.common_path_prefix / dirname
            if not dirpath.exists():
                log.debug(f"No {dirpath} to watch")
                continue
            self.fs_observer.schedule(event_handler, dirpath, recursive=True)
            log.info(f"Watching {dirpath} for changes")
        self.fs_observer.start()

    def _ensure_connected(self):
        connections_to_reattempt = set()
        for configkey in self._connections_to_attempt | {k for k, c in self._connections.items() if c.closed}:
            try:
                self._connections[configkey].close()
            except Exception:
                pass
            try:
                self._connections[configkey] = self.databases[configkey].connect()
                log.info(f"Connected to {configkey} db")
                with self._connections[configkey].transaction():
                    warn_table_mismatch(self._connections[configkey].cursor(), self._log_tables, self.log_codes_file)
            except Exception:
                log.exception(f"Failed to connect to {configkey} ({self.databases[configkey]})")
                connections_to_reattempt.add(configkey)
        self._connections_to_attempt = connections_to_reattempt

    def _batch(self, connkey, conn, what, batch_func, *args) -> bool:
        '''Run ``batch_func(conn, *args)`` under the query timeout, scheduling a reconnect on failure'''
        query_timeout = QueryCancellationWatchdog(conn, timeout_sec=self.query_timeout_sec)
        try:
            query_timeout.start()
            batch_func(conn, *args)
            return True
        except Exception as e:
            log.exception(f"Caught exception {e} in batch {what} ingest, reconnecting {connkey} on next loop")
            self._connections_to_attempt.add(connkey)
            return False
        finally:
            query_timeout.complete()
            query_timeout.join()

    def loop(self):
        self._ensure_connected()
        telems = _drain(self.telem_queue)
        fs_events = _drain(self.fs_queue)
        user_logs = _drain(self.user_log_queue)
        self.records_since_status += len(telems) + len(fs_events) + len(user_logs)

        for connkey, conn in self._connections.items():
            if connkey in self._connections_to_attempt:
                continue
            log.debug(f"Batching ingest for {connkey}")
            (
                self._batch(connkey, conn, "telem", ingest.batch_log_records, self._log_tables, telems)
                and self._batch(connkey, conn, "file origins", ingest.batch_file_origins, fs_events)
                and self._batch(connkey, conn, "user log", ingest.batch_log_records, self._log_tables, user_logs)
            )

    def main(self):
        self._start()
        self.records_since_status = 0
        last_status_sec = time.time()
        while True:
            self.loop()
            now = time.time()
            if now - last_status_sec >= self.status_interval_sec:
                log.info(f"Ingested {self.records_since_status} records in the last {now - last_status_sec:.0f} sec")
                self.records_since_status = 0
                last_status_sec = now
