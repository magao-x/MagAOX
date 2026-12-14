import gzip
import json
import concurrent.futures
import xconf
import pathlib
from datetime import timezone
import datetime
import logging
import shlex
import os
import os.path
import psycopg
import orjson
import socket
import typing
import subprocess
import threading
from tqdm import tqdm


import xconf
from ._base import BaseDbCommand

from magaox.constants import DEFAULT_PREFIX, DEFAULT_DATA_DIRS
from magaox.db import ingest
from magaox.db.log_tables import warn_table_mismatch
from magaox.db.records import Telem, FileIngestTime
from magaox.utils import parse_iso_datetime_as_utc, utcnow, xfilename_to_utc_timestamp

log = logging.getLogger(__name__)

class LogDumpError(Exception):
    pass

@xconf.config
class Backfill(BaseDbCommand):
    """Process ``.bintel`` files found in data folders that don't already have ingest records
    and populate the table for each telemetry event code
    """

    # telem first, so ingest starts before the (much larger) image directories are walked
    data_dirs : list[pathlib.Path] = xconf.field(default_factory=lambda: [DEFAULT_PREFIX / x for x in sorted(DEFAULT_DATA_DIRS, key=lambda d: d != 'telem')])

    logdump_exe: str = xconf.field(
        default="/opt/MagAOX/bin/logdump",
        help="logdump (a.k.a. teldump) command to use (spaces are allowed, e.g. to invoke in a container)",
    )
    parallel_jobs : int = xconf.field(default=10, help="Number of parallel workers to process individual .bintel files")
    batch_size : int = xconf.field(default=ingest.INGEST_IDENTIFY_FILES_BATCH_SIZE, help="Number of files to inventory per database transaction before enqueueing their ingest")
    limit : typing.Optional[int] = xconf.field(default=None, help="Exit after processing the first N files (for testing)")
    refresh_inventory : bool = xconf.field(default=False, help="Update the modification time and size of every file on disk in file_origins, not just add new files")

    def _connection(self, conn_name) -> psycopg.Connection:
        '''Return this worker thread's connection to ``conn_name``, connecting on first use'''
        conns = self._thread_conns.__dict__.setdefault('conns', {})
        if conn_name not in conns:
            conns[conn_name] = self.databases[conn_name].connect()
            with self._all_conns_lock:
                self._all_conns.append(conns[conn_name])

            log.info(f"Connected to {conn_name}")

        return conns[conn_name]

    def _drop_connection(self, conn_name):
        '''Close this worker thread's connection to ``conn_name`` after an error, so the next file reconnects'''
        conn = self._thread_conns.__dict__.get('conns', {}).pop(conn_name, None)
        if conn is not None:
            with self._all_conns_lock:
                self._all_conns.remove(conn)

            conn.close()

    def _read_logdump(self, name, path):
        args = shlex.split(self.logdump_exe) + [
            "--ext=.bintel",
            "-J",
            "-F",
            path,
        ]
        log.debug(f"Launching logdump to read telemetry from {path}")
        p = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        log.debug("Converting logdump output to records")
        records = []
        for line in p.stdout:
            line = line.strip()
            if len(line) == 0:
                continue
            message = Telem.from_json(name, line)
            records.append(message)
        p.wait()
        if p.returncode == 255:
            raise LogDumpError(f"{name} logdump exited with {p.returncode} ({repr(' '.join(args))})")
        elif p.returncode != 0:
            raise RuntimeError(
                f"{name} logdump exited with {p.returncode} ({repr(' '.join(args))})"
            )

        return records

    def _read_ndjson(self, name, path):
        records = []
        with gzip.open(path, 'rt') as f:
            for line in f:
                message = Telem.from_json(name, line)
                records.append(message)
        return records

    def backfill_from_path(self, path) -> str:
        fname = os.path.basename(path)
        name, rest = fname.rsplit('_', 1)
        if path.endswith('.bintel'):
            records = self._read_logdump(name, path)
        elif path.endswith('.ndjson.gz'):
            records = self._read_ndjson(name, path)
        else:
            raise RuntimeError(f"Passed a path {path} that we don't know how to read")
        # pass to batch ingest
        n_records = len(records)
        if n_records == 0:
            return path
        elif n_records == 1:
            log.info(f"Ingesting one record into the database")
        else:
            log.info(f"Ingesting {len(records)} record{'s' if len(records) != 1 else ''} into the database")
        for conn_name in self.databases:
            conn = self._connection(conn_name)
            try:
                with conn.transaction():
                    cur = conn.cursor()
                    # n.b. there's a nested transaction here
                    skipped = ingest.batch_log_records(conn, self._log_tables, records)
                    if skipped:
                        # leave the file for a later backfill, once setup has created the missing tables
                        log.warning(f"Not marking {path} ingested, since it has {', '.join(sorted(skipped))} records with no table")
                        continue

                    ingest.record_file_ingest_time(cur, FileIngestTime(
                        ts=xfilename_to_utc_timestamp(fname),
                        device=name,
                        ingested_at=utcnow(),
                        origin_host=self.hostname,
                        origin_path=path,
                    ))
            except Exception:
                self._drop_connection(conn_name)
                raise

        return path

    def _finish(self, ft, path):
        try:
            log.debug(f"Finished {ft.result()}")
        except LogDumpError as e:
            log.error(f"logdump exited with exit code 255 on {path} ({e})")
        except Exception as e:
            log.exception(f"Failed to process telem file {path} ({e})")

    def main(self):
        self._log_tables = self.log_tables()
        # one connection per worker thread, reused across files
        self._thread_conns = threading.local()
        self._all_conns = []
        self._all_conns_lock = threading.Lock()
        max_pending = 4 * self.parallel_jobs
        for conn_name in self.databases:
            conn = self.databases[conn_name].connect()
            with conn.transaction():
                warn_table_mismatch(conn.cursor(), self._log_tables, self.log_codes_file)

            n_scanned = n_submitted = 0
            pending = {}
            pbar = tqdm(total=0, unit="file", desc="ingested")
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.parallel_jobs) as pool:
                # ingest each inventoried batch while the walk continues
                batches = ingest.iter_file_inventory(
                    conn,
                    self.hostname,
                    self.data_dirs,
                    self.ignore_patterns.files,
                    self.ignore_patterns.directories,
                    self.batch_size,
                    refresh=self.refresh_inventory,
                )
                for batch in batches:
                    n_scanned += len(batch)
                    bintels = [fp for fp in batch if fp.endswith('.bintel')]
                    if bintels:
                        with conn.transaction():
                            paths = ingest.identify_non_ingested_telem(conn.cursor(), self.hostname, bintels)
                    else:
                        paths = []

                    if self.limit is not None:
                        paths = paths[:self.limit - n_submitted]

                    pbar.total += len(paths)
                    pbar.set_postfix(scanned=n_scanned)
                    for fp in paths:
                        # bound the queue so the walk does not run far ahead of the workers
                        while len(pending) >= max_pending:
                            done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                            for ft in done:
                                self._finish(ft, pending.pop(ft))
                                pbar.update()

                        pending[pool.submit(self.backfill_from_path, fp)] = fp
                        n_submitted += 1

                    if self.limit is not None and n_submitted >= self.limit:
                        break

                for ft in concurrent.futures.as_completed(pending):
                    self._finish(ft, pending[ft])
                    pbar.update()

            pbar.close()
            for worker_conn in self._all_conns:
                worker_conn.close()

            self._all_conns.clear()
            conn.close()
            log.info(f"Finished {conn_name} ({self.databases[conn_name]}): scanned {n_scanned} files, ingested {n_submitted}")
