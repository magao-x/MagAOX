# Per-event-code telemetry tables

## Prompt

> Now we need to make the telem backfill step fill the per-telem-type tables and retire the all-in-one telem table.

> we want to move from an indi app to a system service for the telem follow/ingest. if you're touching
> apps/dbIngest it's a good time to finish that move into the commands in magaox-python.

Branch: `jlong/telem-per-type-tables`, stacked on `jlong/fbs-to-sql-struct-enum` (PR #498), which made
`fbs_to_sql` handle every schema in `libMagAOX/logger/types/schemas/`.

## Decisions

- One table per event code, named after the code (not the schema).  `logCodes.dat` maps codes to schemas, and some
  codes share a schema (`telem_tcsi_focus` / `telem_tcsi_tiptilt` use `telem_tcsi_offload`; `telem_saving_state` uses
  `saving_state_change`), so each such code gets its own table with the shared schema's columns.
- Every `telem_*` code gets a table.  Other codes are stored only when listed in `extra_log_codes`
  (default `["user_log"]`); freeform logs such as `text_log` are too noisy to store by default.
- Existing rows in `telem` are not migrated; they are restored by re-running backfill over the `.bintel` files.
  The `telem` table itself is no longer created or written, but is left in existing databases to drop by hand.

## Implementation

- `magaox/db/fbs_to_sql.py`: `table_columns` returns a `Column` record (name, type, default, nullability, enum) per
  field of the root table, so the loader and the DDL come from the same list.  Struct and table fields, and vectors
  of them, are single JSONB columns.  `parse_schema` and `table_columns` are exposed, and the Lark parser is built
  once.
  - PR #498 unfolded the root's struct/table fields one level into `parent__child` columns.  That was dropped: only
    `telem_stdcam` (`roi`, `tempCtrl`, `shutter`) holds nested data that is commonly queried, while the other six
    affected codes (`alignloop`, `dmsynco`, `dmtimings`, `fgstage`, `fgtrace`, `ocamdelay`) are timing diagnostics,
    and `telem_dmsynco` alone unfolded to 222 columns that still contained JSONB.  Without unfolding, column names
    are the schema's field names, values are looked up by key, and `row_to_msg` needs no unflattening.
- `magaox/db/log_tables.py` (new): `load_log_tables` reads `logCodes.dat` and the schemas into `LogTable`s, which
  produce the `CREATE TABLE`, the `INSERT` statement, and a row from a `Telem` / `UserLog` record.
  - Values are looked up by the column name; a missing key gives NULL.  logdump's JSON
    (`flatbuffer_log::msgJSON`) always prints scalars and omits absent structs/tables/strings/vectors, which matches
    the nullability rules from PR #498.
  - logdump prints enum identifiers (`output_enum_identifiers`); these are converted back to numbers, OR-ing
    space-separated `bit_flags` combinations.  Unknown identifiers raise.
  - JSONB columns (structs, tables, and vectors of them) are written with `orjson`, which turns NaN into `null`.
  - Keys in the JSON with no column are dropped (e.g. the derived `average` that `telem_pupilfit` appends).
  - Optional scalars (`= null`, e.g. in `telem_ups`) become nullable columns with no default.
- `magaox/db/config.py`: `BaseConfig` gains `schema_folder` (moved from `Setup`), `log_codes_file`,
  `extra_log_codes`, and `log_tables()`, so `setup`, `backfill`, and `ingest` share the table set.
- `magaox/db/ingest.py`: `batch_telem` and `batch_user_log` are replaced by `batch_log_records`, which groups records
  by event code.  Records with no table are skipped, with a warning for `telem_*` codes (schema folder older than
  logdump) and at debug level otherwise.  On connecting, `backfill` and `ingest` compare this host's event codes with the
  `telem_*` tables in the database (`warn_table_mismatch`, skipping partitions of the legacy `telem`) and warn about
  codes missing on either side, since the table set comes from the local `logCodes.dat`, not the database.  This also fixes `batch_user_log`, which inserted `(ec, msg)` columns into
  the schema-generated `user_log` table (`email`, `message`).  It returns the skipped `telem_*` codes, and `backfill`
  does not record a file in `file_ingest_times` when any were skipped, so a backfill after updating the schema folder
  and rerunning `setup` picks it up again (`ON CONFLICT DO NOTHING` makes the re-insert of other codes harmless).
- `xtelemdb setup` creates the log tables before running `sql/*.sql`, since the index, function, and view now refer
  to `telem_observer`.  `00-setup_tables_and_indices.sql` no longer creates `telem`; `observations_between()` and
  the `observations` view (now `CREATE OR REPLACE`) read `telem_observer`.  The commented-out dynamic views over
  `telem` were removed since their names now belong to real tables.
- Live ingest uses `batch_log_records` for telemetry and user logs (see below).
- `magaox.db.fetch()` now requires `ec` and selects a column by field name.
- `xquicklook` `repack_telem` lists the `telem\_%` tables, and `row_to_msg` turns a row back into a message (JSONB
  columns come back as dicts, NUMERIC is converted back to int) so the zarr layout is unchanged.

## Live ingest as a service

The `dbIngest` INDI app (`apps/dbIngest`) is replaced by `xtelemdb ingest` (`magaox/db/commands/ingest.py`, which
was a stale, unimportable copy of the app), meant to run under systemd.

- Same behavior: follows `.bintel` for every device in `proclist_$MAGAOX_ROLE.txt` and `.binlog` for
  `user_log_devices` (default `observers`, previously hardcoded) with `logdump -f`, watches the data directories for
  new and modified files, and batches inserts into every configured database, reconnecting after failures.
- The INDI `last_update` / `records` properties are replaced by an info log line every `status_interval_sec`.
- The three copies of the watchdog/reconnect block are one `_batch` helper.  The query watchdog now uses
  `query_timeout_sec` (the app hardcoded 30 s) and is stopped when a batch fails, rather than running out its timeout
  before the next batch.  A connection awaiting reconnect is skipped instead of reused.
- `BaseDbDeviceConfig` is removed with the app; `magaox.db.config` no longer imports `magaox.indi`.
- `dbIngest` is removed from `pythonapps_basic` and `apps_rtcicc` in the top-level `Makefile`.

Outside this repository (branch `jlong/xtelemdb-ingest-service` in each):

- magao-x-setup: `systemd_units/xtelemdb_ingest.service` runs
  `/opt/conda/envs/xpy3_13/bin/xtelemdb ingest -c /opt/MagAOX/config/dbIngest${MAGAOX_ROLE}.conf` as `xsup` with
  `Restart=always`.  `configure_system/configure_xtelemdb_ingest.sh` installs it on AOC, ICC, and RTC with a drop-in
  setting `MAGAOX_ROLE` (the `install_sup.sh` pattern), enables, and restarts it; `install/provision.sh` calls it after
  `configure_startup_services.sh`, once MagAOX (and so `xtelemdb`) is installed.
- magao-x-config: the `dbIngest*` lines are removed from `proclist_{AOC,ICC,RTC}.txt` and from the `drivers=` lists in
  `is{AOC,ICC,RTC}.conf`.  `dbIngest{AOC,ICC,RTC}.conf` keep their names and serve as the service config, so the unit's
  path must follow them if they move (e.g. into a per-role directory).

## Re-backfill procedure

Per database:

1. If any per-type tables exist from earlier `setup` runs, drop them, since their layout may predate PR #498 and
   they hold no data (nothing wrote to them before this change).  `CREATE TABLE IF NOT EXISTS` will not update them.
2. `xtelemdb setup` to create the tables, index, function, and view.
3. Clear ingest records so backfill revisits every file: `TRUNCATE file_ingest_times;`
4. Replace the `dbIngest` INDI app with the `xtelemdb ingest` service (below) so live telemetry lands in the new
   tables.
5. On each host with telemetry: `xtelemdb backfill`.
6. Once the new tables are checked, `DROP TABLE telem;`

## Verification

- All 72 schemas parse, every one of the 60 `telem_*` codes plus `user_log` gets a table, and column names are unique
  and within Postgres's 63-byte limit.  Generated SQL is unchanged by the `Column` refactor; dropping the unfolding
  changes only the seven tables named above.
- Row extraction checked offline on logdump-style JSON: struct arrays, NaN, absent optional structs, ulong max,
  enum identifiers, `user_log`, and skipping of `text_log` and unknown `telem_*` codes.
- `xtelemdb ingest` run end to end against a fake `logdump`, a temporary proclist and data directory, and a stub
  connection: telemetry, `user_log`, and file events were inserted and `text_log` skipped.  Reconnect after a failed
  batch checked the same way.
- Derived columns: DDL checked for `telem_stdcam`, path validation errors, enum members as TEXT, and the type check
  against a stub cursor.
- Not yet run against a real PostgreSQL server: no local server was available.

## Derived columns

Typed columns derived from JSONB fields are added on top of the generated tables without changing the `.fbs`
schemas.  `magaox/db/derived_columns.py` lists `field.member` paths per event code (initially `telem_stdcam`'s
`roi.*`, `tempCtrl.temp`/`setpt`, and `shutter.state`).

- `load_log_tables` resolves each path against the parsed schema to get the SQL type, naming the column with `_` for
  `.` (`roi_w`).  It fails on unknown fields, non-scalar members, name collisions with schema fields, names over 63
  bytes, and codes that have no table, so a renamed or removed member stops `setup` instead of yielding NULLs.
- Enum members are TEXT, since the JSONB holds logdump's identifiers.
- `LogTable.create_sql` appends one `ALTER TABLE ... ADD COLUMN IF NOT EXISTS ... GENERATED ALWAYS AS (...) STORED`
  (PostgreSQL 12+), so adding entries to an existing database is a rerun of `xtelemdb setup`, rewriting the table
  once.  Inserts name their columns, so ingest and backfill are unaffected.
- Expressions are plain casts (`("roi"->>'w')::INTEGER`).  A missing member gives NULL; a value that cannot be cast
  aborts the insert, which is wanted so a mismatch is seen rather than stored as NULL.  This can only happen if a
  `.fbs` changes a member's type after the column exists, so `setup` first compares existing derived column types
  with the schema (`check_derived_columns`) and fails with the `DROP COLUMN` needed.
- Removing an entry does not drop its column; drop it by hand.
- `xquicklook` `repack_telem` selects only non-generated columns, so derived columns do not appear in the zarr.

## Streaming backfill

Backfill used to inventory every file under `data_dirs` before ingesting any, which took most of a day on exao1.

- `update_file_inventory` had its per-file loop pasted inside itself, so each batch of new files was stat'ed and
  upserted once per file in the batch (500x the work).  That is also the stacked 500/500 and 0/500 progress bars.
- It is replaced by `iter_file_inventory`, which yields each batch of on-disk paths after inventorying it.
  `backfill` queries that batch's un-ingested `.bintel` files (`identify_non_ingested_telem` now takes `paths`) and
  submits them to the worker pool, waiting when `4 * parallel_jobs` are pending so the walk stays close to the
  workers.  One progress bar counts ingested files, with a total that grows as batches are scanned.
- `batch_size` (default 5000, was a fixed 500) sets files per inventory transaction.  A failure loses at most one
  batch of inventory rows; ingest commits per file regardless.
- `backfill` walks `telem` first, so ingest starts before `rawimages` is walked.
- Each worker thread keeps one connection per database (`threading.local`) instead of connecting per file, and
  drops it after an error so the next file reconnects.  `DbConfig.connect` now passes `port`, which it ignored.

## Follow-ups

- Backfill reads only `.bintel`, so historical `user_log` entries (in `.binlog`) are not backfilled; only live
  ingest stores them.  `file_ingest_times` is unique on `(ts, device)`, which would collide between a device's
  `.bintel` and `.binlog` files if backfill were extended to logs.
- The Handbook's telemetry database page (see `magaox/db/README.md`) should describe the per-code tables.
