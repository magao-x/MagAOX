'''Per-event-code log tables with columns generated from the flatlogs schemas'''
import logging
import pathlib
from dataclasses import dataclass

import orjson
from psycopg import sql
from psycopg.types.json import Jsonb

from . import fbs_to_sql
from .derived_columns import DERIVED_COLUMNS

log = logging.getLogger(__name__)

__all__ = [
    'DerivedColumn',
    'LogTable',
    'check_derived_columns',
    'warn_table_mismatch',
    'load_log_tables',
]

# PostgreSQL's NAMEDATALEN - 1
MAX_IDENTIFIER_BYTES = 63

def _enum_value(enum: fbs_to_sql.EnumDecl, value):
    # logdump prints enum identifiers, space separated for bit_flags combinations,
    # and falls back to the number for values with no identifier
    if not isinstance(value, str):
        return value
    bits = 0
    for ident in value.split():
        if ident not in enum.values:
            raise KeyError(f"Unknown value {ident} for enum {enum.name}")
        bits |= enum.values[ident]
    return bits

def _column_value(col: fbs_to_sql.Column, msg: dict):
    value = msg.get(col.name)
    if value is None:
        return None

    if col.enum is not None:
        return [_enum_value(col.enum, v) for v in value] if isinstance(value, list) else _enum_value(col.enum, value)

    if col.sql_type == "JSONB":
        return Jsonb(value, dumps=orjson.dumps)

    return value

@dataclass
class DerivedColumn:
    '''Stored generated column holding a member of a JSONB field, cast to the member's type'''
    name: str
    sql_type: str
    expression: str  # SQL extracting the member as text, e.g. "roi"->>'w'

    def add_sql(self) -> str:
        return f'ADD COLUMN IF NOT EXISTS "{self.name}" {self.sql_type} GENERATED ALWAYS AS (({self.expression})::{self.sql_type}) STORED'

def _derived_column(schema: fbs_to_sql.Schema, path: str) -> DerivedColumn:
    '''Resolve a ``field.member`` path against the schema'''
    parts = path.split('.')
    if len(parts) < 2:
        raise ValueError(f"Derived column {path} must name a member of a struct or table field")

    table = schema.root_type
    for i, part in enumerate(parts):
        field = next((f for f in schema.tables[table].fields if f.name == part), None)
        if field is None:
            raise KeyError(f"No field {'.'.join(parts[:i + 1])} in {schema.root_type}")

        kind, ty = field.ftype
        if i < len(parts) - 1:
            if kind != "user" or ty not in schema.tables:
                raise ValueError(f"{'.'.join(parts[:i + 1])} in {schema.root_type} is not a struct or table")
            table = ty

    if kind == "user" and ty in schema.enums:
        sql_type = "TEXT"  # logdump prints enum identifiers
    elif kind == "scalar":
        sql_type = fbs_to_sql.sql_type_for_scalar(ty)
    else:
        raise ValueError(f"{path} in {schema.root_type} is not a scalar")

    expression = f'"{parts[0]}"' + "".join(f"->'{p}'" for p in parts[1:-1]) + f"->>'{parts[-1]}'"
    return DerivedColumn('_'.join(parts), sql_type, expression)

@dataclass
class LogTable:
    '''Table holding the records of one event code, with columns from that code's schema'''
    ec: str
    schema: fbs_to_sql.Schema
    columns: list[fbs_to_sql.Column]
    derived: list[DerivedColumn]

    def create_sql(self) -> str:
        create = fbs_to_sql.create_table_sql(self.ec, self.schema)
        if not self.derived:
            return create

        adds = ",\n".join("  " + d.add_sql() for d in self.derived)
        return create + f'\nALTER TABLE "{self.ec}"\n{adds};'

    def insert_sql(self) -> sql.Composed:
        names = ['ts', 'device'] + [c.name for c in self.columns]
        return sql.SQL("INSERT INTO {} ({}) VALUES ({}) ON CONFLICT (ts, device) DO NOTHING").format(
            sql.Identifier(self.ec),
            sql.SQL(', ').join(map(sql.Identifier, names)),
            sql.SQL(', ').join(sql.Placeholder() * len(names)),
        )

    def row(self, rec) -> tuple:
        '''Return insert parameters for a ``Telem`` or ``UserLog`` record'''
        return (rec.ts, rec.device) + tuple(_column_value(c, rec.msg) for c in self.columns)

def load_log_tables(schema_folder: pathlib.Path, log_codes_file: pathlib.Path, extra_log_codes: list[str], derived_columns: dict[str, list[str]] | None = None) -> dict[str, LogTable]:
    '''Return a LogTable for every ``telem_*`` event code in ``log_codes_file``, plus those in ``extra_log_codes``,
    with the derived columns listed for their codes in ``derived_columns`` (default ``DERIVED_COLUMNS``)
    '''
    if derived_columns is None:
        derived_columns = DERIVED_COLUMNS

    schemas = {}
    tables = {}
    for line in pathlib.Path(log_codes_file).read_text().splitlines():
        # lines are "<event code> <number> <schema>"
        parts = line.split('#', 1)[0].split()
        if len(parts) != 3:
            continue

        ec, _, schema_name = parts
        if not (ec.startswith('telem_') or ec in extra_log_codes):
            continue

        if schema_name not in schemas:
            schemas[schema_name] = fbs_to_sql.parse_schema((pathlib.Path(schema_folder) / f"{schema_name}.fbs").read_text())

        schema = schemas[schema_name]
        columns = fbs_to_sql.table_columns(schema)
        derived = [_derived_column(schema, path) for path in derived_columns.get(ec, [])]

        names = ['ts', 'device'] + [c.name for c in columns] + [d.name for d in derived]
        if len(names) != len(set(names)):
            raise ValueError(f"Derived column names for {ec} collide: {sorted(n for n in set(names) if names.count(n) > 1)}")

        long_names = [n for n in names if len(n.encode()) > MAX_IDENTIFIER_BYTES]
        if long_names:
            raise ValueError(f"Column names for {ec} exceed {MAX_IDENTIFIER_BYTES} bytes: {long_names}")

        tables[ec] = LogTable(ec, schema, columns, derived)

    missing = set(extra_log_codes) - tables.keys()
    if missing:
        raise ValueError(f"Event codes {sorted(missing)} are not in {log_codes_file}")

    missing = set(derived_columns) - tables.keys()
    if missing:
        raise ValueError(f"Event codes {sorted(missing)} with derived columns are not stored in tables")
    return tables

def check_derived_columns(cur, tables: dict[str, LogTable]):
    '''Raise if a derived column already exists with a type other than its schema member's

    ``ADD COLUMN IF NOT EXISTS`` leaves an existing column alone, so a member whose type changed in its
    schema would otherwise fail every insert with a cast error.
    '''
    for table in tables.values():
        for d in table.derived:
            cur.execute('''
                SELECT format_type(a.atttypid, a.atttypmod) AS existing, a.atttypid = %s::regtype AS matches
                FROM pg_attribute a
                WHERE a.attrelid = to_regclass(quote_ident(%s)) AND a.attname = %s AND NOT a.attisdropped
            ''', (d.sql_type, table.ec, d.name))
            row = cur.fetchone()
            if row is None:
                continue

            if not row['matches']:
                raise ValueError(
                    f"{table.ec}.{d.name} is {row['existing']} but its schema member is now {d.sql_type}; "
                    f"drop the column (ALTER TABLE {table.ec} DROP COLUMN \"{d.name}\") and rerun setup"
                )

def warn_table_mismatch(cur, tables: dict[str, LogTable], log_codes_file: pathlib.Path):
    '''Warn about event codes with a table in the database but not in ``tables``, or the reverse

    ``tables`` comes from this host's ``log_codes_file`` and schemas, which can be older or newer than the tree
    ``xtelemdb setup`` last ran from.  Records for a code missing on either side are not stored.
    '''
    # partitions of the legacy telem table share the prefix, so skip them
    cur.execute('''
        SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = current_schema() AND c.relkind IN ('r', 'p') AND NOT c.relispartition
          AND (c.relname LIKE 'telem\\_%%' OR c.relname = ANY(%s))
    ''', (list(tables),))
    in_db = {row['relname'] for row in cur}

    only_db = sorted(in_db - tables.keys())
    if only_db:
        log.warning(f"Tables {only_db} have no event code in {log_codes_file}; their records will be skipped "
                    f"until this host's source tree is updated")

    only_local = sorted(tables.keys() - in_db)
    if only_local:
        log.warning(f"Event codes {only_local} from {log_codes_file} have no table in the database; their inserts "
                    f"will fail until xtelemdb setup is rerun from a tree that has them")
