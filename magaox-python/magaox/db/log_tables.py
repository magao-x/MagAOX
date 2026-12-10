'''Per-event-code log tables with columns generated from the flatlogs schemas'''
import logging
import pathlib
from dataclasses import dataclass

import orjson
from psycopg import sql
from psycopg.types.json import Jsonb

from . import fbs_to_sql

log = logging.getLogger(__name__)

__all__ = [
    'LogTable',
    'load_log_tables',
]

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
    value = msg
    for key in col.path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]

    if value is None:
        return None

    if col.enum is not None:
        return [_enum_value(col.enum, v) for v in value] if isinstance(value, list) else _enum_value(col.enum, value)

    if col.sql_type == "JSONB":
        return Jsonb(value, dumps=orjson.dumps)

    return value

@dataclass
class LogTable:
    '''Table holding the records of one event code, with columns from that code's schema'''
    ec: str
    schema: fbs_to_sql.Schema
    columns: list[fbs_to_sql.Column]

    def create_sql(self) -> str:
        return fbs_to_sql.create_table_sql(self.ec, self.schema)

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

def load_log_tables(schema_folder: pathlib.Path, log_codes_file: pathlib.Path, extra_log_codes: list[str]) -> dict[str, LogTable]:
    '''Return a LogTable for every ``telem_*`` event code in ``log_codes_file``, plus those in ``extra_log_codes``'''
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
        tables[ec] = LogTable(ec, schema, fbs_to_sql.table_columns(schema))

    missing = set(extra_log_codes) - tables.keys()
    if missing:
        raise ValueError(f"Event codes {sorted(missing)} are not in {log_codes_file}")
    return tables
