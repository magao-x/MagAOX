import pathlib
import logging

import psycopg

import xconf
from ._base import BaseDbCommand
from ..log_tables import LogTable, check_derived_columns

log = logging.getLogger(__name__)

SETUP_SQL_PATH = pathlib.Path(__file__).parent / '..' / 'sql'

SETUP_SQL_FILES = ['setup_tables_and_indices.sql', 'setup_views.sql']

@xconf.config
class Setup(BaseDbCommand):
    '''Create tables and indices that are not already present in the configured database
    '''
    generate_only : bool = xconf.field(default=False, help="Whether to run the SQL generation from the flatlogs / flatbuffers schemata and output it")

    def generate_tables_sql(self, tables : dict[str, LogTable]):
        return "".join(table.create_sql() + '\n' for table in tables.values())

    def initialize(self, conn : psycopg.Connection, tables : dict[str, LogTable], telem_table_creation_sql : str):
        c = conn.cursor()
        with conn.transaction():
            check_derived_columns(c, tables)
            # log tables first, since the indices, functions, and views refer to them
            log.debug("Running log table creation SQL:\n\n" + telem_table_creation_sql + "\n\n")
            c.execute(telem_table_creation_sql)
            for sql_fpath in sorted(SETUP_SQL_PATH.glob('*.sql')):
                log.debug(f"Loading SQL from {sql_fpath}")
                init_sql = sql_fpath.read_text()
                if not len(init_sql.strip()):
                    log.debug(f"Skipping {sql_fpath} because it's empty")
                    continue
                log.debug("Running SQL:\n\n" + init_sql + "\n\n")
                c.execute(init_sql)

    def main(self):
        tables = self.log_tables()
        telem_table_creation_sql = self.generate_tables_sql(tables)
        if self.generate_only:
            print(telem_table_creation_sql)
            return
        for conn_name in self.databases:
            conn = self.databases[conn_name].connect()
            self.initialize(conn, tables, telem_table_creation_sql)
            log.info(f"Initialized {conn}")
        log.info("Success!")
