"""
SQLite 数据库管理模块

提供行情库的全部数据库操作：
- Schema 初始化和版本管理
- 行情数据的 CRUD 操作
- 股票池管理（all / selected）
- 股票元数据管理
- 数据库备份（SQLite 内置 backup API）

库位置由 `paths.DB_PATH` 决定（数据目录与代码目录分离）。
"""

import os
import sqlite3
import datetime
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .paths import DB_PATH, BACKUP_DIR


class DatabaseManager:
    """行情库管理器"""

    # 行情列：upsert 时允许覆盖
    MARKET_COLS = ('open', 'high', 'low', 'close', 'amount', 'volume', 'exchange', 'vwap')
    # 特征列：upsert 时保留原值，仅由 update_features() 修改
    FEATURE_COLS = ('m5', 'm10', 'm20', 'dif', 'dea', 'macd_hist', 'macd_hist_diff', 'bb_upper', 'bb_lower')

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS stock_daily (
        stock_code  TEXT    NOT NULL,
        date        INTEGER NOT NULL,
        open        REAL,
        high        REAL,
        low         REAL,
        close       REAL    NOT NULL,
        amount      REAL    DEFAULT 0.0,
        volume      REAL    DEFAULT 0.0,
        exchange    REAL    DEFAULT 0.0,
        vwap        REAL,
        m5          REAL,
        m10         REAL,
        m20         REAL,
        dif          REAL,
        dea          REAL,
        macd_hist    REAL,
        macd_hist_diff REAL,
        bb_upper     REAL,
        bb_lower    REAL,
        updated_at  TEXT    DEFAULT (datetime('now')),
        PRIMARY KEY (stock_code, date)
    );

    CREATE INDEX IF NOT EXISTS idx_daily_date ON stock_daily (date);

    -- 大盘指数行情。index_code 用带交易所前缀的形式（'sh.000001' / 'sz.399001'）：
    -- 个股表是裸 6 位码，'sh.000001'=上证指数 与 '000001'=平安银行 只差前缀，
    -- 裸码混用必然撞车，所以在主键层面就分开。
    CREATE TABLE IF NOT EXISTS index_daily (
        index_code  TEXT    NOT NULL,
        date        INTEGER NOT NULL,
        open        REAL,
        high        REAL,
        low         REAL,
        close       REAL    NOT NULL,
        preclose    REAL,
        volume      REAL    DEFAULT 0.0,
        amount      REAL    DEFAULT 0.0,
        pct_chg     REAL,
        updated_at  TEXT    DEFAULT (datetime('now')),
        PRIMARY KEY (index_code, date)
    );

    CREATE INDEX IF NOT EXISTS idx_index_daily_date ON index_daily (date);

    -- 指数的代码↔名称对应。名称来自数据源，不手写常量表。
    CREATE TABLE IF NOT EXISTS index_meta (
        index_code  TEXT PRIMARY KEY,
        index_name  TEXT NOT NULL,
        updated_at  TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS stock_pool (
        stock_code  TEXT    NOT NULL,
        pool_type   TEXT    NOT NULL,
        added_date  TEXT    DEFAULT (datetime('now')),
        is_active   INTEGER DEFAULT 1,
        PRIMARY KEY (stock_code, pool_type)
    );

    CREATE TABLE IF NOT EXISTS stock_metadata (
        stock_code      TEXT PRIMARY KEY,
        stock_name      TEXT,
        market          TEXT,
        is_st           INTEGER DEFAULT 0,
        market_cap      REAL,
        cap_updated_at  TEXT,
        updated_at      TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS schema_info (
        key   TEXT PRIMARY KEY,
        value TEXT
    );
    """

    _STOCK_DAILY_COLUMNS = ('date', 'open', 'high', 'low', 'close', 'amount', 'volume',
                            'exchange', 'vwap', 'm5', 'm10', 'm20', 'dif', 'dea',
                            'macd_hist', 'macd_hist_diff', 'bb_upper', 'bb_lower',
                            # 后复权列（见 adjust_factor.py）
                            'adj_factor', 'open_adj', 'high_adj', 'low_adj',
                            'close_adj', 'vwap_adj')

    def __init__(self, db_path=None, gate_enabled: bool = True):
        if db_path is None:
            db_path = self._default_db_path()
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        # 写入门禁：所有落库路径的**唯一收口**。
        # 放在这里而不是各个抓取函数里，是因为「守门员」只有在唯一入口才成立 ——
        # 历史上门禁挂在 update.py 的两条抓取路径上，而 check.py 的修复流程
        # 直接调 upsert_daily_data 就绕过去了（恰恰是最需要门禁的路径：修数据时）。
        self.gate_enabled = gate_enabled
        self.gate_stats = {'rejected': 0, 'stocks_hit': 0}
        self.init_schema()

    def _apply_gate(self, stock_code: str, df: pd.DataFrame, verbose: bool = True):
        """入库前剔除结构性非法行。返回清洗后的 df。"""
        if not self.gate_enabled or df is None or len(df) == 0:
            return df
        from .quality import gate_dataframe
        clean, dropped = gate_dataframe(df, stock_code)
        if dropped:
            self.gate_stats['rejected'] += len(dropped)
            self.gate_stats['stocks_hit'] += 1
            if verbose:
                sample = ', '.join(f"{i.date}({i.issue_type})" for i in dropped[:3])
                more = f' 等{len(dropped)}条' if len(dropped) > 3 else ''
                print(f'  [门禁] {stock_code} 剔除 {len(dropped)} 行非法数据: {sample}{more}')
        return clean

    def report_gate_stats(self) -> None:
        """汇总本轮门禁拦截量。**静默丢数据的机制必须可观测**，
        否则「门禁到底拦了多少行」永远是个问号（原实现只累加、从不读取）。"""
        r = self.gate_stats['rejected']
        if r:
            print(f'\n[门禁汇总] 共剔除 {r:,} 行非法数据（涉及 {self.gate_stats["stocks_hit"]:,} 只股票）')
        else:
            print('\n[门禁汇总] 本次无非法行被剔除')

    @staticmethod
    def _default_db_path():
        """默认库位置来自 paths.DB_PATH（数据目录与代码目录分离）。"""
        return DB_PATH

    def init_schema(self):
        self._conn.executescript(self.SCHEMA_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_info (key, value) VALUES (?, ?)",
            ('version', '1')
        )

        # 增量迁移：添加 MACD / BB 特征列
        existing_cols = {row[1] for row in self._conn.execute("PRAGMA table_info(stock_daily)")}
        for col in ('dif', 'dea', 'macd_hist', 'macd_hist_diff', 'bb_upper', 'bb_lower'):
            if col not in existing_cols:
                self._conn.execute(f"ALTER TABLE stock_daily ADD COLUMN {col} REAL")

        self._conn.commit()

    @contextmanager
    def transaction(self):
        """用 savepoint 实现原子多步操作。

        用法::

            with db.transaction():
                db.upsert_daily_data(..., auto_commit=False)
                compute_features_for_stock(db, ..., auto_commit=False)

        成功时 RELEASE（提交），异常时 ROLLBACK TO + RELEASE（撤销并清理）。
        """
        self._conn.execute("SAVEPOINT equinet_tx")
        try:
            yield
            self._conn.execute("RELEASE equinet_tx")
        except BaseException:
            self._conn.execute("ROLLBACK TO equinet_tx")
            self._conn.execute("RELEASE equinet_tx")
            raise

    # ==================== 行情数据写入 ====================

    def upsert_daily_data(self, stock_code: str, df: pd.DataFrame, auto_commit: bool = True) -> int:
        """将 DataFrame 格式的行情数据写入数据库（UPSERT），向量化构建。

        只更新行情列（open/close/volume 等），ON CONFLICT 时不覆盖已有的特征列。
        入库前经过**写入门禁**（见 `_apply_gate`）—— 这是全系统唯一的写入收口。

        Returns:
            实际写入的行数（被门禁剔除的不计）。调用方不关心时可忽略返回值。
        """
        df = self._apply_gate(stock_code, df)
        if df is None or len(df) == 0:
            if auto_commit:
                self._conn.commit()
            return 0

        all_cols = self.MARKET_COLS + self.FEATURE_COLS

        n = len(df)
        codes = [stock_code] * n
        dates = pd.to_numeric(df['date'], errors='coerce').astype(np.int64).tolist()

        col_data = {}
        for c in all_cols:
            if c in df.columns:
                arr = df[c].values.astype(np.float64)
                obj_arr = arr.astype(object)
                obj_arr[np.isnan(arr)] = None
                col_data[c] = obj_arr.tolist()
            else:
                col_data[c] = [None] * n

        records = list(zip(codes, dates,
                           *[col_data[c] for c in all_cols]))

        # ON CONFLICT 时只更新行情列，不覆盖特征列
        update_set = ', '.join(f"{c}=excluded.{c}" for c in self.MARKET_COLS)
        self._conn.executemany(
            f"INSERT INTO stock_daily (stock_code, date, {', '.join(all_cols)}) "
            f"VALUES (?, ?, {', '.join(['?'] * len(all_cols))}) "
            f"ON CONFLICT(stock_code, date) DO UPDATE SET {update_set}",
            records
        )
        if auto_commit:
            self._conn.commit()
        return n

    def bulk_upsert_daily(self, records: List[tuple], auto_commit: bool = True) -> int:
        """批量写入行情数据。records: [(stock_code, date, open, high, ...), ...]

        同样经过写入门禁。目前没有调用方，但保留门禁是为了让「收口唯一」
        成为结构事实 —— 而不是靠「恰好没人用这条路径」。
        """
        cols = ['stock_code', 'date'] + list(self.MARKET_COLS) + list(self.FEATURE_COLS)
        if self.gate_enabled and records:
            df = pd.DataFrame(list(records), columns=cols)
            kept = []
            for code, grp in df.groupby('stock_code', sort=False):
                kept.append(self._apply_gate(code, grp))
            df = pd.concat([k for k in kept if len(k)]) if any(len(k) for k in kept) \
                else df.iloc[0:0]
            records = list(df.itertuples(index=False, name=None))
            if not records:
                if auto_commit:
                    self._conn.commit()
                return 0

        placeholders = ', '.join(['?'] * len(cols))
        col_str = ', '.join(cols)
        update_set = ', '.join(f"{c}=excluded.{c}" for c in self.MARKET_COLS)
        self._conn.executemany(
            f"INSERT INTO stock_daily ({col_str}) VALUES ({placeholders}) "
            f"ON CONFLICT(stock_code, date) DO UPDATE SET {update_set}",
            records
        )
        if auto_commit:
            self._conn.commit()
        return len(records)

    def update_features(self, stock_code: str, feature_records: List[tuple], auto_commit: bool = True):
        """更新指定股票的衍生特征。
        feature_records: [(date, m5, m10, m20, dif, dea, macd_hist, macd_hist_diff, bb_upper, bb_lower), ...]"""
        self._conn.executemany(
            "UPDATE stock_daily SET m5=?, m10=?, m20=?, dif=?, dea=?, macd_hist=?, macd_hist_diff=?, bb_upper=?, bb_lower=? "
            "WHERE stock_code=? AND date=?",
            [(m5, m10, m20, dif, dea, macd_hist, macd_hist_diff, bb_upper, bb_lower, stock_code, date)
             for date, m5, m10, m20, dif, dea, macd_hist, macd_hist_diff, bb_upper, bb_lower in feature_records]
        )
        if auto_commit:
            self._conn.commit()

    def delete_daily_data(self, stock_code: str, start_date=None, end_date=None):
        """删除指定股票的行情数据"""
        if start_date and end_date:
            self._conn.execute(
                "DELETE FROM stock_daily WHERE stock_code=? AND date BETWEEN ? AND ?",
                (stock_code, start_date, end_date)
            )
        elif start_date:
            self._conn.execute(
                "DELETE FROM stock_daily WHERE stock_code=? AND date >= ?",
                (stock_code, start_date)
            )
        elif end_date:
            self._conn.execute(
                "DELETE FROM stock_daily WHERE stock_code=? AND date <= ?",
                (stock_code, end_date)
            )
        else:
            self._conn.execute("DELETE FROM stock_daily WHERE stock_code=?", (stock_code,))
        self._conn.commit()

    # ==================== 行情数据查询 ====================

    def get_stock_codes(self, pool_type=None) -> List[str]:
        """获取股票代码列表。pool_type='all'/'selected'/None(全部)"""
        if pool_type:
            cursor = self._conn.execute(
                "SELECT stock_code FROM stock_pool WHERE pool_type=? AND is_active=1 "
                "ORDER BY stock_code",
                (pool_type,)
            )
        else:
            cursor = self._conn.execute(
                "SELECT DISTINCT stock_code FROM stock_daily ORDER BY stock_code"
            )
        return [row[0] for row in cursor.fetchall()]

    def get_stock_data(self, stock_code: str, start_date=None, end_date=None,
                       columns=None, chronological=True) -> pd.DataFrame:
        """
        查询单只股票的行情数据

        Args:
            stock_code: 股票代码
            start_date: 起始日期(YYYYMMDD)，None 表示不限制
            end_date: 结束日期(YYYYMMDD)，None 表示不限制
            columns: 指定列名列表，None 表示全部列
            chronological: True=正序(旧→新)，False=倒序(新→旧)

        Returns:
            DataFrame，包含 date 列和请求的数据列
        """
        if columns:
            invalid = set(columns) - set(self._STOCK_DAILY_COLUMNS)
            if invalid:
                raise ValueError(f"Invalid column names: {invalid}")
            col_str = ', '.join(columns)
        else:
            col_str = ', '.join(self._STOCK_DAILY_COLUMNS)

        conditions = ["stock_code = ?"]
        params = [stock_code]

        if start_date is not None:
            conditions.append("date >= ?")
            params.append(start_date)
        if end_date is not None:
            conditions.append("date <= ?")
            params.append(end_date)

        order = "ASC" if chronological else "DESC"
        query = f"SELECT {col_str} FROM stock_daily WHERE {' AND '.join(conditions)} ORDER BY date {order}"

        return pd.read_sql_query(query, self._conn, params=params)

    def get_latest_date(self, stock_code: str) -> Optional[int]:
        """获取指定股票的最新交易日期"""
        cursor = self._conn.execute(
            "SELECT MAX(date) FROM stock_daily WHERE stock_code=?", (stock_code,)
        )
        result = cursor.fetchone()[0]
        return int(result) if result is not None else None

    def get_date_range(self, stock_code: str) -> Tuple[Optional[int], Optional[int]]:
        """获取指定股票的日期范围 (最早, 最新)"""
        cursor = self._conn.execute(
            "SELECT MIN(date), MAX(date) FROM stock_daily WHERE stock_code=?",
            (stock_code,)
        )
        row = cursor.fetchone()
        return (int(row[0]) if row[0] else None, int(row[1]) if row[1] else None)

    def get_stock_count(self, pool_type=None) -> int:
        """获取股票数量"""
        if pool_type:
            cursor = self._conn.execute(
                "SELECT COUNT(DISTINCT stock_code) FROM stock_pool WHERE pool_type=? AND is_active=1",
                (pool_type,)
            )
        else:
            cursor = self._conn.execute("SELECT COUNT(DISTINCT stock_code) FROM stock_daily")
        return cursor.fetchone()[0]

    def get_daily_row_count(self, stock_code: str) -> int:
        """获取指定股票的行情数据行数"""
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM stock_daily WHERE stock_code=?", (stock_code,)
        )
        return cursor.fetchone()[0]

    def get_all_latest_dates(self) -> Dict[str, int]:
        """获取所有股票的最新交易日期（批量，单次 SQL）"""
        cursor = self._conn.execute(
            "SELECT stock_code, MAX(date) FROM stock_daily GROUP BY stock_code"
        )
        return {row[0]: int(row[1]) for row in cursor.fetchall() if row[1] is not None}

    def get_latest_records_batch(self, stock_codes: List[str]) -> pd.DataFrame:
        """批量获取多只股票最新行情记录（amount, exchange），用于市值计算"""
        if not stock_codes:
            return pd.DataFrame()
        placeholders = ','.join(['?'] * len(stock_codes))
        query = (
            f"SELECT sd.stock_code, sd.amount, sd.exchange "
            f"FROM stock_daily sd "
            f"INNER JOIN ("
            f"  SELECT stock_code, MAX(date) as max_date "
            f"  FROM stock_daily WHERE stock_code IN ({placeholders}) "
            f"  GROUP BY stock_code"
            f") latest ON sd.stock_code = latest.stock_code AND sd.date = latest.max_date"
        )
        return pd.read_sql_query(query, self._conn, params=stock_codes)

    def get_stocks_missing_features(self, pool_type='selected') -> List[str]:
        """获取指定池中缺少特征（m5/m10/m20 或 MACD 或 BB）的股票"""
        cursor = self._conn.execute(
            "SELECT sp.stock_code FROM stock_pool sp "
            "JOIN stock_daily sd ON sp.stock_code = sd.stock_code "
            "WHERE sp.pool_type=? AND sp.is_active=1 "
            "AND (sd.m5 IS NULL OR sd.dif IS NULL OR sd.macd_hist_diff IS NULL OR sd.bb_upper IS NULL) "
            "GROUP BY sp.stock_code",
            (pool_type,)
        )
        return [row[0] for row in cursor.fetchall()]

    # ==================== 大盘指数行情 ====================
    #
    # 与个股行情分成两张表，理由有两条：
    # 1. 代码空间不同：个股裸 6 位码，指数用 'sh.000001' 这类带前缀码（见 SCHEMA_SQL 注释）。
    # 2. 列不同：指数没有换手率 / vwap / 复权，有前收和涨跌幅。硬塞进 stock_daily
    #    会让个股的所有派生规则（特征、复权、池、审计）多一层「这行其实不是股票」的判断。

    INDEX_COLUMNS = ('open', 'high', 'low', 'close', 'preclose',
                     'volume', 'amount', 'pct_chg')

    def _apply_index_gate(self, index_code: str, df: pd.DataFrame, verbose: bool = True):
        """指数行的写入门禁。规则与个股共用「点位自洽 / 非有限数」这一组
        （`quality.INDEX_HARD_RULES`），不套个股的停牌与 vwap 规则。"""
        if not self.gate_enabled or df is None or len(df) == 0:
            return df
        from .quality import gate_index_dataframe
        clean, dropped = gate_index_dataframe(df, index_code)
        if dropped:
            self.gate_stats['rejected'] += len(dropped)
            self.gate_stats['stocks_hit'] += 1
            if verbose:
                sample = ', '.join(f"{i.date}({i.issue_type})" for i in dropped[:3])
                more = f' 等{len(dropped)}条' if len(dropped) > 3 else ''
                print(f'  [门禁] {index_code} 剔除 {len(dropped)} 行非法指数行情: {sample}{more}')
        return clean

    def upsert_index_data(self, index_code: str, df: pd.DataFrame,
                          auto_commit: bool = True) -> int:
        """指数行情写入（UPSERT）。df 需含 date + `INDEX_COLUMNS`。"""
        df = self._apply_index_gate(index_code, df)
        if df is None or len(df) == 0:
            if auto_commit:
                self._conn.commit()
            return 0

        n = len(df)
        dates = pd.to_numeric(df['date'], errors='coerce').astype(np.int64).tolist()
        col_data = {}
        for c in self.INDEX_COLUMNS:
            arr = df[c].values.astype(np.float64)
            obj_arr = arr.astype(object)
            obj_arr[np.isnan(arr)] = None
            col_data[c] = obj_arr.tolist()

        records = list(zip([index_code] * n, dates,
                           *[col_data[c] for c in self.INDEX_COLUMNS]))
        update_set = ', '.join(f"{c}=excluded.{c}" for c in self.INDEX_COLUMNS)
        self._conn.executemany(
            f"INSERT INTO index_daily (index_code, date, {', '.join(self.INDEX_COLUMNS)}) "
            f"VALUES (?, ?, {', '.join(['?'] * len(self.INDEX_COLUMNS))}) "
            f"ON CONFLICT(index_code, date) DO UPDATE SET {update_set}",
            records
        )
        if auto_commit:
            self._conn.commit()
        return n

    def upsert_index_meta(self, index_code: str, index_name: str):
        """登记指数名称（代码↔名称，供下游项目识别）"""
        self._conn.execute(
            "INSERT INTO index_meta (index_code, index_name) VALUES (?, ?) "
            "ON CONFLICT(index_code) DO UPDATE SET "
            "index_name=excluded.index_name, updated_at=datetime('now')",
            (index_code, index_name)
        )
        self._conn.commit()

    def get_index_codes(self) -> List[str]:
        """已入库的指数代码（按代码排序；不含只有名称、没有行情的空壳）"""
        cursor = self._conn.execute(
            "SELECT DISTINCT index_code FROM index_daily ORDER BY index_code"
        )
        return [row[0] for row in cursor.fetchall()]

    def get_index_names(self) -> Dict[str, str]:
        """{index_code: index_name}"""
        cursor = self._conn.execute(
            "SELECT index_code, index_name FROM index_meta ORDER BY index_code"
        )
        return {row[0]: row[1] for row in cursor.fetchall()}

    def get_latest_index_date(self, index_code: str) -> Optional[int]:
        """指数最新行情日期"""
        row = self._conn.execute(
            "SELECT MAX(date) FROM index_daily WHERE index_code=?", (index_code,)
        ).fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def get_index_data(self, index_code: str, start_date=None, end_date=None,
                       chronological: bool = True) -> pd.DataFrame:
        """读取指数行情（date + INDEX_COLUMNS），与 `get_stock_data` 同参数风格"""
        conditions = ["index_code = ?"]
        params = [index_code]
        if start_date is not None:
            conditions.append("date >= ?")
            params.append(start_date)
        if end_date is not None:
            conditions.append("date <= ?")
            params.append(end_date)
        order = "ASC" if chronological else "DESC"
        query = (f"SELECT date, {', '.join(self.INDEX_COLUMNS)} FROM index_daily "
                 f"WHERE {' AND '.join(conditions)} ORDER BY date {order}")
        return pd.read_sql_query(query, self._conn, params=params)

    # ==================== 股票池管理 ====================

    def add_to_pool(self, stock_codes: List[str], pool_type: str, auto_commit: bool = True):
        """将股票添加到指定池"""
        records = [(code, pool_type) for code in stock_codes]
        self._conn.executemany(
            "INSERT OR IGNORE INTO stock_pool (stock_code, pool_type) VALUES (?, ?)",
            records
        )
        if auto_commit:
            self._conn.commit()

    def remove_from_pool(self, stock_codes: List[str], pool_type: str):
        """从指定池中移除股票"""
        for code in stock_codes:
            self._conn.execute(
                "UPDATE stock_pool SET is_active=0 WHERE stock_code=? AND pool_type=?",
                (code, pool_type)
            )
        self._conn.commit()

    def get_pool_stocks(self, pool_type: str) -> List[str]:
        """获取指定池中的活跃股票列表"""
        cursor = self._conn.execute(
            "SELECT stock_code FROM stock_pool WHERE pool_type=? AND is_active=1 ORDER BY stock_code",
            (pool_type,)
        )
        return [row[0] for row in cursor.fetchall()]

    def sync_pool(self, stock_codes: List[str], pool_type: str):
        """增量同步：将指定列表设为池的活跃成员，不在列表中的设为非活跃"""
        current = set(self.get_pool_stocks(pool_type))
        target = set(stock_codes)

        to_add = target - current
        to_remove = current - target

        if to_add:
            self.add_to_pool(list(to_add), pool_type)
        if to_remove:
            self.remove_from_pool(list(to_remove), pool_type)

        return len(to_add), len(to_remove)

    def clear_pool(self, pool_type: str):
        """清空指定池"""
        self._conn.execute("DELETE FROM stock_pool WHERE pool_type=?", (pool_type,))
        self._conn.commit()

    # ==================== 元数据管理 ====================

    def upsert_metadata(self, stock_code: str, **kwargs):
        """写入或更新单只股票的元数据"""
        if not kwargs:
            return
        cols = list(kwargs.keys())
        vals = [kwargs[c] for c in cols]
        col_str = ', '.join(cols)
        placeholder_str = ', '.join(['?'] * len(cols))
        update_str = ', '.join(f"{c}=excluded.{c}" for c in cols)

        self._conn.execute(
            f"INSERT INTO stock_metadata (stock_code, {col_str}) VALUES (?, {placeholder_str}) "
            f"ON CONFLICT(stock_code) DO UPDATE SET {update_str}",
            [stock_code] + vals
        )
        self._conn.commit()

    def batch_upsert_metadata(self, records: List[Dict]):
        """批量写入元数据"""
        if not records:
            return
        cols = [k for k in records[0].keys() if k != 'stock_code']
        col_str = ', '.join(cols)
        placeholder_str = ', '.join(['?'] * len(cols))
        update_str = ', '.join(f"{c}=excluded.{c}" for c in cols)
        rows = [([rec['stock_code']] + [rec.get(c) for c in cols]) for rec in records]
        self._conn.executemany(
            f"INSERT INTO stock_metadata (stock_code, {col_str}) VALUES (?, {placeholder_str}) "
            f"ON CONFLICT(stock_code) DO UPDATE SET {update_str}",
            rows
        )
        self._conn.commit()

    def get_metadata(self, stock_code: str) -> Optional[Dict]:
        """获取单只股票的元数据"""
        cursor = self._conn.execute(
            "SELECT * FROM stock_metadata WHERE stock_code=?", (stock_code,)
        )
        row = cursor.fetchone()
        if row is None:
            return None
        cols = [desc[0] for desc in cursor.description]
        return dict(zip(cols, row))

    # ==================== 备份 ====================

    def backup_database(self, backup_path=None) -> str:
        """使用 SQLite 内置 backup API 创建数据库备份（默认落到 paths.BACKUP_DIR）"""
        if backup_path is None:
            db_dir = Path(BACKUP_DIR)
            db_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = str(db_dir / f"equinet_{timestamp}.db")

        target_conn = sqlite3.connect(backup_path)
        try:
            self._conn.backup(target_conn)
        finally:
            target_conn.close()

        size_mb = os.path.getsize(backup_path) / 1024 / 1024
        print(f"✓ 数据库已备份到: {backup_path} ({size_mb:.1f} MB)")
        return backup_path

    # ==================== 统计信息 ====================

    def get_db_stats(self) -> Dict:
        """获取数据库统计信息"""
        stats = {}

        cursor = self._conn.execute("SELECT COUNT(*) FROM stock_daily")
        stats['total_rows'] = cursor.fetchone()[0]

        cursor = self._conn.execute("SELECT COUNT(DISTINCT stock_code) FROM stock_daily")
        stats['total_stocks'] = cursor.fetchone()[0]

        for pool_type in ['all', 'selected']:
            cursor = self._conn.execute(
                "SELECT COUNT(*) FROM stock_pool WHERE pool_type=? AND is_active=1",
                (pool_type,)
            )
            stats[f'{pool_type}_count'] = cursor.fetchone()[0]

        cursor = self._conn.execute(
            "SELECT COUNT(DISTINCT sd.stock_code) FROM stock_daily sd "
            "JOIN stock_pool sp ON sd.stock_code = sp.stock_code "
            "WHERE sp.pool_type='selected' AND sp.is_active=1 AND (sd.m5 IS NULL OR sd.dif IS NULL OR sd.macd_hist_diff IS NULL OR sd.bb_upper IS NULL)"
        )
        stats['stocks_missing_features'] = cursor.fetchone()[0]

        cursor = self._conn.execute("SELECT MIN(date), MAX(date) FROM stock_daily")
        row = cursor.fetchone()
        stats['date_range'] = (row[0], row[1])

        cursor = self._conn.execute("SELECT COUNT(DISTINCT index_code), COUNT(*) FROM index_daily")
        row = cursor.fetchone()
        stats['index_count'], stats['index_rows'] = row[0], row[1]
        cursor = self._conn.execute("SELECT MIN(date), MAX(date) FROM index_daily")
        row = cursor.fetchone()
        stats['index_date_range'] = (row[0], row[1])

        stats['db_size_mb'] = os.path.getsize(self.db_path) / 1024 / 1024

        return stats

    # ==================== 生命周期 ====================

    def close(self):
        conn = getattr(self, '_conn', None)
        if conn:
            conn.close()
            self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()
