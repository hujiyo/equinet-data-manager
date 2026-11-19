"""
大盘指数行情（index_daily / index_meta）

## 为什么单独一张表

个股表 `stock_daily` 用裸 6 位码（`'000001'` = 平安银行）。指数用裸码会和个股撞车
（`sh.000001` = 上证指数，`sz.000001` 恰好是平安银行），所以指数表主键是
**带交易所前缀的代码**（`'sh.000001'` / `'sz.399001'`），两张表在代码层面不可能混用。

## 数据源

指数只从 baostock 取：免费、限流宽松、一次查询就带 OHLC + 前收 + 成交量 + 成交额 +
涨跌幅。akshare 的指数接口在不同版本间字段名反复变，当交叉校验可以，当主源不稳。
个股源（`settings.DATA_SOURCE`）的切换不作用于指数 —— 两件事互不影响。

## 用法

    python -m equinet_data_manager.index_data                 # 增量补齐全部默认指数
    python -m equinet_data_manager.index_data --full          # 全量重拉（修补/首次）
    python -m equinet_data_manager.index_data --start 20050104 --full
    python -m equinet_data_manager.index_data --codes sh.000300 sz.399006
"""

import argparse
import datetime
import sys

import pandas as pd

from .contract import DEFAULT_DB
from .database import DatabaseManager
from .utils import bs_date, latest_closed_trading_date
from . import provenance

# 默认指数清单（9 只宽基）。入表的上限不限于此 —— --codes 可指定任意 baostock
# 指数代码（名称届时从数据源查；查不到就报错，不猜）。
#
# baostock 没有科创板指数（sh.000688 科创50 的 query_stock_basic 与历史查询都返回空），
# 所以清单里没有科创50；要补它得换源，属于另一件事。
# 另：sh.000852（中证1000）在源端缺 2011 全年 243 个交易日，是源的缺口，不是本仓库造成的。
INDEX_REGISTRY = (
    ('sh.000001', '上证指数'),
    ('sh.000016', '上证50'),
    ('sh.000300', '沪深300'),
    ('sh.000905', '中证500'),
    ('sh.000852', '中证1000'),
    ('sz.399001', '深证成指'),
    ('sz.399330', '深证100'),
    ('sz.399005', '中小100'),
    ('sz.399006', '创业板指'),
)

# index 的字段比个股少：没有 tradestatus / isST / turn / 估值（指数没有市盈率口径）
INDEX_FIELDS = 'date,open,high,low,close,preclose,volume,amount,pctChg'

# 默认起点与个股库对齐（个股库从 2010-01-01 起，见 update.py 的 fetch 起点）。
# 需要更长的指数历史（上证指数可追到 1990）就显式 --start。
DEFAULT_START = '2010-01-01'

_QUERY_TIMEOUT = 60


def _login(bs):
    """登录 baostock。失败立刻抛错——指数更新不能在没有会话的情况下继续。"""
    lg = bs.login()
    if lg.error_code != '0':
        raise RuntimeError(f'baostock 登录失败：{lg.error_msg}')
    # 与 update.py 同一个考虑：给底层 socket 设超时，防止源端限流时无限阻塞
    import baostock.common.context as bs_ctx
    if hasattr(bs_ctx, 'default_socket') and bs_ctx.default_socket is not None:
        bs_ctx.default_socket.settimeout(_QUERY_TIMEOUT)


def resolve_index_name(bs, index_code: str) -> str:
    """指数名称：默认清单里有就直接用，否则问数据源；两边都没有就报错。"""
    for code, name in INDEX_REGISTRY:
        if code == index_code:
            return name
    rs = bs.query_stock_basic(code=index_code)
    if rs.error_code == '0' and rs.next():
        return rs.get_row_data()[1]
    raise ValueError(
        f'{index_code} 不在默认清单里，数据源也查不到它的名称；'
        f'请把它加进 index_data.INDEX_REGISTRY 后重试')


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """日期转 YYYYMMDD 整数、数值列转 float（非法行交给写入门禁，不在抓数侧丢）。"""
    df = df.copy()
    df['date'] = df['date'].astype(str).str.replace('-', '', regex=False).astype(int)
    for col in ('open', 'high', 'low', 'close', 'preclose', 'volume', 'amount'):
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['pct_chg'] = pd.to_numeric(df['pctChg'], errors='coerce')
    return df[['date'] + list(DatabaseManager.INDEX_COLUMNS)]


def _next_start(last_date: int) -> str:
    """last_date+1 的 'YYYY-MM-DD'（数据源日期参数格式）"""
    d = datetime.datetime.strptime(str(last_date), '%Y%m%d') + datetime.timedelta(days=1)
    return d.strftime('%Y-%m-%d')


def update_indices(db: DatabaseManager, codes=None, start: str = None,
                   full: bool = False, backup: bool = False) -> dict:
    """增量（或全量）更新指数行情，返回 {ok, failed, rows}。

    `full` 从 `start`（默认 DEFAULT_START）重拉；否则从库里每只指数的最新日 +1 起拉。
    """
    import baostock as bs

    requested = list(codes) if codes else [c for c, _ in INDEX_REGISTRY]
    end_date = bs_date(latest_closed_trading_date())

    if backup:
        db.backup_database()

    _login(bs)
    ok, failed, rows_written = 0, [], 0
    try:
        for i, code in enumerate(requested, 1):
            try:
                name = resolve_index_name(bs, code)
            except ValueError as e:
                print(f'[{i}/{len(requested)}] {code}: {e}')
                failed.append(code)
                continue

            last = None if full else db.get_latest_index_date(code)
            query_start = _next_start(last) if last else (start or DEFAULT_START)
            if query_start > end_date:
                print(f'[{i}/{len(requested)}] {code} {name}: 已最新（{last}）')
                ok += 1
                continue

            rs = bs.query_history_k_data_plus(
                code, INDEX_FIELDS, start_date=query_start, end_date=end_date,
                frequency='d', adjustflag='3')
            if rs.error_code != '0':
                print(f'[{i}/{len(requested)}] {code} {name}: 拉取失败（{rs.error_msg}）')
                failed.append(code)
                continue

            raw = []
            while rs.error_code == '0' and rs.next():
                raw.append(rs.get_row_data())
            if not raw:
                print(f'[{i}/{len(requested)}] {code} {name}: 源端无新数据（{query_start}~{end_date}）')
                ok += 1
                continue

            df = _normalize(pd.DataFrame(raw, columns=rs.fields))
            written = db.upsert_index_data(code, df)
            db.upsert_index_meta(code, name)
            rows_written += written
            print(f'[{i}/{len(requested)}] {code} {name}: {query_start}~{end_date} '
                  f'写入 {written} 行（源端返回 {len(df)} 行）')
            ok += 1
    finally:
        bs.logout()

    if any(db.gate_stats.values()):
        db.report_gate_stats()

    if ok:
        provenance.record(db.db_path, key=provenance.KEY_INDEX,
                          scope=f'{ok} 只指数' + ('（全量重拉）' if full else ''),
                          rows=rows_written)
    return {'ok': ok, 'failed': failed, 'rows': rows_written}


def main(argv=None):
    _default = DEFAULT_DB
    parser = argparse.ArgumentParser(description='更新大盘指数行情')
    parser.add_argument('--db', default=_default, help='数据库路径')
    parser.add_argument('--codes', nargs='+', default=None,
                        help='指数代码（baostock 形式，如 sh.000001）；缺省为默认清单')
    parser.add_argument('--start', default=None,
                        help=f'全量起点 YYYY-MM-DD（默认 {DEFAULT_START}）')
    parser.add_argument('--full', action='store_true', help='忽略库内进度，从起点重拉')
    parser.add_argument('--backup', action='store_true', help='更新前备份数据库（库有 6GB，默认不做）')
    args = parser.parse_args(argv)

    with DatabaseManager(args.db) as db:
        result = update_indices(db, codes=args.codes, start=args.start,
                                full=args.full, backup=args.backup)

    print(f'完成：{result["ok"]} 只指数，写入 {result["rows"]} 行')
    if result['failed']:
        print(f'失败：{", ".join(result["failed"])}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
