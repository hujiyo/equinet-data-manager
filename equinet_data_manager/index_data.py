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
    python -m equinet_data_manager.index_data --prune          # 删除不在清单/本次代码里的指数
    python -m equinet_data_manager.index_data --full --prune   # 重拉后再清理

## 清理与校验范围

`--full` 只表示「忽略库内进度、从起点重拉」，**不删除**库里其它指数代码：
它曾经顺带删除不在 `INDEX_REGISTRY ∪ --codes` 的代码，等于本次更新静默丢掉
自建指数。清理改为显式 `--prune`（与 `--full` 独立、可组合），删除时同步删除
对应 `index_meta` 行并打印代码与行数。

校验集合同样按请求范围走：非 full 时校验 `requested ∪ (INDEX_REGISTRY ∩ 库内已有)`，
不会因为库里留着一个过期自建指数就让每轮永远失败；full 才校验清理后库内全部代码。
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

# 逐只校验的容忍窗口：指数最新日期允许比 stock_daily 最新日期落后的交易日数。
# 源端指数与个股的收盘入库时间有先后，0 天会把正常的同日延迟判成过期。
INDEX_MAX_LAG_TRADING_DAYS = 5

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


def _freshness_clock(db: DatabaseManager):
    """(stock_daily 最新日期, 允许落后到的阈值日期)。

    阈值 = 最新日期往回数 `INDEX_MAX_LAG_TRADING_DAYS` 个交易日；交易日历不足
    该窗口时取库内最早日期。只读 `stock_daily` 的日期列，不碰行情值。
    """
    dates = [r[0] for r in db._conn.execute(
        'SELECT DISTINCT date FROM stock_daily ORDER BY date')]
    if not dates:
        return None, None
    pos = max(len(dates) - 1 - INDEX_MAX_LAG_TRADING_DAYS, 0)
    return dates[-1], dates[pos]


def validate_indices(db: DatabaseManager, codes) -> tuple:
    """逐只校验指数行情，返回 (通过只数, 问题明细列表)。

    每只都必须：行数 > 0、日期无重复、最新日期不落后于个股数据的最新交易日
    超过 `INDEX_MAX_LAG_TRADING_DAYS`。任何一只不满足都说明「指数表」整体不可用，
    不能因为本轮有一两只拉到数据就登记 fresh。
    """
    stock_last, threshold = _freshness_clock(db)
    if threshold is None:
        return 0, ['stock_daily 为空，无法判定指数最新日期是否落后（先更新个股行情）']

    ok = 0
    problems = []
    for code in codes:
        df = db.get_index_data(code)
        n_rows = len(df)
        if n_rows == 0:
            problems.append(f'{code}: 0 行（未入库）')
            continue
        dates = df['date'].astype('int64')
        n_unique = int(dates.nunique())
        latest = int(dates.max())
        if n_unique != n_rows:
            problems.append(f'{code}: {n_rows} 行只有 {n_unique} 个不同日期（日期重复）')
            continue
        if latest < threshold:
            problems.append(
                f'{code}: 最新日期 {latest} 落后于 stock_daily 最新日期 {stock_last} '
                f'的 {INDEX_MAX_LAG_TRADING_DAYS} 个交易日窗口（阈值 {threshold}）')
            continue
        ok += 1
    return ok, problems


def cleanup_removed_indices(db: DatabaseManager, keep_codes) -> list:
    """删除不在 `keep_codes` 里的指数行情与名称（`--prune` 用）。

    清单来自包内 `INDEX_REGISTRY` 加上本轮显式 `--codes` 的代码：后者是调用方
    明确要求入库的，不能刚写进去就被当成「已下架」删掉。只有名称没有行情的
    空壳（index_meta 遗留在 index_daily 清空之后）也一并清理。

    返回 `[(code, 行数), ...]`，行数为 0 表示只删了 meta 行。
    """
    keep = set(keep_codes)
    existing = set(db.get_index_codes()) | set(db.get_index_names())
    removed = []
    for code in sorted(existing - keep):
        n = db._conn.execute('SELECT COUNT(*) FROM index_daily WHERE index_code=?',
                             (code,)).fetchone()[0]
        db._conn.execute('DELETE FROM index_daily WHERE index_code=?', (code,))
        db._conn.execute('DELETE FROM index_meta WHERE index_code=?', (code,))
        removed.append((code, n))
    if removed:
        db._conn.commit()
    return removed


def _codes_to_validate(db: DatabaseManager, requested, full: bool) -> list:
    """本轮该校验哪些指数代码。

    非 full：`requested` 加**库内实际存在**的默认清单代码。不能把「库里所有
    指数代码」都拿来校验：一个过期自建指数会让整轮永远失败，而本轮根本没请求它。
    full：清理后库内全部代码加 requested —— 全量重拉的语义就是覆盖整张表。
    """
    existing = set(db.get_index_codes())
    registry = {c for c, _ in INDEX_REGISTRY}
    if full:
        return sorted(existing | set(requested))
    return sorted(set(requested) | (registry & existing))


def update_indices(db: DatabaseManager, codes=None, start: str = None,
                   full: bool = False, prune: bool = False,
                   backup: bool = False) -> dict:
    """增量（或全量）更新指数行情，返回 {ok, failed, rows, problems, pruned}。

    `full` 从 `start`（默认 DEFAULT_START）重拉；否则从库里每只指数的最新日 +1 起拉。
    `prune` 独立生效：删除不在 `INDEX_REGISTRY ∪ --codes` 里的代码（同步删 meta）。
    `ok` 是**逐只校验通过**的只数，不是「拉到数据」的只数；`problems` 是缺失/过期明细。
    """
    import baostock as bs

    requested = list(codes) if codes else [c for c, _ in INDEX_REGISTRY]
    end_date = bs_date(latest_closed_trading_date())

    if backup:
        db.backup_database()

    _login(bs)
    failed, rows_written = [], 0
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
                continue

            df = _normalize(pd.DataFrame(raw, columns=rs.fields))
            written = db.upsert_index_data(code, df)
            db.upsert_index_meta(code, name)
            rows_written += written
            print(f'[{i}/{len(requested)}] {code} {name}: {query_start}~{end_date} '
                  f'写入 {written} 行（源端返回 {len(df)} 行）')
    finally:
        bs.logout()

    if any(db.gate_stats.values()):
        db.report_gate_stats()

    pruned = []
    if prune:
        keep = {c for c, _ in INDEX_REGISTRY} | set(requested)
        pruned = cleanup_removed_indices(db, keep)
        if pruned:
            total_rows = sum(r[1] for r in pruned)
            print(f'[清理] --prune：删除 {len(pruned)} 个不在清单/本次代码里的指数'
                  f'（{total_rows:,} 行）并同步删除 index_meta：'
                  + '、'.join(f'{c}({cnt}行)' for c, cnt in pruned))
        else:
            print('[清理] --prune：库里没有不在清单/本次代码里的指数代码')

    # 校验范围：非 full 只校验本轮请求 + 库内实际存在的默认清单代码；
    # full 校验清理后库内全部代码（没有 --prune 就包含所有遗留代码）。
    validate_codes = _codes_to_validate(db, requested, full)
    ok, problems = validate_indices(db, validate_codes)
    if problems:
        print(f'[校验] 缺失或过期 {len(problems)} 只：')
        for p in problems:
            print(f'  {p}')
    else:
        print(f'[校验] 通过 {ok} 只：行数>0、日期不重复、最新日期在 '
              f'{INDEX_MAX_LAG_TRADING_DAYS} 个交易日窗口内')

    # 只有「拉取无失败 + 逐只校验全过」才登记新鲜度：任何一只缺失/过期时登记
    # fresh 会让训练门禁把不完整的指数表当成可用数据。
    if not failed and not problems:
        # rows 只记实际写入行数（源端返回行会被门禁剔除、重复日期会被 upsert 合并）。
        provenance.record(db.db_path, key=provenance.KEY_INDEX,
                          scope=f'{ok} 只指数' + ('（全量重拉）' if full else ''),
                          rows=rows_written,
                          detail=f'ok={ok} 只 / 缺失或过期 0 只')
    else:
        print(f'[provenance] 未登记 {provenance.KEY_INDEX}：'
              f'ok={ok} 只 / 缺失或过期 {len(problems)} 只'
              f' / 拉取失败 {len(failed)} 只')
    return {'ok': ok, 'failed': failed, 'rows': rows_written,
            'problems': problems, 'pruned': pruned}


def main(argv=None):
    _default = DEFAULT_DB
    parser = argparse.ArgumentParser(description='更新大盘指数行情')
    parser.add_argument('--db', default=_default, help='数据库路径')
    parser.add_argument('--codes', nargs='+', default=None,
                        help='指数代码（baostock 形式，如 sh.000001）；缺省为默认清单')
    parser.add_argument('--start', default=None,
                        help=f'全量起点 YYYY-MM-DD（默认 {DEFAULT_START}）')
    parser.add_argument('--full', action='store_true',
                        help='忽略库内进度，从起点重拉（不删除其它代码）')
    parser.add_argument('--prune', action='store_true',
                        help='删除不在 INDEX_REGISTRY ∪ --codes 里的 index_daily 并同步删除 index_meta')
    parser.add_argument('--backup', action='store_true', help='更新前备份数据库（库有 6GB，默认不做）')
    args = parser.parse_args(argv)

    with DatabaseManager(args.db) as db:
        result = update_indices(db, codes=args.codes, start=args.start,
                                full=args.full, prune=args.prune, backup=args.backup)

    print(f'完成：通过逐只校验 {result["ok"]} 只指数，写入 {result["rows"]} 行')
    if result['pruned']:
        print(f'清理：删除 {len(result["pruned"])} 个代码')
    if result['failed']:
        print(f'失败：{", ".join(result["failed"])}')
    if result['problems']:
        print(f'缺失或过期 {len(result["problems"])} 只')
    if result['failed'] or result['problems']:
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
