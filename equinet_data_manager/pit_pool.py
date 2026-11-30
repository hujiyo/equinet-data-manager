"""
Point-in-Time 股票池（修正幸存者偏差与前视偏差）

问题背景：
原 `select.py` 用「最新一天」的市值与 ST 状态筛一次，把结果套用到 2010-2026 全历史，
导致池里只剩「活到今天、今天市值仍在区间内、今天不是 ST」的股票。两种偏差混在一起：

- **幸存者偏差**：退市/长停的股票整只消失，模型从未见过它们（实测约 190 只，8.2%）
- **前视偏差**：用今天的市值/ST 状态去决定十年前该不该看某只股票
  （实测约 646 只市值口径 + 169 只 ST 口径）

> ⚠️ 报告里「仅 PIT 有 N 只 = 44.7%」这种写法把两种偏差混成了一个数，会造成误判
> （例如以为该优先补 ST 历史，实际上市值前视是大头）。main() 里已经把两者拆开打印。

本模块的做法：
- 逐日重算流通市值： market_cap(t) = amount(t) * 100 / exchange(t)
- 逐日判定是否满足筛选条件（前缀 / 市值区间 / 当日可交易 / **当日非 ST**）
- 只输出**满足条件的连续区间**（interval），而不是逐日打标
  → 表体量小，下游 JOIN 一天到位
- 退市股不会被剔除：它只在自己的存续期内属于池，之后自动退出

ST 判定来自 `stock_status.is_st`（逐日外部事实，见 fetch_status.py）。
该表不存在时**直接拒绝运行**，不做「没有 ST 信息也照跑」的降级 ——
降级的结果就是把「当时是 ST」的股票当成正常股票放进池里。

产出表 pool_membership：
    (stock_code, start_date, end_date, market_cap_median, reason)
    end_date = 99999999 表示「其数据末段仍符合条件」（注：退市股若在退市前仍符合条件，
    也会被记为 99999999。这一列只用于 downstream 的日期区间 JOIN，不要拿它判断
    「今天该选谁」）

用法：
    python -m equinet_data_manager.pit_pool --write
    python -m equinet_data_manager.pit_pool --min-run-days 60 --write
    python -m equinet_data_manager.pit_pool --write --force   # 显式写入不完整的池
"""

import argparse
import os
import sqlite3
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .contract import (  # noqa: E402
    DEFAULT_DB, MAX_WORKERS, MARKET_CAP_MIN, MARKET_CAP_MAX, VALID_STOCK_PREFIXES,
)
from . import provenance  # noqa: E402

OPEN_ENDED = 99999999

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS pool_membership (
    stock_code        TEXT    NOT NULL,
    start_date        INTEGER NOT NULL,
    end_date          INTEGER NOT NULL,
    market_cap_median REAL,
    reason            TEXT,
    updated_at        TEXT    DEFAULT (datetime('now')),
    PRIMARY KEY (stock_code, start_date)
);
CREATE INDEX IF NOT EXISTS idx_membership_span ON pool_membership (start_date, end_date);
"""

# 市值估算的滑动窗口（交易日）
MC_ROLL_WINDOW = 21
MC_FFILL_LIMIT = 250          # 停牌最多回填 250 个交易日
MC_SANITY_MAX = 5e12          # 5 万亿，超过视为估算失败

# 因无逐日状态被保守丢弃的股票占比上限。超过它说明 ST 过滤已经不可信：
# 池里缺的可能恰恰是当时是 ST 的那部分股票，而这正是 PIT 池要修正的偏差。
NO_STATUS_MAX_RATIO = 0.01
# 完整性还有两条逐股判据（不设比例阈值，出现即不完整）：
#   - stock_status 最大日期 < stock_daily 最大日期（尾部被分页/中断截断）；
#   - stock_status.is_st 存在 NULL（那些日期不能断言「非 ST」）。
# 它们不会让整只股票消失，但会让该股尾部/部分日期失去状态判定，所以必须挡写入。


def _pit_one(args):
    """单只股票的 PIT 判定，返回 `(code, runs, tail_gap, n_is_st_null)`。

    入池条件（全部必须**在该日**成立）：
      1. 代码前缀在有效范围内
      2. 当日可交易（volume>0 且 amount>0）
      3. 当日**不是 ST**（来自 stock_status.is_st，逐日外部事实）
      4. 21 日滚动中位数估算的流通市值落在 [min_cap, max_cap]

    条件 3 曾经缺失：那时 PIT 池只判市值与可交易性，会把「当时是 ST」的股票
    当成正常股票放进历史池 —— 那不是修偏差，是把一种偏差换成另一种。

    `tail_gap`：该股 `stock_status` 最大日期 < `stock_daily` 最大日期时返回
    `(daily_max, status_max)`；它表示状态段在尾部被截断（例如分页失败），
    即使该股仍有部分区间也属于不完整输入。`n_is_st_null`：落在行情日期范围内、
    `is_st` 为 NULL 的状态行数 —— 这些日期**不能**被当成非 ST 放行。
    """
    db_path, stock_code, min_cap, max_cap, prefixes, min_run = args
    try:
        con = sqlite3.connect(f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
        df = pd.read_sql_query(
            "SELECT date, amount, exchange, volume FROM stock_daily "
            "WHERE stock_code = ? ORDER BY date ASC",
            con, params=(stock_code,)
        )
        st = pd.read_sql_query(
            "SELECT date, tradestatus, is_st FROM stock_status "
            "WHERE stock_code = ? ORDER BY date ASC",
            con, params=(stock_code,)
        )
        con.close()
        if df.empty:
            return stock_code, [], None, 0

        # 前缀过滤（不满足则该股永不入池）
        if prefixes and not any(stock_code.startswith(p) for p in prefixes):
            return stock_code, [], None, 0

        if st.empty:
            # 没有逐日状态 → 无法执行 ST 过滤。**保守丢弃**：
            # 宁可这只股票不进池，也不要把「可能是 ST」的股票混进来
            # （这正是原实现缺少 ST 判定时犯的错）。
            return stock_code, [(-3, -3, 0.0, 'no_status')], None, 0

        dates_arr = df['date'].values
        daily_max = int(dates_arr[-1])
        status_max = int(st['date'].max())
        tail_gap = (daily_max, status_max) if status_max < daily_max else None

        # 按日期对齐外部状态（外部表可能含库外日期，stock_daily 也可能有库外缺口）
        st = st.set_index('date')
        is_st_series = st['is_st'].reindex(dates_arr)
        is_st_known = is_st_series.notna().values
        is_st = is_st_series.fillna(0).values.astype(bool)
        st_tradable = st['tradestatus'].reindex(dates_arr).fillna(0).values.astype(bool)
        in_range_mask = (st.index.values >= int(dates_arr.min())) & \
                        (st.index.values <= daily_max)
        n_is_st_null = int(st.loc[in_range_mask, 'is_st'].isna().sum())

        # --- 逐日流通市值 ---
        amount = df['amount'].values.astype(np.float64)
        exch = df['exchange'].values.astype(np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            mc = np.where((exch > 0) & (amount > 0), amount * 100.0 / exch, np.nan)
        mc = np.where(mc > MC_SANITY_MAX, np.nan, mc)

        # 停牌/换手率为 0 的日期用前值回填，再做滚动中位数平滑
        mc_s = pd.Series(mc).ffill(limit=MC_FFILL_LIMIT)
        mc_smooth = mc_s.rolling(MC_ROLL_WINDOW, min_periods=3).median()

        # --- 逐日判定 ---
        tradable = (df['volume'].values > 0) & (amount > 0)
        in_range = (mc_smooth.values >= min_cap) & (mc_smooth.values <= max_cap)
        # is_st 未知（NULL 或外部状态缺该日）的日期不能断言「非 ST」，按不可入池处理。
        eligible = tradable & st_tradable & is_st_known & ~is_st & in_range

        # --- 连续区间 ---
        dates = df['date'].values
        runs = []
        i = 0
        n = len(eligible)
        while i < n:
            if not eligible[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and eligible[j + 1]:
                j += 1
            if (j - i + 1) >= min_run:
                med = float(np.nanmedian(mc_smooth.values[i:j + 1]))
                runs.append((int(dates[i]), int(dates[j]), med))
            i = j + 1

        # 最后一段若延伸到数据末尾，视为「存续至今」
        if runs and runs[-1][1] == int(dates[-1]):
            s, e, med = runs[-1]
            runs[-1] = (s, OPEN_ENDED, med)

        out = [(s, e, med, f'cap∈[{min_cap/1e8:.0f}亿,{max_cap/1e8:.0f}亿] 且非ST')
               for s, e, med in runs]
        return stock_code, out, tail_gap, n_is_st_null
    except Exception as e:
        return stock_code, [(-1, -1, 0.0, f'error: {e}')], None, 0


def main():
    ap = argparse.ArgumentParser(description='生成 Point-in-Time 股票池')
    ap.add_argument('--db', default=DEFAULT_DB)
    ap.add_argument('--write', action='store_true')
    ap.add_argument('--force', action='store_true',
                    help='池不完整时仍写入（显式兜底：写库并登记，detail 标记「不完整」）')
    ap.add_argument('--min-run-days', type=int, default=60,
                    help='连续满足条件不足该天数的片段丢弃（默认 60）')
    ap.add_argument('--workers', type=int, default=MAX_WORKERS,
                    help=f'并行度（默认 {MAX_WORKERS}）')
    args = ap.parse_args()

    db_path = os.path.abspath(args.db)
    # 准入口径来自 contract（与训练配置同源），不再 import src.config ——
    # 那会连带引入 torch，破坏「离线维护工具可在无 torch 环境运行」的约束。
    min_cap = MARKET_CAP_MIN
    max_cap = MARKET_CAP_MAX
    prefixes = VALID_STOCK_PREFIXES

    con = sqlite3.connect(f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
    codes = [r[0] for r in con.execute('SELECT DISTINCT stock_code FROM stock_daily ORDER BY stock_code')]
    try:
        n_status = con.execute('SELECT COUNT(DISTINCT stock_code) FROM stock_status').fetchone()[0]
    except sqlite3.OperationalError:
        con.close()
        print('✗ stock_status 表不存在 —— PIT 池需要逐日 isST 才能排除「当时是 ST」的股票。')
        print('  先跑：python -m equinet_data_manager.fetch_status --fetch')
        sys.exit(1)
    con.close()
    if n_status < len(codes) * 0.95:
        print(f'✗ stock_status 只覆盖 {n_status:,}/{len(codes):,} 只，不足以做 ST 过滤。')
        print('  先补齐：python -m equinet_data_manager.fetch_status --fetch --only-missing')
        sys.exit(1)

    print(f'股票数={len(codes):,}  市值区间=[{min_cap/1e8:.0f}亿, {max_cap/1e8:.0f}亿]')
    print(f'前缀={prefixes}  最短区间={args.min_run_days} 天  并行度={args.workers}')
    print(f'ST 状态覆盖={n_status:,} 只（逐日 isST 已接入入池条件）')

    t0 = time.time()
    results = {}
    tail_gaps = []          # [(code, daily_max, status_max)]：状态段尾部被截断
    is_st_null = []         # [(code, NULL 行数)]：状态值缺失，不能断言非 ST
    with Pool(args.workers) as pool:
        tasks = [(db_path, c, min_cap, max_cap, prefixes, args.min_run_days) for c in codes]
        for i, (code, runs, tail_gap, n_is_st_null) in enumerate(
                pool.imap_unordered(_pit_one, tasks, chunksize=16), 1):
            results[code] = runs
            if tail_gap is not None:
                tail_gaps.append((code, tail_gap[0], tail_gap[1]))
            if n_is_st_null:
                is_st_null.append((code, n_is_st_null))
            if i % 1000 == 0:
                print(f'  进度 {i}/{len(codes)} ({i/len(codes)*100:.0f}%)')

    errs = [(c, r) for c, rs in results.items() for r in rs if r[0] == -1]
    no_status = [c for c, rs in results.items() if any(r[0] == -3 for r in rs)]
    rows = [(c, s, e, m, r) for c, rs in results.items() for (s, e, m, r) in rs if s > 0]

    elapsed = time.time() - t0
    print(f'\n耗时 {elapsed:.1f}s')
    print(f'入池股票数: {sum(1 for c, rs in results.items() if any(r[0] > 0 for r in rs)):,} / {len(codes):,}')
    print(f'区间总数:   {len(rows):,}')
    if no_status:
        print(f'[!] {len(no_status):,} 只因无逐日状态被保守丢弃（示例 {no_status[:5]}）')
    if tail_gaps:
        examples = '；'.join(f'{c}: 行情到 {d} / 状态到 {s}' for c, d, s in tail_gaps[:5])
        print(f'[!] {len(tail_gaps):,} 只状态尾部落后于行情（示例 {examples}'
              f'{f"；其余 {len(tail_gaps)-5:,} 只" if len(tail_gaps) > 5 else ""}）')
    if is_st_null:
        print(f'[!] {len(is_st_null):,} 只存在 is_st 为 NULL 的日期（示例 {is_st_null[:5]}）'
              ' —— 这些日期不按非 ST 放行')
    if errs:
        print(f'[!] 出错 {len(errs)} 只，示例: {errs[:3]}')

    # --- 池完整性判定：失败不能只看退出码为 0 ---
    # 计算出错 = 那只股票的区间根本算不出来；无状态丢弃 = 那只股票因为缺 ST
    # 事实被保守排除；状态尾部落后 = 有状态行但最大日期没跟上行情（分页截断的
    # 表现），它同样让该股部分日期失去 ST 判定。三者都让池缺块，而缺块正是
    # PIT 池要修正的偏差本身。
    incomplete_reasons = []
    if errs:
        incomplete_reasons.append(f'计算出错 {len(errs)} 只')
    ratio = len(no_status) / max(len(codes), 1)
    if ratio > NO_STATUS_MAX_RATIO:
        incomplete_reasons.append(
            f'无逐日状态被丢弃 {len(no_status)} 只'
            f'（{ratio * 100:.2f}% > {NO_STATUS_MAX_RATIO * 100:.0f}%）')
    if tail_gaps:
        incomplete_reasons.append(
            f'状态尾部落后行情 {len(tail_gaps)} 只'
            f'（stock_status.max < stock_daily.max）')
    if is_st_null:
        incomplete_reasons.append(
            f'is_st 缺失 {len(is_st_null)} 只（NULL 日期不能当作非 ST）')

    # --- 与旧池对比：这是偏差的量化（注意口径差异，见下方说明） ---
    con = sqlite3.connect(f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
    old = {r[0] for r in con.execute(
        "SELECT stock_code FROM stock_pool WHERE pool_type='selected' AND is_active=1")}
    late = dict(con.execute('SELECT stock_code, MAX(date) FROM stock_daily GROUP BY stock_code'))
    con.close()
    new = {c for c, rs in results.items() if any(r[0] > 0 for r in rs)}
    only_new = new - old
    # 把「仅 PIT 有」拆成两类，因为它们性质完全不同：
    #   已退市/长停 = 真·幸存者偏差；仍在交易 = 旧池「用今天的市值/ST 套历史」的前视偏差
    delisted = [c for c in only_new if late.get(c, 0) < 20250701]
    print(f'\n旧 selected 池: {len(old):,} 只')
    print(f'PIT 池覆盖:     {len(new):,} 只')
    print(f'  仅 PIT 有: {len(only_new):,} 只')
    print(f'    ├─ 数据已停止更新（退市/长停）→ **真·幸存者偏差**: {len(delisted):,} 只 '
          f'({len(delisted)/max(len(old),1)*100:.1f}% of 旧池)')
    print(f'    └─ 仍在交易 → 「用今天的市值/ST 套历史」的前视偏差: '
          f'{len(only_new)-len(delisted):,} 只')
    print(f'  仅旧池有(PIT 下从未符合条件): {len(old - new):,} 只')

    if incomplete_reasons:
        print('\n✗ PIT 池不完整：' + '；'.join(incomplete_reasons))
        if errs:
            print(f'  计算出错示例: {errs[:3]}')
        if no_status:
            print(f'  无状态丢弃示例: {no_status[:5]}')
        if tail_gaps:
            print(f'  尾部落后示例: {tail_gaps[:5]}')
        if is_st_null:
            print(f'  is_st NULL 示例: {is_st_null[:5]}')

    # 失败默认拒绝写入：旧池保持原样、不写新行、不登记 fresh，退出码 1。
    # --force 是唯一允许的兜底，且必须显式给出、写进 detail 让血缘可见。
    if incomplete_reasons and not (args.write and args.force):
        if args.write:
            print('✗ 默认拒绝写入：旧池未改动、未登记 fresh。'
                  '确需写入不完整的池请显式加 --force。')
        else:
            print('\n(未写入。加 --write 持久化 pool_membership)')
        sys.exit(1)

    if args.write:
        forced = bool(incomplete_reasons)
        if forced:
            print('\n⚠ 已用 --force 写入不完整的池')
        con = sqlite3.connect(db_path)
        try:
            con.executescript(SCHEMA_SQL)
            con.execute('DELETE FROM pool_membership')
            con.executemany(
                'INSERT OR REPLACE INTO pool_membership '
                '(stock_code, start_date, end_date, market_cap_median, reason) VALUES (?,?,?,?,?)',
                rows)
            detail = (f'入池股票={len(new)}只 区间={len(rows)}个 '
                      f'无状态丢弃={len(no_status)}只 出错={len(errs)}只 '
                      f'状态尾部落后={len(tail_gaps)}只 is_st缺失={len(is_st_null)}只')
            if forced:
                detail += (' 不完整(--force)：' + '；'.join(incomplete_reasons))
            provenance.record(key=provenance.KEY_POOL_PIT,
                              scope=(f'scope=all, {len(codes)} 只候选'
                                     f'{"（不完整 --force）" if forced else ""}'),
                              rows=len(rows), detail=detail, con=con)
            con.commit()
        finally:
            con.close()
        print(f'\n已写入 pool_membership: {len(rows):,} 行')
        print(f'provenance 已登记: {provenance.KEY_POOL_PIT}')
    else:
        print('\n(未写入。加 --write 持久化 pool_membership)')


if __name__ == '__main__':
    main()
