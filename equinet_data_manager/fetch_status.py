"""
逐日交易状态与 ST 标记采集（tradestatus / isST）

## 为什么需要这张表

两个硬缺口，都堵在「不知道历史状态」上：

1. **PIT 池缺 ST 标记**。`pool_membership` 只判了市值与可交易性，
   于是它会把「当时是 ST」的股票当成正常股票放进历史池 —— 这不是修偏差，
   是把一种偏差换成另一种（见 pit_pool.py 的说明）。
   实测：`stock_metadata` 是**空表**，历史 ST 状态在库里根本不存在。

2. **4,763 行「停牌记录」无从定论**。库里 `amount=0/volume=0` 的行，
   到底是数据源噪声还是真实停牌日？门禁口径已统一为「拒收」（停牌不是 K 线），
   但存量该不该清，需要 `tradestatus` 这个外部事实来判定，而不是靠猜。

## 产出

`stock_status(stock_code, date, tradestatus, is_st)`

| 列 | 含义 |
|---|---|
| `tradestatus` | 1 = 正常交易，0 = 停牌 |
| `is_st` | 1 = ST，0 = 非 ST |

**存全量，不存「例外」**。用「缺少记录 = 默认可交易且非 ST」这种隐式约定
虽然省空间，但会让「这个日期根本没有状态数据」和「这个日期状态正常」变得无法区分 ——
正是这类隐式默认在过去制造了静默错误。

顺带得到 `MIN(date)` = 该股真实上市日（首日交易日），
可以用来把 IPO 豁免从「数据首日」这个近似换成事实判据。

## 用法

    python -m equinet_data_manager.fetch_status --fetch                # 全量（约 15 分钟）
    python -m equinet_data_manager.fetch_status --fetch --only-missing # 按股票水位线续拉
    python -m equinet_data_manager.fetch_status --fetch --codes-file c.txt  # 只补指定股票
    python -m equinet_data_manager.fetch_status --report               # 只读统计
    python -m equinet_data_manager.fetch_status --verify               # 与库内停牌行对照

## 失败语义

数据照常提交（已抓到的股票不因个别失败而丢弃），但只要有股票拉取失败、或本轮
负责的股票里 `stock_status` 最大日期落后其 `stock_daily` 最大日期超过
`TAIL_MAX_LAG_TRADING_DAYS`（1 个交易日），本次就**不登记** `stock_status`
的 provenance fresh —— 旧记录保留并随时间自然过期，命令以非零码退出。
尾部覆盖按交易日历往回数，周末与长假不算落后。

## 分页与增量

baostock 客户端内部每页 2000 行；内部翻页失败时 `next()` 静默返回 False（不抛错），
返回行数因此恰好停在 2000 的整数倍 —— 库里既有单次 4,323 行的股票，也有正好 2,000 行
就停住的股票。所以「页长 == 2000」必须按日期游标续查，「页长 < 2000」才是数据源真正耗尽。
`--only-missing` 只补齐已有股票的水位线之后的新日期，不再整只跳过。

## 内存与并发纪律

5,455 只 × 平均约 3,500 天的历史 ≈ 2,000 万行。两条硬约束：

1. **并行查、单写。** worker 只负责查询并把结果回传，父进程是唯一的写者。
   多进程同时写 SQLite 会撞 `database is locked` —— 实测**即使显式设了
   `busy_timeout = 30000` 也照样失败**（隐式 BEGIN 升级写锁时不受 busy 重试保护）。
   单写者天然无竞争，也不需要猜 SQLite 的锁语义。
2. **不在内存里攒。** 每 10 只股票一个任务（约 4 MB），worker 只驻一个分块。
   （对比 adjust_factor.py：每只股票只有几十行因子，攒在内存里无所谓；
   这里照抄那种写法会在 4 个 worker 里各堆 1~2 GB。）
"""

import argparse
import datetime
import os
import sqlite3
import sys
import time
from multiprocessing import Pool

from .contract import DEFAULT_DB, MAX_WORKERS
from . import provenance

# 起始日期。取库内最早日期（20100104）之前一年即可。
#
# ⚠️ 这里**可以**截断，与 adjust_factor.FACTOR_START = '1990-01-01' 的处理**故意不同**：
# 复权因子是**累计推导量**（k(d) 取决于「d 之前最近一次除权」），截断历史会让早期
# 日期推出错误的因子 —— 那边必须全历史。而 tradestatus / isST 是**逐日独立事实**，
# 今天的状态不依赖 1990 年的状态，截断不产生任何推导误差。
# 截断的代价只是失去 2009 年之前上市股票的真实上市日，而我们判断「是否 IPO 豁免」
# 只需要「库内序列首日是否等于真实上市日」——那些老股票的序列首日本来就是库起点。
STATUS_START = '2009-01-01'
FETCH_FIELDS = 'date,code,tradestatus,isST'
# 每个并行任务负责多少只股票。20 只 ≈ 10 万行 ≈ 8 MB（pickle 后），
# 保证 worker 内存只驻一个分块、父进程也只缓冲少量在途结果。
CHUNK = 20
# 单次查询的 socket 超时（秒）。数据源在连接半死时会「不返回也不断开」，
# socket 读无限阻塞 —— 不设超时的话，一个死连接就让 worker 永久挂起：
# 父进程的 imap 永远等不到这一片，整轮既不出进度也不提交，
# 表现是 worker 满载但零进展。
QUERY_TIMEOUT = 60
# baostock 客户端内部按 2000 行一页取数；内部翻页失败时 next() 静默返回 False（不抛错），
# 于是返回行数恰好停在 2000 的整数倍 —— 这不是「查完了」，而是分页被截断。
# 因此页长 == 2000 必须换日期游标续查，页长 < 2000 才是数据源真耗尽。
PAGE_LIMIT = 2000
# 翻页硬上限。历史上的股票最多约 6,000 个交易日，200 页（40 万行）远高于真实数据量；
# 真撞上说明游标没有前进，必须停下而不是无限重查。
MAX_PAGES = 200
# 尾部覆盖检查允许的落后交易日数。stock_status 是逐日事实，正常应覆盖到该股
# stock_daily 的最后一天；行情与状态入库时间有先后，容忍 1 个交易日。
# 落后超过它说明本轮的状态序列在尾部被截断（例如分页失败），不能登记 fresh。
TAIL_MAX_LAG_TRADING_DAYS = 1


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS stock_status (
    stock_code  TEXT    NOT NULL,
    date        INTEGER NOT NULL,
    tradestatus INTEGER,
    is_st       INTEGER,
    PRIMARY KEY (stock_code, date)
);
CREATE INDEX IF NOT EXISTS idx_status_code ON stock_status (stock_code);
"""

INSERT_SQL = ('INSERT OR REPLACE INTO stock_status '
              '(stock_code, date, tradestatus, is_st) VALUES (?,?,?,?)')


def ensure_schema(db_path: str) -> None:
    con = sqlite3.connect(db_path)
    try:
        con.executescript(SCHEMA_SQL)
        con.commit()
    finally:
        con.close()


def _int_or_none(v):
    """数据源的空值 → None，**不要填 0**。

    tradestatus 的 `0` 意思是「停牌」、is_st 的 `0` 意思是「非 ST」——
    两者都是**对一个我们并不知道的事实做了断言**。空值代表数据源没给这个字段，
    如实存 NULL 才对：下游（pit_pool 的 fillna(0)）本来就按 NULL 处理，
    但库里不该出现凭空捏造的状态值。
    """
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _to_bs_code(code: str) -> str:
    if code.startswith(('6', '9')):
        return f'sh.{code}'
    if code.startswith(('0', '3')):
        return f'sz.{code}'
    if code.startswith(('4', '8')):
        return f'bj.{code}'
    return code


def _date_key(value) -> int:
    """把 `'YYYY-MM-DD'` 或 `YYYYMMDD` 变成可比较的整数 `YYYYMMDD`"""
    s = str(value).replace('-', '').strip()[:8]
    return int(s)


def _int_to_date(value: int) -> str:
    """`YYYYMMDD` 整数 → `'YYYY-MM-DD'`"""
    return f'{value // 10000}-{value // 100 % 100:02d}-{value % 100:02d}'


def _next_date(value) -> str:
    """日期（`'YYYY-MM-DD'` 或 `YYYYMMDD`）的次日 → `'YYYY-MM-DD'`"""
    s = str(value).replace('-', '').strip()
    d = datetime.date(int(s[:4]), int(s[4:6]), int(s[6:8])) + datetime.timedelta(days=1)
    return d.isoformat()


def _collect_pages(fetch_page, start_date, end_date,
                   page_limit: int = PAGE_LIMIT, max_pages: int = MAX_PAGES):
    """按日期游标翻页，直到真正覆盖 `end_date` 或数据源确认没有更多行。

    `fetch_page(cursor_start)` 执行一次查询，返回 `(rows, last_date, ok)`：
      - `rows`      本页行（顺序即数据源顺序；可为空）
      - `last_date` 本页最大日期（`'YYYY-MM-DD'`）；空页时为 None
      - `ok`        False = 登录失效 / 查询异常，本次查询失败

    终止条件按优先级（与实现顺序一致：覆盖 `end_date` 的先判，再看是否不满一页）：
      1. `ok=False`                → 查询失败，coverage='failed'；
                                     此时 rows 是已抓到的**不完整**部分页，调用方必须丢弃
      2. 本页 0 行                  → 数据源耗尽，coverage='exhausted'
      3. `last_date >= end_date`    → 已覆盖到 end_date，coverage='complete'
      4. 本页行数 < page_limit      → 数据源真耗尽（内部翻页失败时才会停在 2000 的
                                     整数倍；不满一页说明后面确实没有行），coverage='exhausted'
      5. 页数达到 max_pages         → 游标未推进的硬护栏，coverage='page_limit'
    否则游标推进到 `last_date` 的次日继续。

    返回 `(rows, coverage, pages)`。`exhausted` 早于 `end_date` 通常是退市或没有更多
    营业日，属正常结束，与 `complete` 一样不是失败。
    """
    rows = []
    cursor = start_date
    pages = 0
    for pages in range(1, max_pages + 1):
        page, last_date, ok = fetch_page(cursor)
        if not ok:
            return rows, 'failed', pages
        if not page:
            return rows, 'exhausted', pages
        rows.extend(page)
        if last_date is None:
            raise ValueError('页面有行却没有最后日期，无法推进游标')
        if _date_key(last_date) >= _date_key(end_date):
            return rows, 'complete', pages
        if len(page) < page_limit:
            return rows, 'exhausted', pages
        cursor = _next_date(last_date)
    return rows, 'page_limit', pages


def _plan_status_queries(all_codes, have_max, end_date, only_missing: bool = False,
                         codes: list = None, start: str = STATUS_START):
    """按股票水位线规划每只股票的查询起点。

    `have_max` 是 `{stock_code: MAX(date)}`（整数 YYYYMMDD）；不在字典 = 库内没有该股记录。
    - 无记录的股票：起点 = `start`
    - 有记录的股票：起点 = `MAX(date)` 的次日；若已到 `end_date` 则跳过
    `only_missing=False` 时退化成全量：所有股票都从 `start` 开始。

    返回 `(plan, skipped_uptodate)`，plan 为 `[(code, 'YYYY-MM-DD')]`。
    """
    if codes is not None:
        base = [c for c in codes if str(c).isdigit()]
    else:
        base = [c for c in all_codes if c.isdigit()]
    if not only_missing:
        return [(c, start) for c in base], 0

    end_key = _date_key(end_date)
    plan, skipped = [], 0
    for code in base:
        m = have_max.get(code)
        if m is None:
            plan.append((code, start))
        elif m >= end_key:
            skipped += 1
        else:
            plan.append((code, _next_date(m)))
    return plan, skipped


def _status_tail_gaps(con: sqlite3.Connection, codes, calendar) -> list:
    """检查状态序列尾部是否覆盖到该股行情末端。

    判据是**逐股**比较 `MAX(stock_status.date)` 与 `MAX(stock_daily.date)`：
    状态最大日期若落后于行情最大日期超过 `TAIL_MAX_LAG_TRADING_DAYS` 个交易日，
    这只股票的 ST/停牌事实在尾部就是缺失的。只看「整只股票没有任何状态行」
    会漏掉「有状态但尾部被分页截断」的股票 —— 那正是只补到一半的表现。

    阈值按**该股行情最后一天在交易日历中的位置**往回数，不用自然日：
    周末与长假不是缺失。返回 `[(code, daily_max, status_max_or_None), ...]`。
    """
    pos = {d: i for i, d in enumerate(calendar)}
    gaps = []
    for code in codes:
        dmax = con.execute(
            'SELECT MAX(date) FROM stock_daily WHERE stock_code=?', (code,)).fetchone()[0]
        if dmax is None:
            continue
        smax = con.execute(
            'SELECT MAX(date) FROM stock_status WHERE stock_code=?', (code,)).fetchone()[0]
        i = pos.get(int(dmax))
        allowed = calendar[max(i - TAIL_MAX_LAG_TRADING_DAYS, 0)] if i is not None else int(dmax)
        if smax is None or int(smax) < allowed:
            gaps.append((code, int(dmax), None if smax is None else int(smax)))
    return gaps


def _fetch_chunk(args):
    """子进程：查一小批股票的状态，**只查不写**，把行回传给父进程。

    为什么不在 worker 里写库：多个进程同时写 SQLite 会撞
    `database is locked` —— 实测即使显式设了 `busy_timeout = 30000`
    也照样失败（隐式 BEGIN 升级写锁时不受 busy 重试保护）。
    改成「并行查、单写」：写入侧永远只有一个写者，无竞争；
    worker 只驻一个分块（<10 MB），父进程只缓冲在途结果。

    baostock 会话在长时间批量查询中途会失效（返回「用户未登录」），
    这里和 adjust_factor.py 一样内置自动重登 + 重试。
    """
    chunk, end_date = args
    import baostock as bs

    def do_login():
        for attempt in range(3):
            try:
                if bs.login().error_code == '0':
                    # 登录成功就给底层 socket 设超时，避免半死连接让读操作永久阻塞
                    import baostock.common.context as bs_ctx
                    if getattr(bs_ctx, 'default_socket', None) is not None:
                        bs_ctx.default_socket.settimeout(QUERY_TIMEOUT)
                    return True
            except Exception:
                pass
            time.sleep(1.5 * (attempt + 1))
        return False

    def do_reconnect():
        try:
            bs.logout()
        except Exception:
            pass
        time.sleep(1.0)
        return do_login()

    def make_fetch_page(code):
        """为一只股票构造 `fetch_page(cursor_start) → (rows, last_date, ok)`"""
        def fetch_page(cursor_start):
            for _ in range(4):
                try:
                    rs = bs.query_history_k_data_plus(
                        _to_bs_code(code), FETCH_FIELDS,
                        start_date=cursor_start, end_date=end_date,
                        frequency='d', adjustflag='3')
                except Exception as e:
                    rs, err = None, str(e)
                else:
                    err = rs.error_msg if rs.error_code != '0' else ''

                if rs is not None and rs.error_code == '0':
                    page = []
                    while rs.next():
                        r = rs.get_row_data()
                        page.append((code, int(r[0].replace('-', '')),
                                     _int_or_none(r[2]), _int_or_none(r[3])))
                    last = _int_to_date(max(r[1] for r in page)) if page else None
                    return page, last, True

                if '登录' in err or 'login' in err.lower():
                    if not do_reconnect():
                        return [], None, False
                else:
                    return [], None, False
            return [], None, False
        return fetch_page

    if not do_login():
        return [], [c for c, _ in chunk], [], []

    out, failed, complete, exhausted = [], [], [], []
    try:
        for code, start_date in chunk:
            if not code.isdigit():          # 跳过 __TEST__ 之类脏代码
                continue
            rows, coverage, _ = _collect_pages(make_fetch_page(code), start_date, end_date)
            if coverage in ('failed', 'page_limit'):
                # page_limit 说明游标没有推进，是异常而不是「查完了」
                failed.append(code)
                continue
            out.extend(rows)                # 空页表示该代码确无历史，不算失败
            (complete if coverage == 'complete' else exhausted).append(code)
    finally:
        try:
            bs.logout()
        except Exception:
            pass
    return out, failed, complete, exhausted


def fetch_status(db_path: str = DEFAULT_DB, workers: int = MAX_WORKERS,
                 end_date: str = None, only_missing: bool = False,
                 codes: list = None) -> dict:
    """拉取并写入逐日状态。

    Returns:
        {'rows': 写入行数, 'failed': 拉取失败的代码, 'tail_gaps': 尾部落后的股票,
         'recorded': 本次是否登记了 provenance}。
        失败或尾部覆盖不完整时**不登记** KEY_STATUS fresh：留旧记录让它自然过期，
        命令由 main() 以非零码退出；已写入的数据照常提交。
    """
    if end_date is None:
        end_date = datetime.datetime.now().strftime('%Y-%m-%d')

    ensure_schema(db_path)
    con = sqlite3.connect(f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
    all_codes = [r[0] for r in con.execute(
        'SELECT DISTINCT stock_code FROM stock_daily ORDER BY stock_code')]
    calendar = [r[0] for r in con.execute(
        'SELECT DISTINCT date FROM stock_daily ORDER BY date')]
    have_max = {}
    if only_missing:
        have_max = dict(con.execute(
            'SELECT stock_code, MAX(date) FROM stock_status GROUP BY stock_code'))
    con.close()

    if codes is not None:
        # 指定子集：一轮批量采集被中断或部分失败后，只补这几只，不必重拉全市场
        codes = [c for c in codes if str(c).isdigit()]
        print(f'指定股票: {len(codes):,} 只（跳过全市场枚举）')

    plan, skipped = _plan_status_queries(
        all_codes, have_max, end_date, only_missing=only_missing, codes=codes)
    if only_missing:
        print(f'按股票水位线续拉: 全库 {len(all_codes):,} 只, 已有记录 {len(have_max):,} 只, '
              f'待补新日期 {len(plan):,} 只, 已到 {end_date} 跳过 {skipped:,} 只')

    if not plan:
        print('没有需要拉取的股票，跳过')
        return {'rows': 0, 'failed': [], 'tail_gaps': [], 'recorded': False}

    # 注意：这里**不能**先 `DELETE FROM stock_status` 再联网拉取。
    # 拉全市场要 30~50 分钟，先清空的话，网络故障或用户 Ctrl-C 都会留下一张空表。
    # 改为每个分片只清掉「本片确实抓到的股票」再插入（见下方循环），
    # 抓失败的股票保留旧数据，任何时刻表里都有可用内容。

    chunks = [plan[i:i + CHUNK] for i in range(0, len(plan), CHUNK)]
    if only_missing:
        print(f'拉取 {len(plan):,} 只股票的逐日状态（起点按股票水位线，end={end_date}）')
    else:
        print(f'拉取 {len(plan):,} 只股票的逐日状态（{STATUS_START} ~ {end_date}）')
    print(f'并行度={workers}，每任务 {CHUNK} 只，共 {len(chunks):,} 个任务（并行查 / 单写）')

    t0 = time.time()
    total_rows, all_failed = 0, []
    n_complete = n_exhausted = 0
    con = sqlite3.connect(db_path, timeout=60)
    con.execute('PRAGMA synchronous = NORMAL')
    try:
        tasks = [(ch, end_date) for ch in chunks]
        with Pool(workers) as pool:
            for i, (rows, failed, complete, exhausted) in enumerate(
                    pool.imap_unordered(_fetch_chunk, tasks), 1):
                if rows:
                    if not only_missing:
                        # 只清本片确实抓到的股票，再插入 —— 失败的保留旧数据。
                        codes_in = sorted({r[0] for r in rows})
                        for j in range(0, len(codes_in), 900):   # 900 < SQLite 变量数上限
                            batch = codes_in[j:j + 900]
                            con.execute(
                                f'DELETE FROM stock_status WHERE stock_code IN '
                                f'({",".join("?" * len(batch))})', batch)
                    con.executemany(INSERT_SQL, rows)
                    total_rows += len(rows)
                all_failed.extend(failed)
                n_complete += len(complete)
                n_exhausted += len(exhausted)
                if i % 25 == 0:
                    con.commit()
                    done = min(i * CHUNK, len(plan))
                    print(f'  进度 {done:,}/{len(plan):,}  行 {total_rows:,}  '
                          f'失败 {len(all_failed):,}  耗时 {time.time()-t0:.0f}s')
        con.commit()

        # 统计与血缘登记都在**同一个写连接**上完成，再统一 commit：
        # 分开提交会让「数据已提交、血缘还是旧值」之间存在一个窗口，
        # 崩溃时留下新数据配旧血缘（selfcheck 据此判断新鲜度）。
        elapsed = time.time() - t0
        n_stock = con.execute('SELECT COUNT(DISTINCT stock_code) FROM stock_status').fetchone()[0]
        n_susp = con.execute('SELECT COUNT(*) FROM stock_status WHERE tradestatus=0').fetchone()[0]
        n_st = con.execute('SELECT COUNT(*) FROM stock_status WHERE is_st=1').fetchone()[0]

        # 覆盖率检查只针对本轮负责的股票：本轮没碰到的不该改变结论。
        tail_gaps = _status_tail_gaps(con, [c for c, _ in plan], calendar)
        recorded = not all_failed and not tail_gaps
        if recorded:
            provenance.record(db_path, key=provenance.KEY_STATUS,
                              scope=f'{n_stock} 只 / {STATUS_START}~{end_date}',
                              rows=total_rows,
                              detail=(f'停牌日 {n_susp}; ST 日 {n_st}; '
                                      f'完整 {n_complete}; 提前结束 {n_exhausted}; '
                                      f'失败 {len(all_failed)}'),
                              con=con)
            con.commit()
        # 失败时**不登记 fresh**：旧记录保留，让它按 source_max_date 自然过期。
    finally:
        con.close()

    print(f'\n耗时 {elapsed/60:.1f} 分钟  写入 {total_rows:,} 行  覆盖 {n_stock:,} 只')
    print(f'  完整覆盖 {n_complete:,} 只 / 提前结束 {n_exhausted:,} 只（数据源无更多行，通常是退市或已无营业日）')
    print(f'  停牌日 {n_susp:,} 行    ST 日 {n_st:,} 行')
    if tail_gaps:
        samples = '；'.join(
            f'{c}: 行情到 {d} / 状态到 {s}' for c, d, s in tail_gaps[:5])
        print(f'  [!] 尾部覆盖不足 {len(tail_gaps):,} 只（状态最大日期落后行情超过 '
              f'{TAIL_MAX_LAG_TRADING_DAYS} 个交易日）：{samples}'
              f'{f"；其余 {len(tail_gaps)-5:,} 只" if len(tail_gaps) > 5 else ""}')
    if all_failed:
        print(f'  [!] 拉取失败 {len(all_failed):,} 只，示例: {all_failed[:8]}')
        print('      （用 --only-missing 续拉）')

    if recorded:
        print(f'provenance 已登记: {provenance.KEY_STATUS}')
    else:
        print(f'✗ 本轮存在失败/尾部缺失（失败 {len(all_failed)} 只，尾部不足 '
              f'{len(tail_gaps)} 只），**未登记** {provenance.KEY_STATUS} fresh；'
              '旧记录保留，新鲜度会自然过期')
    return {'rows': total_rows, 'failed': all_failed,
            'tail_gaps': tail_gaps, 'recorded': recorded}


def report(db_path: str = DEFAULT_DB) -> None:
    con = sqlite3.connect(f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
    try:
        try:
            n = con.execute('SELECT COUNT(*) FROM stock_status').fetchone()[0]
        except sqlite3.OperationalError:
            print('stock_status 表不存在，先跑 --fetch')
            return
        print(f'stock_status 共 {n:,} 行，覆盖 '
              f'{con.execute("SELECT COUNT(DISTINCT stock_code) FROM stock_status").fetchone()[0]:,} 只')
        print(f'日期范围: {con.execute("SELECT MIN(date), MAX(date) FROM stock_status").fetchone()}')
        print(f'停牌日 {con.execute("SELECT COUNT(*) FROM stock_status WHERE tradestatus=0").fetchone()[0]:,}')
        st_stocks = con.execute(
            'SELECT COUNT(DISTINCT stock_code) FROM stock_status WHERE is_st=1').fetchone()[0]
        print(f'曾被 ST 的股票: {st_stocks:,} 只')
        print('\nST 天数最多的股票（前 10）:')
        for r in con.execute(
                'SELECT stock_code, COUNT(*) c FROM stock_status WHERE is_st=1 '
                'GROUP BY stock_code ORDER BY c DESC LIMIT 10'):
            print(f'  {r[0]}: {r[1]:,} 天')
    finally:
        con.close()


def verify(db_path: str = DEFAULT_DB) -> None:
    """用外部状态判定库里 4,763 行「停牌记录」的真实性质。

    结论会直接决定这批存量行是清理还是保留 —— 不靠猜。
    """
    con = sqlite3.connect(f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
    try:
        rows = con.execute(
            "SELECT sd.stock_code, sd.date, ss.tradestatus "
            "FROM stock_daily sd LEFT JOIN stock_status ss "
            "  ON ss.stock_code=sd.stock_code AND ss.date=sd.date "
            "WHERE sd.amount<=0 OR sd.volume<=0").fetchall()
    except sqlite3.OperationalError:
        print('stock_status 表不存在，先跑 --fetch')
        return
    finally:
        con.close()

    total = len(rows)
    susp = sum(1 for r in rows if r[2] == 0)
    tradable = sum(1 for r in rows if r[2] == 1)
    unknown = total - susp - tradable
    print(f'库内 amount<=0 或 volume<=0 的行: {total:,}')
    print(f'  外部状态为【停牌 tradestatus=0】: {susp:,}  ({susp/max(total,1)*100:.1f}%)')
    print(f'  外部状态为【正常交易 tradestatus=1】: {tradable:,}')
    print(f'  外部无对应记录: {unknown:,}')
    print('\n判定：若绝大多数落在「停牌」，则这批行确实是停牌快照而非 K 线，')
    print('      与门禁「停牌不入库」的口径一致，应清理；否则说明存在另一种数据源噪声。')


def main() -> int:
    ap = argparse.ArgumentParser(description='逐日 tradestatus / isST 采集')
    ap.add_argument('--db', default=DEFAULT_DB)
    ap.add_argument('--fetch', action='store_true', help='拉取（全量；--only-missing 时续拉）')
    ap.add_argument('--only-missing', action='store_true',
                    help='按股票水位线续拉：已有记录从 MAX(date) 次日起，无记录从 STATUS_START 起')
    ap.add_argument('--report', action='store_true', help='只读统计')
    ap.add_argument('--verify', action='store_true', help='与库内停牌行对照')
    ap.add_argument('--workers', type=int, default=MAX_WORKERS)
    ap.add_argument('--end-date')
    ap.add_argument('--codes-file',
                    help='只更新文件里的股票代码（空格/逗号/换行分隔），用于中断或部分失败后补拉')
    args = ap.parse_args()

    db_path = os.path.abspath(args.db)
    if not os.path.exists(db_path):
        print(f'✗ 数据库不存在: {db_path}')
        return 1

    rc = 0
    if args.fetch:
        codes = None
        if args.codes_file:
            with open(args.codes_file, 'r', encoding='utf-8') as f:
                raw = f.read().replace(',', ' ').split()
            codes = [c for c in raw if c.isdigit()]
            print(f'从 {args.codes_file} 读入 {len(codes):,} 只股票代码')
        result = fetch_status(db_path, workers=args.workers, end_date=args.end_date,
                              only_missing=args.only_missing, codes=codes)
        if result['failed'] or result['tail_gaps']:
            rc = 1
    if args.report:
        report(db_path)
    if args.verify:
        verify(db_path)
    if not (args.fetch or args.report or args.verify):
        ap.print_help()
    return rc


if __name__ == '__main__':
    sys.exit(main())
