"""
自检：把「系统内部是否自洽」编码成可执行断言

## 为什么需要它

「永久自洽」如果只是口号，最终的落点一定是某个人的记忆或某段文档叮嘱。
本项目已经付过这个学费：运维流水线
漏了「复权物化」这一步，而审计又默认只扫 `selected` 池 —— 两者都不会报错，
只会让结论悄悄过期或让一部分股票失去质量筛查。

所以不变量必须是**机器可验证**的，违反时给出明确失败，而不是让人去记得。

## 两档

| 档位 | 用途 | 成本 |
|---|---|---|
| `run_fast()` | 训练/更新前自动跑（provenance、池覆盖、契约） | 亚秒级 |
| `run_all()` | 独立命令 `python -m equinet_data_manager.selfcheck` | 全库扫描，1~2 分钟 |

## 覆盖的不变量

1. 单一事实来源 —— 契约声明的列在库里必须真实存在（契约不是纸上清单）
2. 机器可验证 —— 复权因子按事件表逐段展开、NULL 完整性
3. 唯一写入收口 —— 派生表只有一份表达（`sample_exclusion` 必须不存在）
4. 派生状态带 provenance —— 新鲜度与扫描范围可判定
5. 关键步骤不可跳过 —— 训练前 `prerequisites()` 强制检查
"""

import argparse
import os
import random
import sqlite3
import sys
from dataclasses import dataclass
from typing import List, Optional

from .contract import (
    DEFAULT_DB, SAMPLING, CURRENT_POOL, SAMPLE_SOURCE, load_stock_codes,
)
from .adjust_factor import load_spans
from . import provenance

__all__ = ['Finding', 'run_fast', 'run_all', 'prerequisites', 'main']


@dataclass
class Finding:
    key: str        # 违反的是哪条不变量
    level: str      # 'error' = 必须修；'warn' = 需要知道
    message: str

    def __str__(self) -> str:
        return f'[{self.level.upper():5s}] {self.key}: {self.message}'


def _connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
    con.execute('PRAGMA cache_size = -40000')
    return con


def _q(con, sql, params=()):
    """查询单个标量。**不吞异常** —— 查不动就必须炸出来。

    历史缺陷：本函数吞掉全部 `OperationalError` 返回 None，而调用点普遍写成
    `_q(...) or 0`。于是「SQL 写错」或「库结构变了」被当成「0 个问题」，
    自检静默放行 —— 与它「用断言消灭静默失效」的宗旨正好相反。
    表必然存在的查询用本函数；**可选的表**用 `_q_opt`。
    """
    return con.execute(sql, params).fetchone()[0]


def _q_opt(con, sql, params=()):
    """查询**可选的**表/列：只有「表或列不存在」返回 None，其余异常照抛。

    调用方必须显式判 `is None` 并给出结论，**不得写成 `or 0`** ——
    那正是「未采集」与「没问题」被混为一谈的入口。
    """
    try:
        return con.execute(sql, params).fetchone()[0]
    except sqlite3.OperationalError as e:
        msg = str(e).lower()
        if 'no such table' in msg or 'no such column' in msg:
            return None
        raise


# ==================== 快速档（训练/更新前） ====================

ADJ_SAMPLE_TOTAL = 40       # 抽样股票数
ADJ_PRIORITY_DEV = 0.05     # 首事件因子与 1 偏离超过该值的股票必取（换码/重组股）
ADJ_RANDOM_SEED = 20261129  # 固定随机种子：同一库每次抽到同一批股票
ADJ_MISMATCH_TOL = 1e-6     # 相对容差
ADJ_MAX_REPORT = 10         # 最多逐只报告多少只，其余合并成一条

# ==================== provenance 新鲜度分级 ====================
#
# 过期分两档：会直接喂坏训练输入的（审计与特征）必须 error；
# 其余有更新流程兜底的只需 warn。这是显式全集 —— 新增/删除 provenance key
# 时下面的断言会拦住「某个 key 悄悄没被分级」。
PROVENANCE_STALE_LEVEL = {
    provenance.KEY_INGEST: 'warn',       # 它本身就是时钟，过期只能说明登记滞后
    provenance.KEY_INDEX: 'warn',
    provenance.KEY_STATUS: 'warn',
    provenance.KEY_ADJUST: 'warn',
    provenance.KEY_FEATURES: 'error',
    provenance.KEY_ISSUES: 'error',
    provenance.KEY_POOL_PIT: 'warn',
}
assert set(PROVENANCE_STALE_LEVEL) == set(provenance.DEPENDENCIES), \
    'provenance.DEPENDENCIES 与过期分级集合不一致：新 key 必须在这里归类'


def _freshness_findings(db_path: str, meta: dict) -> List[Finding]:
    """按 key 分级报告 provenance 过期，并核对上游登记是否覆盖下游的时钟。

    两个事实来源（都是元数据，不扫大表）：
    1. 该 key 的 `source_max_date` 与当前 `stock_daily.max(date)` 比较 —— 过期；
    2. `provenance.DEPENDENCIES` 声明的上游 key 的 `source_max_date` 与该 key 的
       `source_max_date` 比较 —— 下游是在上游还没覆盖到那段数据时算出来的。

    「从未登记」也必须是可见结论（warn），不能静默放行：例如指数更新逐只校验失败时
    会刻意不登记 `index_daily.ingest`，此时它保持缺登记才是正确状态。
    """
    report = provenance.staleness_report(db_path)
    out: List[Finding] = []
    for key, level in PROVENANCE_STALE_LEVEL.items():
        st = report.get(key) or {'state': 'missing'}
        if st['state'] == 'stale':
            out.append(Finding('新鲜度', level,
                               f'{key} 已过期：生成时源数据到 {st["seen_source_max_date"]}，'
                               f'现在到 {st["current_source_max_date"]}'
                               f'（生成于 {st["generated_at"]}）'))
        elif st['state'] == 'missing':
            out.append(Finding('新鲜度', 'warn',
                               f'{key} 从未登记 provenance —— 无法判断它是否覆盖到当前源数据'))
    for key, upstreams in provenance.DEPENDENCIES.items():
        info = meta.get(key)
        if not info:
            continue
        seen_key = info.get('source_max_date') or 0
        for up in upstreams:
            up_info = meta.get(up)
            if not up_info or up_info.get('source_max_date') is None:
                out.append(Finding('新鲜度依赖', PROVENANCE_STALE_LEVEL[key],
                                   f'{key} 的上游 {up} 从未登记 provenance，无法核对上下游时钟'))
                continue
            seen_up = up_info.get('source_max_date') or 0
            if seen_up < seen_key:
                out.append(Finding('新鲜度依赖', PROVENANCE_STALE_LEVEL[key],
                                   f'{key} 的上游 {up} 最近一次登记只到 {seen_up}，'
                                   f'而 {key} 的 source_max_date 是 {seen_key} —— '
                                   f'{key} 是在上游尚未覆盖到这段数据时生成的'))
    return out


def _check_adj_baseline(con) -> List[Finding]:
    """核对库内 adj_factor 是否等于按 `adjust_factor` 事件表展开的因子。

    期望值由事件表经 `load_spans` 展开为日期区间后逐日取值，与
    `stock_daily.adj_factor` 比对。抽样上限 40 只：首事件因子与 1 偏离超过 5%
    的股票优先纳入（超过 40 只时按偏离程度取前 40），其余用固定种子随机抽取，
    每只比对全部交易日（约 12 万个日期，1 秒内）。
    """
    try:
        first = {}
        for code, k in con.execute(
                'SELECT stock_code, back_adjust_factor FROM adjust_factor '
                'WHERE divid_operate_date > 0 '
                'ORDER BY stock_code, divid_operate_date'):
            first.setdefault(code, k)
        all_codes = sorted(
            {r[0] for r in con.execute('SELECT DISTINCT stock_code FROM adjust_factor')})
    except sqlite3.OperationalError as e:
        msg = str(e).lower()
        if 'no such table' in msg:
            desc = 'adjust_factor 事件表不存在 —— 无法核对库内 adj_factor 是否按事件表展开'
        else:
            desc = f'adjust_factor 事件表查询失败（{e}）—— 无法核对库内 adj_factor'
        return [Finding('复权基线', 'error', desc)]

    if not all_codes:
        return [Finding('复权基线', 'error',
                        'adjust_factor 事件表为空，无法核对 adj_factor，请先 --fetch')]

    priority = sorted((c for c in all_codes
                       if abs(first.get(c, 1.0) - 1.0) > ADJ_PRIORITY_DEV),
                      key=lambda c: (-abs(first.get(c, 1.0) - 1.0), c))[:ADJ_SAMPLE_TOTAL]
    priority_set = set(priority)
    rest = [c for c in all_codes if c not in priority_set]
    rng = random.Random(ADJ_RANDOM_SEED)
    sample = priority + rng.sample(rest, min(ADJ_SAMPLE_TOTAL - len(priority), len(rest)))

    bad = []
    for code in sample:
        spans = load_spans(con, code)
        si = 0
        n_bad = 0
        examples = []
        for d, actual in con.execute(
                'SELECT date, adj_factor FROM stock_daily WHERE stock_code=? '
                'AND adj_factor IS NOT NULL ORDER BY date', (code,)):
            while si < len(spans) - 1 and spans[si][1] is not None and d > spans[si][1]:
                si += 1
            expected = spans[si][2]
            if abs(actual - expected) > ADJ_MISMATCH_TOL * max(1.0, abs(expected)):
                n_bad += 1
                if len(examples) < 3:
                    examples.append(f'{d}: 期望 {expected:.6f} 实际 {actual:.6f}')
        if n_bad:
            bad.append(f'{code} {n_bad} 个交易日不符（{"；".join(examples)}）')

    out = [Finding('复权基线', 'error',
                   f'事件表重算与库内 adj_factor 不符：{item}') for item in bad[:ADJ_MAX_REPORT]]
    if len(bad) > ADJ_MAX_REPORT:
        out.append(Finding('复权基线', 'error',
                           f'共 {len(bad):,} 只抽样股票因子不符，仅列出前 {ADJ_MAX_REPORT} 只 '
                           f'—— 重跑 adjust_factor --materialize'))
    return out


def run_fast(db_path: str = DEFAULT_DB) -> List[Finding]:
    """亚秒级检查：provenance 新鲜度、扫描范围、契约、派生表唯一性、复权基线。"""
    out: List[Finding] = []

    # --- 不变量 1：契约声明的列必须在库里真实存在 ---
    # 契约是训练侧读数的唯一依据，它列的物理列一旦在库里缺失，
    # 训练会在 SQL 阶段炸掉（或更糟：读到 NULL）。这里提前拦。
    con = _connect(db_path)
    try:
        cols = {r[1] for r in con.execute('PRAGMA table_info(stock_daily)')}
    except sqlite3.OperationalError:
        cols = set()
    if not cols:
        out.append(Finding('单一事实来源', 'error', 'stock_daily 表不存在 —— 库可能是空的或未初始化'))
    else:
        missing = sorted(set(SAMPLE_SOURCE.values()) - cols)
        if missing:
            out.append(Finding('单一事实来源', 'error',
                               f'契约要求的列不在 stock_daily 里: {missing} —— '
                               f'训练侧的 SELECT 会直接失败'))

    # --- 不变量 2：复权因子必须按事件表逐段展开 ---
    # 依赖 adj_factor 列；列缺失说明物化从未跑过，由上面的契约检查报出。
    if cols and 'adj_factor' in cols:
        out.extend(_check_adj_baseline(con))

    # --- 不变量 3：派生表只能有一份表达 ---
    legacy = _q(con, "SELECT COUNT(*) FROM sqlite_master WHERE type='table' "
                     "AND name='sample_exclusion'")
    if legacy:
        out.append(Finding('唯一表达', 'error',
                           'sample_exclusion 表仍然存在 —— 它是 data_issues 的预展开副本，'
                           '曾因单位错位导致 74.5% 漏排。跑 audit --write 迁移。'))

    # --- 不变量 4：审计范围必须等于当前生效池 ---
    meta = provenance.read_all(db_path)
    scope = (meta.get(provenance.KEY_ISSUES) or {}).get('scope')
    if scope is None:
        out.append(Finding('provenance', 'warn',
                           'data_issues 没有登记 provenance，无法判断它扫的是哪个池'))
    elif scope != CURRENT_POOL:
        out.append(Finding('provenance', 'error',
                           f'data_issues 的范围是 {scope!r}，而当前生效池是 '
                           f'{CURRENT_POOL!r} —— 训练会用到一个没被审计覆盖的池'))

    # 池内的股票是否都被审计扫过。依据 `audit_scan` 台账而不是 data_issues：
    # 干净的股票本来就没有 data_issues 行，用后者会把「扫过且干净」误判成「没扫过」。
    # 台账为空（0 行）必须单独报 error —— 否则当池代码列表也取空时，
    # 「missing 为空」会被读成「全都扫过」。
    if scope in ('selected', 'pit'):
        n_scan = _q_opt(con, 'SELECT COUNT(*) FROM audit_scan')
        if n_scan is None:
            out.append(Finding('池覆盖', 'error',
                               'audit_scan 台账不存在 —— 无法判定池内股票是否被扫描过；先跑 audit --write'))
        elif n_scan == 0:
            out.append(Finding('池覆盖', 'error',
                               'audit_scan 台账为空（0 行）—— 没有任何股票被本次审计扫描过'))
        else:
            universe = set(load_stock_codes(db_path, CURRENT_POOL))
            scanned = {r[0] for r in con.execute('SELECT stock_code FROM audit_scan')}
            missing = universe - scanned
            if missing:
                out.append(Finding('池覆盖', 'error',
                                   f'{len(missing):,}/{len(universe):,} 只池内股票未被本次审计扫描 '
                                   f'（示例 {sorted(missing)[:5]}）—— 它们没有质量筛查却会进训练集'))
            # 扫描失败的股票也写进了台账（status='error'），只按「行存在」计数会把
            # 「扫了但失败」当成「已覆盖」。老台账没有 status 列 / 历史行 status 为 NULL
            # 都按成功处理（那些是 status 列引入前的产出）。
            n_scan_error = _q_opt(con, "SELECT COUNT(*) FROM audit_scan WHERE status='error'")
            if n_scan_error:
                out.append(Finding('池覆盖', 'error',
                                   f'{n_scan_error:,} 只股票本次审计扫描失败'
                                   f'（异常见 audit_scan.detail）—— 审计结论不完整'))

    # --- 不变量 4：新鲜度（按 key 分级；上游登记也要覆盖下游的时钟） ---
    out.extend(_freshness_findings(db_path, meta))

    con.close()
    return out


# ==================== 完整档（独立命令） ====================

def run_all(db_path: str = DEFAULT_DB) -> List[Finding]:
    out = run_fast(db_path)
    con = _connect(db_path)

    total = _q_opt(con, 'SELECT COUNT(*) FROM stock_daily') or 0
    if not total:
        out.append(Finding('数据存在性', 'error', 'stock_daily 不存在或为空'))
        con.close()
        return out

    # --- 不变量 2：后复权列必须已物化且与因子列一致 ---
    # 用 _q_opt：复权**列**本身可能还没建出来（没跑过 adjust_factor），
    # 那是「尚未物化」这个事实，应当报出来，而不是让 selfcheck 崩掉。
    # 因子本身是否按事件表展开由 run_fast 的 `_check_adj_baseline` 比对；
    # 这里逐行核对 close_adj 与 close * adj_factor 是否一致。
    tol = 1e-8
    n_null = _q_opt(con, 'SELECT COUNT(*) FROM stock_daily WHERE adj_factor IS NULL')
    n_null_ca = _q_opt(con, 'SELECT COUNT(*) FROM stock_daily WHERE close_adj IS NULL')
    n_mismatch = _q_opt(
        con, 'SELECT COUNT(*) FROM stock_daily WHERE close > 0 AND '
             'abs(close_adj - close*adj_factor) > '
             f'{tol} * max(1.0, abs(close*adj_factor))')
    if n_null is None or n_null_ca is None or n_mismatch is None:
        out.append(Finding('复权物化', 'error',
                           '复权列（adj_factor / *_adj）不存在 —— 从未跑过 adjust_factor。'
                           '运行 `python -m equinet_data_manager.adjust_factor '
                           '--fetch --only-missing --materialize`'))
    else:
        if n_null:
            out.append(Finding('复权物化', 'error',
                               f'{n_null:,} 行 adj_factor 为 NULL —— 增量更新后的新行必然如此。'
                               f'运行 adjust_factor --fetch --only-missing --materialize'))
        if n_null_ca:
            out.append(Finding('复权物化', 'error',
                               f'{n_null_ca:,} 行 close_adj 为 NULL —— 复权列半物化'))
        if n_mismatch:
            samples = con.execute(
                'SELECT stock_code, date, close, adj_factor, close_adj '
                'FROM stock_daily WHERE close > 0 AND abs(close_adj - close*adj_factor) > '
                f'{tol} * max(1.0, abs(close*adj_factor)) ORDER BY stock_code, date LIMIT 5'
            ).fetchall()
            detail = '；'.join(
                f'{c} {d}: close={cl} adj_factor={k} close_adj={ca}'
                for c, d, cl, k, ca in samples)
            out.append(Finding('复权物化', 'error',
                               f'{n_mismatch:,} 行 close_adj ≠ close × adj_factor（容差 '
                               f'{tol} 相对）—— 示例 {detail}'))

    # --- 不变量 2：必需列不得为空（门禁的兜底断言） ---
    for col in ('open', 'high', 'low', 'close', 'vwap', 'volume', 'amount'):
        n = _q_opt(con, f'SELECT COUNT(*) FROM stock_daily WHERE "{col}" IS NULL')
        if n is None:
            out.append(Finding('NULL 完整性', 'error',
                               f'列 {col} 不存在 —— 表结构与契约不符'))
        elif n:
            out.append(Finding('NULL 完整性', 'error', f'{col} 有 {n:,} 行为 NULL'))

    # --- 不变量 2：池内特征必须齐备 ---
    pool_sql = {
        'selected': "stock_code IN (SELECT stock_code FROM stock_pool "
                    "WHERE pool_type='selected' AND is_active=1)",
        'pit': "stock_code IN (SELECT DISTINCT stock_code FROM pool_membership)",
    }.get(CURRENT_POOL)
    if pool_sql:
        for col in ('m5', 'm10', 'm20', 'dif', 'dea', 'macd_hist',
                    'macd_hist_diff', 'bb_upper', 'bb_lower'):
            n = _q_opt(con, f'SELECT COUNT(*) FROM stock_daily WHERE {pool_sql} '
                            f'AND "{col}" IS NULL')
            if n is None:
                out.append(Finding('特征完整性', 'error',
                                   f'列 {col} 不存在 —— 表结构与契约不符'))
            elif n:
                out.append(Finding('特征完整性', 'error',
                                   f'池内 {col} 有 {n:,} 行为 NULL'))

    # --- 停牌行存量（口径为「不应存在」，见 quality.HARD_RULES 的说明） ---
    n_kline = _q(con, 'SELECT COUNT(*) FROM stock_daily WHERE amount<=0 OR volume<=0')
    if n_kline:
        # stock_status 是可选表（尚未采集）→ _q_opt，None 分支已显式处理
        verified = _q_opt(con, 'SELECT COUNT(*) FROM stock_daily sd JOIN stock_status ss '
                               'ON ss.stock_code=sd.stock_code AND ss.date=sd.date '
                               'WHERE (sd.amount<=0 OR sd.volume<=0) AND ss.tradestatus=0')
        if verified is None:
            out.append(Finding('停牌口径', 'warn',
                               f'{n_kline:,} 行 amount/volume<=0（应清理）；'
                               f'stock_status 尚未采集，无法判定其性质'))
        elif verified >= n_kline * 0.9:
            out.append(Finding('停牌口径', 'warn',
                               f'{n_kline:,} 行 amount/volume<=0，其中 {verified:,} 行被外部状态'
                               f'确认为停牌（tradestatus=0）→ 与门禁「停牌不入库」一致，应清理'))
        else:
            out.append(Finding('停牌口径', 'error',
                               f'{n_kline:,} 行 amount/volume<=0，但只有 {verified:,} 行是停牌 —— '
                               f'其余是另一种数据源噪声，需人工判断'))

    # --- 不变量 5：污染区间换算不得越界 ---
    # 注意：`lo > hi` 是契约定义的「无需排除」信号（例如 p 超出序列长度时），
    # 不是越界。要断言的只有「给出的区间不得落到 [0, T-1] 之外」。
    try:
        bad = []
        for p, T in ((0, 10), (5, 10), (9, 10), (100, 50), (3, 3)):
            lo, hi = SAMPLING.excluded_starts(p, T)
            if lo < 0 or hi > T - 1:
                bad.append(f'p={p},T={T} → ({lo},{hi})')
            elif lo <= hi and not (0 <= lo <= hi <= T - 1):
                bad.append(f'p={p},T={T} → ({lo},{hi})')
        if bad:
            out.append(Finding('污染区间', 'error',
                               f'excluded_starts 在 {len(bad)} 个边界样例上越界: {bad}'))
    except Exception as e:
        out.append(Finding('污染区间', 'error', f'excluded_starts 抛异常: {e}'))

    # --- PIT 池自洽（存在则检查） ---
    n_pit = _q_opt(con, 'SELECT COUNT(*) FROM pool_membership')
    if n_pit is None:
        out.append(Finding('PIT 池', 'warn', 'pool_membership 表不存在（尚未生成）'))
    elif n_pit == 0:
        out.append(Finding('PIT 池', 'warn', 'pool_membership 是空表'))
    else:
        # 这张表已确认存在，其中的列也必须存在 → 用 _q，查不动就炸
        bad_span = _q(con, 'SELECT COUNT(*) FROM pool_membership WHERE start_date > end_date')
        if bad_span:
            out.append(Finding('PIT 池', 'error', f'{bad_span:,} 个区间的 start_date > end_date'))
        cap = _q(con, 'SELECT COUNT(DISTINCT stock_code) FROM pool_membership')
        if CURRENT_POOL != 'pit':
            out.append(Finding('PIT 池', 'warn',
                               f'PIT 池 {cap:,} 只已生成，但当前生效池是 {CURRENT_POOL!r} —— '
                               f'训练还没用上它（幸存者/前视偏差未修）'))
        else:
            # 只在「池真的用 PIT」时才有意义。检查时必须把日期限制在**数据范围内**：
            # end_date=99999999 表示「其数据末段仍符合条件」，会一直延伸到表尾，
            # 而 stock_status 采集到了「今天」—— 股票在数据停更之后才变成 ST 的日子
            # 会被这个区间罩进去，造成假阳性（实测 002743/600439/600530 三只全是）。
            #
            # 空表必须先判：`st_leak = 0` 在空表下同样是 0，会被读成「无 ST 泄漏 ✓」。
            n_status_rows = _q_opt(con, 'SELECT COUNT(*) FROM stock_status')
            if n_status_rows is None:
                out.append(Finding('PIT 池', 'warn',
                                   f'PIT 池 {cap:,} 只，但缺 stock_status 无法排除 ST 期'))
            elif n_status_rows == 0:
                out.append(Finding('PIT 池', 'error',
                                   'stock_status 为空（0 行），无法判断 PIT 池区间是否覆盖 ST 交易日 '
                                   '—— 不要把它读成「无 ST 泄漏」'))
            else:
                st_leak = _q_opt(con, 'SELECT COUNT(DISTINCT pm.stock_code) FROM pool_membership pm '
                                      'JOIN stock_status ss ON ss.stock_code=pm.stock_code '
                                      'AND ss.date BETWEEN pm.start_date AND pm.end_date '
                                      'AND ss.date <= (SELECT MAX(date) FROM stock_daily) '
                                      'WHERE ss.is_st=1')
                if st_leak is None:
                    out.append(Finding('PIT 池', 'error',
                                       f'PIT 池 {cap:,} 只，但 stock_status 缺 is_st 列 —— 无法判断 ST 泄漏'))
                elif st_leak:
                    out.append(Finding('PIT 池', 'error',
                                       f'{st_leak:,} 只股票的池区间在数据范围内覆盖了 ST 交易日 —— '
                                       f'pit_pool 的 isST 判定有洞'))
                else:
                    print(f'  PIT 池 {cap:,} 只：数据范围内无 ST 泄漏 ✓')

    con.close()
    return out


# ==================== 训练前强制检查 ====================

def prerequisites(db_path: Optional[str] = None) -> List[Finding]:
    """训练开始前必须成立的条件。由 src/train.py 调用。

    只做「快速档」+ 池覆盖，不做全库扫描（不能为了自检让训练多等两分钟）。
    """
    from .contract import DEFAULT_DB as _D
    return run_fast(db_path or _D)


def main():
    ap = argparse.ArgumentParser(description='EquiNet 数据系统自检')
    ap.add_argument('--db', default=DEFAULT_DB)
    ap.add_argument('--fast', action='store_true', help='只跑亚秒级检查')
    args = ap.parse_args()

    db_path = os.path.abspath(args.db)
    if not os.path.exists(db_path):
        print(f'✗ 数据库不存在: {db_path}')
        sys.exit(1)

    import time
    t0 = time.time()
    findings = run_fast(db_path) if args.fast else run_all(db_path)
    elapsed = time.time() - t0

    errors = [f for f in findings if f.level == 'error']
    warns = [f for f in findings if f.level == 'warn']

    print('=' * 70)
    print(f'自检结果（{elapsed:.1f}s）  池={CURRENT_POOL}')
    print('=' * 70)
    if not findings:
        print('✓ 全部不变量成立')
    for f in errors + warns:
        print(' ', f)
    print()
    print(f'错误 {len(errors)}  警告 {len(warns)}')
    print('=' * 70)
    sys.exit(1 if errors else 0)


if __name__ == '__main__':
    main()
