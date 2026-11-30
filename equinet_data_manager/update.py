"""
股票数据更新模块

支持 Baostock 和 AKShare 两种数据源。

更新模式：
- incremental (默认): 增量更新全量池(all)中已有股票
- full: 从数据源获取全部 A 股列表，全量拉取
- train: 增量更新训练池(selected)中的股票
"""

import time
import sys
import os
import json
import datetime
import sqlite3
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import List, Optional, Tuple

from .database import DatabaseManager
from .features import compute_features_for_stock, FeatureBasisMissing
from .utils import normalize_stock_df, latest_closed_trading_date, bs_date
from .paths import UPDATE_PROGRESS_FILE
from . import provenance

# 进度持久化文件路径（默认落在数据目录下，见 paths）
_PROGRESS_FILE = UPDATE_PROGRESS_FILE


def _load_progress() -> dict:
    """加载进度文件（如果存在）"""
    if os.path.exists(_PROGRESS_FILE):
        try:
            with open(_PROGRESS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    return {}


def _save_progress(progress: dict):
    """保存进度到文件"""
    os.makedirs(os.path.dirname(_PROGRESS_FILE), exist_ok=True)
    with open(_PROGRESS_FILE, 'w', encoding='utf-8') as f:
        json.dump(progress, f, ensure_ascii=False)


def _clear_progress():
    """删除进度文件"""
    if os.path.exists(_PROGRESS_FILE):
        os.remove(_PROGRESS_FILE)


def _print_stock_list(title: str, codes: List[str], limit: int = 20) -> None:
    """打印股票名单（最多 limit 只）。"""
    if not codes:
        return
    text = ', '.join(codes[:limit])
    if len(codes) > limit:
        text += '...'
    print(title + text)


def _count_daily_rows(db_path: str, codes: List[str], batch: int = 900) -> int:
    """这些股票在 stock_daily 里的实际行数之和（900 一批，避免 IN 变量上限）。

    provenance 的 `rows` 只记数据行数：自愈补的是这些股票的全部历史行
    （复权列物化、特征重算都逐行覆盖），而不是股票数。
    """
    total = 0
    con = sqlite3.connect(f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
    try:
        for i in range(0, len(codes), batch):
            chunk = codes[i:i + batch]
            placeholders = ','.join('?' * len(chunk))
            total += con.execute(
                f'SELECT COUNT(*) FROM stock_daily WHERE stock_code IN ({placeholders})',
                chunk).fetchone()[0]
    finally:
        con.close()
    return int(total)


# 基准列（后复权）尚未物化、需要在**本轮结束时统一自愈**的股票。
# 增量更新写入的新行必然没有复权列，特征因此无法计算 ——
# 这里不静默回退，也不逐只触发（那样每只股票都要登录一次数据源）。
_pending_basis: List[str] = []

# 写入门禁已下沉到 DatabaseManager.upsert_daily_data —— 这里不再有独立的门禁调用。
# 原因：守门员只有在**唯一入口**才成立。原来门禁挂在本文件的两条抓取路径上，
# 而 check.py 的修复流程直接调 db.upsert_daily_data 就绕过去了
# （那恰恰是最需要门禁的路径：修数据的时候）。


class StockDataUpdater:
    """基于 Baostock 的数据更新器"""

    _rate_limit_interval = 5   # 每N只股票暂停1秒，子类可覆盖
    _query_timeout = 60        # 单次 Baostock 查询超时（秒）

    def __init__(self, db: DatabaseManager, backup: bool = True):
        self.db = db
        self.enable_backup = backup
        self.login_success = False
        # 本轮特征计算失败的股票（非基准列缺失），与 feature_pending 分开观测。
        self._feature_failed = set()
        # 本轮遇到 FeatureBasisMissing 的股票；用于汇总 feature_pending。
        self._feature_pending = set()
        # 自愈（拉因子/物化或补算特征）失败的错误文本；进入 summary 与退出码。
        self._selfheal_error = None

    def login(self) -> bool:
        try:
            import baostock as bs
            lg = bs.login()
            if lg.error_code == '0':
                self.login_success = True
                self.bs = bs
                # 给底层 socket 设置超时，防止服务端限流时无限阻塞
                import baostock.common.context as bs_ctx
                if hasattr(bs_ctx, 'default_socket') and bs_ctx.default_socket is not None:
                    bs_ctx.default_socket.settimeout(self._query_timeout)
                return True
            else:
                print(f"✗ Baostock 登录失败：{lg.error_msg}")
                return False
        except Exception as e:
            print(f"✗ Baostock 登录异常：{e}")
            return False

    def logout(self):
        if self.login_success:
            self.bs.logout()
            self.login_success = False

    @staticmethod
    def _is_a_share(exchange: str, code: str) -> bool:
        """判断是否为 A 股股票代码（排除指数、ETF、债券、基金等）"""
        if len(code) != 6 or not code.isdigit():
            return False
        if exchange == 'sh' and code[0] == '6':       # 上交所：主板(60x) + 科创板(688)
            return True
        if exchange == 'sz' and code[0] in ('0', '3'): # 深交所：主板(00x) + 创业板(30x)
            return not code.startswith('39')            # 排除深证系列指数(399xxx)
        return False

    def get_all_a_shares(self) -> List[Tuple[str, str]]:
        """获取所有 A 股列表 [(code, name), ...]"""
        stock_list = []
        try:
            rs = self.bs.query_all_stock(day=datetime.datetime.now().strftime("%Y-%m-%d"))
            while rs.error_code == '0' and rs.next():
                info = rs.get_row_data()
                code = info[0]        # e.g. 'sh.600000'
                name = info[1]
                parts = code.split('.')
                if len(parts) == 2 and self._is_a_share(parts[0], parts[1]):
                    stock_list.append((parts[1], name))
        except Exception as e:
            print(f"获取股票列表失败：{e}")
        return stock_list

    def _query_and_parse(self, code_with_prefix: str, query_start: str, end_date: str) -> Optional[pd.DataFrame]:
        """实际执行 Baostock 查询并解析（在子线程中运行）"""
        rs = self.bs.query_history_k_data_plus(
            code_with_prefix,
            "date,open,high,low,close,volume,amount,turn,tradestatus,pctChg,peTTM,"
            "pbMRQ,psTTM,pcfNcfTTM,isST",
            start_date=query_start,
            end_date=end_date,
            frequency="d",
            adjustflag="3"
        )

        if rs.error_code != '0':
            return None

        data_list = []
        while rs.error_code == '0' and rs.next():
            data_list.append(rs.get_row_data())

        if not data_list:
            return pd.DataFrame()

        df = pd.DataFrame(data_list, columns=rs.fields)
        return normalize_stock_df(df, source='baostock')

    def fetch_stock_data(self, stock_code: str, start_date: str = None) -> Optional[pd.DataFrame]:
        """获取单只股票的 K 线数据（带超时保护）

        返回契约：请求/解析失败返回 None（调用方记 failed）；请求成功但无数据返回
        空 DataFrame（调用方记 no_new_data）。

        end_date 收口到「最近已收盘交易日」（`_latest_possible_trading_date`），
        **绝不请求当天**。原因：baostock 在盘中会返回当天尚未收盘的半根 K 线，
        一旦入库，之后所有增量更新都从 last_date+1 起拉，这行错误数据
        **永远不会再被覆盖** —— 2026-05-22 上午 10:02 的一次更新就是这样
        把 626 只股票的盘中快照永久写进库的（updated_at 时间戳实锤）。
        """
        try:
            code_with_prefix = self._format_stock_code(stock_code)
            if code_with_prefix is None:
                return None

            cutoff = self._latest_possible_trading_date()
            end_date = bs_date(cutoff)
            query_start = start_date if start_date else "2010-01-01"

            # 不能用 `with ThreadPoolExecutor(...)`: 超时抛出后 `__exit__` 会
            # `shutdown(wait=True)`，阻塞等待那个卡在 socket 读上的线程 —— 超时等于没设。
            # 显式 shutdown(wait=False)：线程杀不掉，但墙钟时间立刻归还调用方。
            executor = ThreadPoolExecutor(max_workers=1)
            try:
                future = executor.submit(self._query_and_parse, code_with_prefix,
                                         query_start, end_date)
                return future.result(timeout=self._query_timeout)
            except FuturesTimeoutError:
                print(f"超时({self._query_timeout}s)", end=" ")
                return None
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

        except Exception as e:
            print(f"✗ {stock_code} 数据处理异常：{e}")
            return None

    def _fetch_stock_data(self, stock_code: str,
                          start_date: str = None) -> Optional[pd.DataFrame]:
        """抓取单只行情，统一失败语义：返回 None 表示拉取失败。

        基类 `fetch_stock_data` 内部已吞异常并返回 None；子类或替换实现允许抛出，
        这里一并收敛为 None。调用方只需判 None（→ failed），不再区分异常来源。
        """
        try:
            return self.fetch_stock_data(stock_code, start_date=start_date)
        except Exception as e:
            print(f"✗ {stock_code} 数据拉取异常：{e}")
            return None

    @staticmethod
    def _latest_possible_trading_date() -> int:
        """取数窗口收口。定义已收敛到 `utils.latest_closed_trading_date`
        —— check.py 的修复路径也要用同一条规则，两处各写一份必然分叉。"""
        return latest_closed_trading_date()

    def update_single_stock(self, stock_code: str, incremental: bool = True,
                            pool_type: str = 'all') -> Tuple[str, int]:
        """更新单只股票数据到数据库。

        Returns:
            (status, rows_written)：
            - 'updated'：有行写入（rows_written 为实际入库行数）
            - 'current'：库内最新日期已到 cutoff，未拉取
            - 'no_new_data'：拉取成功但 0 行，且未到 cutoff（含长期停牌/退市）
            - 'partial_gate'：写入行数少于拉取行数（门禁剔除，需要 check.py 修复）
            - 'failed'：拉取返回 None 或抛出异常
        """
        if incremental:
            last_date = self.db.get_latest_date(stock_code)
            if last_date:
                # 本地预判：如果该票最新日期已经达到最近可能交易日，直接跳过
                cutoff = self._latest_possible_trading_date()
                if last_date >= cutoff:
                    print(f"✓ {stock_code} 已最新 (最新：{last_date})")
                    return 'current', 0

                start_str = f"{str(last_date)[:4]}-{str(last_date)[4:6]}-{str(last_date)[6:]}"
                next_date = (datetime.datetime.strptime(start_str, "%Y-%m-%d")
                            + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
                df = self._fetch_stock_data(stock_code, start_date=next_date)
                if df is None:
                    print(f"✗ {stock_code} 数据拉取失败")
                    return 'failed', 0
                if df.empty:
                    last_dt = datetime.datetime.strptime(str(last_date), "%Y%m%d")
                    days_gap = (datetime.datetime.now() - last_dt).days
                    print(f"⊘ {stock_code} 拉取成功但 0 行（最后：{last_date}，{days_gap} 天前），"
                          "需核查停牌/退市")
                    return 'no_new_data', 0

                with self.db.transaction():
                    rows_written = self.db.upsert_daily_data(stock_code, df, auto_commit=False)
                gated = len(df) - rows_written
                if gated and rows_written == 0:
                    print(f"⚠ {stock_code} 门禁剔除 {gated} 行（拉取全部被剔除），"
                          "需 check.py 修复")
                    return 'partial_gate', 0
                self._compute_features(stock_code)
                new_latest = self.db.get_latest_date(stock_code)
                if gated:
                    print(f"⚠ {stock_code} 增量更新：写入 {rows_written}/{len(df)} 行，"
                          f"门禁剔除 {gated} 行，需 check.py 修复（最新：{new_latest}）")
                    return 'partial_gate', rows_written
                print(f"✓ {stock_code} 增量更新：{last_date} → {new_latest} (写入 {rows_written} 条)")
                return 'updated', rows_written
            else:
                df = self._fetch_stock_data(stock_code)
                if df is None:
                    print(f"✗ {stock_code} 数据拉取失败")
                    return 'failed', 0
                if df.empty:
                    print(f"⊘ {stock_code} 拉取成功但 0 行（库内无历史数据）")
                    return 'no_new_data', 0
                with self.db.transaction():
                    rows_written = self.db.upsert_daily_data(stock_code, df, auto_commit=False)
                    if rows_written:
                        self.db.add_to_pool([stock_code], pool_type, auto_commit=False)
                gated = len(df) - rows_written
                if gated and rows_written == 0:
                    print(f"⚠ {stock_code} 门禁剔除 {gated} 行（拉取全部被剔除），"
                          "需 check.py 修复")
                    return 'partial_gate', 0
                self._compute_features(stock_code)
                if gated:
                    print(f"⚠ {stock_code} 全量保存：写入 {rows_written}/{len(df)} 行，"
                          f"门禁剔除 {gated} 行，需 check.py 修复")
                    return 'partial_gate', rows_written
                print(f"✓ {stock_code} 全量保存：写入 {rows_written} 条")
                return 'updated', rows_written
        else:
            df = self._fetch_stock_data(stock_code)
            if df is None:
                print(f"✗ {stock_code} 全量更新失败")
                return 'failed', 0
            if df.empty:
                print(f"⊘ {stock_code} 拉取成功但 0 行（库内无历史数据）")
                return 'no_new_data', 0
            with self.db.transaction():
                rows_written = self.db.upsert_daily_data(stock_code, df, auto_commit=False)
                if rows_written:
                    self.db.add_to_pool([stock_code], pool_type, auto_commit=False)
            gated = len(df) - rows_written
            if gated and rows_written == 0:
                print(f"⚠ {stock_code} 门禁剔除 {gated} 行（拉取全部被剔除），"
                      "需 check.py 修复")
                return 'partial_gate', 0
            self._compute_features(stock_code)
            if gated:
                print(f"⚠ {stock_code} 全量更新：写入 {rows_written}/{len(df)} 行，"
                      f"门禁剔除 {gated} 行，需 check.py 修复")
                return 'partial_gate', rows_written
            print(f"✓ {stock_code} 全量更新：写入 {rows_written} 条")
            return 'updated', rows_written

    def _compute_features(self, stock_code: str) -> None:
        """算特征。失败只登记、不中断整批更新，也不改写已入库的事实。

        基准列未物化（FeatureBasisMissing）登记到 `_pending_basis`，由本轮结束
        时的自愈流程补齐；其它异常登记到 `_feature_failed`。行情已在之先提交，
        特征失败不能把本轮实际写入的行数记成 0。
        """
        try:
            compute_features_for_stock(self.db, stock_code)
        except FeatureBasisMissing as e:
            if stock_code not in _pending_basis:
                _pending_basis.append(stock_code)
            self._feature_pending.add(stock_code)
            print(f"\n  [!] {e}")
        except Exception as e:
            self._feature_failed.add(stock_code)
            print(f"\n  [!] {stock_code} 特征计算失败（行情已入库）：{e}")

    def _resolve_pending_basis(self) -> None:
        """自愈：为本轮新抓到的、复权列还没物化的股票补因子并重算特征。

        「数据更新完还得记得手动跑一次 adjust_factor」原来只是一段文档叮嘱，
        而且那条运维流水线里还漏了它。这里把它变成更新流程自身的一步：
        漏了就自己补，补不上就显式报错——不再有「静默地用不复权价算特征」这条路。
        失败会写进 `_feature_failed` 与 `_selfheal_error`，由 summary 与退出码反映。
        """
        codes = sorted(set(_pending_basis))
        if not codes:
            return
        print('\n' + '=' * 60)
        print(f'复权列未物化：{len(codes)} 只 → 自愈（拉因子 → 物化 → 重算特征）')
        print('=' * 60)
        from . import adjust_factor
        try:
            adjust_factor.fetch_factors(self.db.db_path, workers=2, only_missing=True)
            adjust_factor.materialize(self.db.db_path, only_codes=codes)
        except Exception as e:
            print(f'[!] 自愈失败（复权物化）：{e}')
            print(f'[!] 以下股票的特征仍按旧口径，需人工处理：{codes[:10]}'
                  f'{" ..." if len(codes) > 10 else ""}')
            self._feature_failed.update(codes)
            self._selfheal_error = f'复权自愈失败：{e}'
            return

        failed = []
        for code in codes:
            try:
                compute_features_for_stock(self.db, code)
            except Exception as e:
                failed.append((code, str(e)))
        if failed:
            print(f'[!] {len(failed)} 只重算仍失败：{failed[:3]}')
            # 有失败就**不登记** KEY_FEATURES 的新鲜度 —— 血缘必须与实际一致：
            # 登记了 fresh 但特征其实没算全，selfcheck 的新鲜度检查就永远绿灯，
            # 「失败残留」从此不可见。留它过期，让训练前自检把这件事顶出来。
            self._feature_failed.update(code for code, _ in failed)
            self._selfheal_error = f'{len(failed)} 只自愈后重算特征失败'
        else:
            print(f'✓ {len(codes)} 只已补齐复权列并重算特征')

        # KEY_ADJUST 的登记由 adjust_factor.materialize 自己完成（rows=实际 UPDATE
        # 影响的行数）；这里再登记一次会用「该股全部行情行数」覆盖掉那个口径。
        rows = _count_daily_rows(self.db.db_path, codes)
        detail = f'stocks={len(codes)}只'
        # 本轮有重算失败或其它特征计算失败（_feature_failed）时都不登记 KEY_FEATURES：
        # 特征没算全却给 fresh 会让 selfcheck 误报绿灯。
        if not failed and not self._feature_failed:
            provenance.record(self.db.db_path, key=provenance.KEY_FEATURES,
                              scope=f'{len(codes)}只（更新流程内自愈）', rows=rows,
                              detail=detail)

    def update_all_stocks(self, mode: str = 'incremental',
                          stock_codes: List[str] = None) -> dict:
        """批量更新所有股票数据，支持中断续传。

        Returns:
            summary dict：五个结果桶的计数、实际写入行数、待补复权列的股票数。
        """
        pool_type = 'selected' if mode == 'train' else 'all'

        summary = {
            'mode': mode, 'total': 0, 'updated': 0, 'current': 0,
            'no_new_data': 0, 'partial_gate': 0, 'failed': 0,
            'rows_written': 0, 'feature_pending': 0, 'feature_failed': 0,
            'failed_stocks': [], 'partial_stocks': [], 'error': None,
        }

        if not self.login():
            print("无法登录数据源，退出更新")
            summary['error'] = 'login_failed'
            return summary

        self._feature_pending = set()
        self._feature_failed = set()
        self._selfheal_error = None
        # 模块级 _pending_basis 跨轮共享；每轮从空开始，避免同一进程里的上一轮
        # 股票在本轮再被补一遍。
        _pending_basis.clear()

        # 检查是否有未完成的进度
        progress = _load_progress()
        completed_codes = set()
        resume_codes = []
        carried_partial = []

        if progress and not stock_codes:
            prev_mode = progress.get('mode', '')
            prev_completed = progress.get('completed', [])
            prev_failed = progress.get('failed', [])
            prev_pending = progress.get('pending')
            prev_partial = progress.get('partial', [])
            pending_desc = '（旧进度不含待尝试尾部）' if prev_pending is None \
                else f'，待尝试 {len(prev_pending)} 只'
            print(f"\n发现未完成的 {prev_mode} 更新进度：已完成 {len(prev_completed)} 只，"
                  f"失败 {len(prev_failed)} 只{pending_desc}"
                  f"，需 check.py 修复 {len(prev_partial)} 只")
            resume = input("是否从断点继续？(Y/n): ").strip().lower()
            if resume != 'n':
                completed_codes = set(prev_completed)
                if prev_pending is None:
                    # 旧进度文件没有 pending：沿用原逻辑，只重试 failed。
                    resume_codes = list(prev_failed)
                else:
                    resume_codes = sorted((set(prev_pending) | set(prev_failed))
                                          - completed_codes)
                carried_partial = list(prev_partial)
                print(f"将从断点继续，跳过 {len(completed_codes)} 只已完成股票，"
                      f"待重试/补做 {len(resume_codes)} 只")
                if carried_partial:
                    print(f"上一轮需 check.py 修复的股票继续计入本轮："
                          f"{', '.join(carried_partial[:20])}"
                          f"{'...' if len(carried_partial) > 20 else ''}")
            else:
                _clear_progress()

        try:
            if stock_codes:
                codes_to_update = stock_codes
                print(f"\n更新指定股票：{len(stock_codes)} 只")
            elif resume_codes:
                codes_to_update = resume_codes
                print(f"\n重试/补做未完成股票：{len(codes_to_update)} 只")
            elif mode == 'full':
                print("\n全量更新模式：获取所有 A 股数据")
                all_stocks = self.get_all_a_shares()
                codes_to_update = [code for code, _ in all_stocks]
                print(f"获取到 {len(codes_to_update)} 只股票")
                if not codes_to_update:
                    # 无股票可拉不是「已完成」：数据源取列表失败时这里返回空，
                    # 继续跑会把空轮次登记成成功。
                    print("✗ 全量模式股票列表为空（数据源未返回任何 A 股），本轮中止")
                    summary['error'] = 'empty_stock_list'
                    return summary
            else:
                codes_to_update = self.db.get_pool_stocks(pool_type)
                print(f"\n增量更新模式：更新 {len(codes_to_update)} 只已有股票 (pool={pool_type})")

            if self.enable_backup:
                self.db.backup_database()

            counts = {'updated': 0, 'current': 0, 'no_new_data': 0,
                      'partial_gate': len(carried_partial), 'failed': 0}
            failed_stocks = []
            # partial 名单跨轮保留：上一轮需 check.py 修复的股票本轮仍算未了结。
            partial_stocks = list(carried_partial)
            rows_written_total = 0
            consecutive_fail = 0
            incremental = (mode != 'full')
            total = len(codes_to_update)
            aborted = False
            i = 0

            def _pending_tail(start_idx: int) -> List[str]:
                """本轮尚未尝试的尾部代码；start_idx 是下一只的 0-based 下标。"""
                return [c for c in codes_to_update[start_idx:] if c not in completed_codes]

            def _save_current_progress(pending: List[str]) -> None:
                _save_progress({
                    'mode': mode,
                    'completed': sorted(completed_codes),
                    'failed': sorted(failed_stocks),
                    'pending': pending,
                    'partial': sorted(partial_stocks),
                    'timestamp': datetime.datetime.now().isoformat()
                })

            def _fill_summary(error=None) -> dict:
                summary.update({
                    'total': total,
                    'updated': counts['updated'],
                    'current': counts['current'],
                    'no_new_data': counts['no_new_data'],
                    'partial_gate': counts['partial_gate'],
                    'failed': len(failed_stocks),
                    'rows_written': rows_written_total,
                    'feature_pending': len(self._feature_pending),
                    'feature_failed': len(self._feature_failed),
                    'feature_pending_stocks': sorted(self._feature_pending),
                    'feature_failed_stocks': sorted(self._feature_failed),
                    'failed_stocks': list(failed_stocks),
                    'partial_stocks': list(partial_stocks),
                    'selfheal_error': self._selfheal_error,
                    'error': error,
                })
                return summary

            try:
                for i, stock_code in enumerate(codes_to_update, 1):
                    if stock_code in completed_codes:
                        continue
                    print(f"[{i}/{total}] 更新 {stock_code}...", end=" ")
                    try:
                        status, rows_written = self.update_single_stock(
                            stock_code, incremental, pool_type)
                    except Exception as e:
                        print(f"✗ 异常：{e}")
                        status, rows_written = 'failed', 0

                    counts[status] += 1
                    rows_written_total += rows_written
                    if status == 'failed':
                        failed_stocks.append(stock_code)
                        consecutive_fail += 1
                    else:
                        consecutive_fail = 0
                        # 已尝试且结论明确：不需要下一次重拉。partial_gate 要修的是
                        # 被门禁剔除的行（check.py），重跑同一段数据只会再次被剔除。
                        completed_codes.add(stock_code)
                        if status == 'partial_gate':
                            partial_stocks.append(stock_code)

                    # 连续失败 3 次 → 重连
                    if consecutive_fail >= 3:
                        print("\n  ⚠ 连续失败，尝试重新登录...")
                        self.logout()
                        time.sleep(3)
                        if self.login():
                            consecutive_fail = 0
                        else:
                            print("  ✗ 重连失败，终止更新")
                            aborted = True
                            break

                    if i % self._rate_limit_interval == 0:
                        time.sleep(1)

                    # 每 50 只股票保存一次进度（含未尝试的尾部）
                    if i % 50 == 0:
                        _save_current_progress(_pending_tail(i))

            except KeyboardInterrupt:
                # 中断发生在第 i 只上：它的结果未知，重跑一次比丢掉更安全，
                # 因此 pending 从当前这只（下标 i-1）算起。
                pending = _pending_tail(max(i - 1, 0))
                _save_current_progress(pending)
                print(f"\n\n⚠ 中断！已完成 {len(completed_codes)} 只，"
                      f"失败 {len(failed_stocks)} 只，待尝试 {len(pending)} 只")
                _print_stock_list('本轮中断前需 check.py 修复的股票：', partial_stocks)
                print("进度已保存，重新运行可选择断点续传。")
                return _fill_summary('interrupted')

            # 异常终止（重连失败）时**不能**删进度文件 —— 那会把「已完成的 N 只」
            # 一起抹掉，下次运行从零开始重拉。断点只在本轮真正跑完后才清。
            if aborted:
                _save_current_progress(_pending_tail(i))
                print(f"\n⚠ 更新被中断（重连失败）。已完成 {len(completed_codes)} 只，"
                      f"失败 {len(failed_stocks)} 只，待尝试 {len(_pending_tail(i))} 只；"
                      "进度已保存，重新运行可选断点续传。")
                _print_stock_list('本轮中断前需 check.py 修复的股票：', partial_stocks)
                return _fill_summary('reconnect_failed')

            # 本轮正常完成，completed/pending 已不再需要续传，删除进度文件。
            _clear_progress()

            # 自愈：本轮新抓到的股票若还没有复权列，补因子 → 物化 → 重算特征。
            # 这一步原来只写在文档里（且运维流水线里还漏了），现在是更新流程自身的一环。
            self._resolve_pending_basis()

            self.db.report_gate_stats()

            # 登记 ingestion 血缘：后续 adjust/features/audit 的新鲜度都以它为基准。
            # total == 0 时**不登记** —— 那通常意味着数据源取股票列表失败
            # （get_all_a_shares 异常时静默返回 []），把它记成 fresh 会让 selfcheck 误报绿灯。
            # 本轮有失败（failed / partial_gate / feature_failed / 自愈失败）时同样不登记：
            # 失败残留配上 fresh 血缘，selfcheck 就再也看不见它。
            has_failure = (bool(failed_stocks) or counts['partial_gate']
                           or bool(self._feature_failed) or bool(self._selfheal_error))
            if total == 0:
                print("⚠ 本轮没有可更新的股票（数据源返回空列表？），不登记 ingestion 血缘")
            elif has_failure:
                print(f"✗ 本轮存在失败（failed={len(failed_stocks)} "
                      f"partial_gate={counts['partial_gate']} "
                      f"feature_failed={len(self._feature_failed)}"
                      f"{' 自愈失败' if self._selfheal_error else ''}），"
                      f"**不登记** {provenance.KEY_INGEST} fresh；旧记录保留并自然过期")
            else:
                provenance.record(self.db.db_path, key=provenance.KEY_INGEST,
                                  scope=f'mode={mode} pool={pool_type}',
                                  rows=rows_written_total,
                                  detail=(f'updated={counts["updated"]}只 '
                                          f'current={counts["current"]}只 '
                                          f'no_new_data={counts["no_new_data"]}只 '
                                          f'partial={counts["partial_gate"]}只 '
                                          f'failed={len(failed_stocks)}只 '
                                          f'feature_failed={len(self._feature_failed)}只; '
                                          f'rows={rows_written_total}行'))

            print("*" * 32 + " 更新完成统计 " + "*" * 32)
            print(f"更新(updated)：{counts['updated']}/{total}")
            print(f"已最新(current)：{counts['current']}")
            print(f"拉取成功但无新数据(no_new_data)：{counts['no_new_data']}")
            print(f"门禁截断(partial_gate)：{counts['partial_gate']}")
            print(f"失败(failed)：{len(failed_stocks)}")
            print(f"实际写入：{rows_written_total} 行")
            print(f"待补复权列(feature_pending)：{len(self._feature_pending)} 只")
            print(f"特征计算失败(feature_failed)：{len(self._feature_failed)} 只")
            if self._selfheal_error:
                print(f"复权/特征自愈失败：{self._selfheal_error}")

            _print_stock_list('失败的股票：', failed_stocks)
            _print_stock_list('门禁截断需 check.py 修复的股票：', partial_stocks)
            _print_stock_list('特征计算失败的股票：', sorted(self._feature_failed))

            return _fill_summary()

        finally:
            self.logout()

    @staticmethod
    def _format_stock_code(stock_code: str) -> Optional[str]:
        if stock_code.startswith('6') or stock_code.startswith('9'):
            return f"sh.{stock_code}"
        elif stock_code.startswith('0') or stock_code.startswith('3'):
            return f"sz.{stock_code}"
        else:
            return None


class AKShareDataUpdater(StockDataUpdater):
    """基于 AKShare 的数据更新器"""

    _rate_limit_interval = 5  # AKShare 限流更严格

    def __init__(self, db: DatabaseManager, backup: bool = True):
        super().__init__(db, backup)
        import akshare as ak
        self.ak = ak

    def login(self) -> bool:
        return True

    def logout(self):
        pass

    def get_all_a_shares(self) -> List[Tuple[str, str]]:
        try:
            df = self.ak.stock_zh_a_spot_em()
            stock_list = []
            for _, row in df.iterrows():
                code = str(row['代码'])
                name = str(row['名称'])
                if code.startswith(('6', '0', '3')):
                    stock_list.append((code, name))
            return stock_list
        except Exception as e:
            print(f"✗ AKShare 获取股票列表失败：{e}")
            return []

    def fetch_stock_data(self, stock_code: str, start_date: str = None) -> Optional[pd.DataFrame]:
        """抓取单只行情。

        契约：请求失败返回 None（调用方记 failed）；请求成功但数据源返回空结果
        返回空 DataFrame（调用方记 no_new_data，对应停牌/退市/区间内无新行）。
        AKShare 的 `stock_zh_a_hist` 对空结果返回空表而不是报错，两种情形必须分开。
        """
        try:
            # end_date 同样收口到最近已收盘交易日，理由见父类同名方法的说明
            cutoff = self._latest_possible_trading_date()
            end_date = str(cutoff)
            query_start = start_date.replace('-', '') if start_date else "20100101"

            df = self.ak.stock_zh_a_hist(
                symbol=stock_code,
                period="daily",
                start_date=query_start,
                end_date=end_date,
                adjust=""
            )

            if df is None:
                return None
            if len(df) == 0:
                return pd.DataFrame()

            return normalize_stock_df(df, source='akshare', volume_scale_factor=100.0)

        except Exception as e:
            print(f"✗ {stock_code} AKShare 获取失败：{e}")
            return None


def create_updater(db: DatabaseManager, data_source: str = 'akshare', backup: bool = True):
    """工厂函数：根据数据源创建对应的更新器"""
    if data_source == 'akshare':
        return AKShareDataUpdater(db, backup)
    else:
        return StockDataUpdater(db, backup)
