#!/usr/bin/env python3
"""
equinet-data-manager 交互式入口

    python -m equinet_data_manager

所有菜单项都作用在 `paths.DB_PATH` 指向的库上（本仓库下的 `data/equinet.db`）。
"""

import sys

from .database import DatabaseManager
from .paths import DATA_DIR, DB_PATH
from .settings import resolve_data_source


def print_header():
    print("\n" + "=" * 56)
    print("  equinet-data-manager")
    print("=" * 56)
    print(f"  数据目录: {DATA_DIR}")
    print(f"  数据库:   {DB_PATH}")
    print("-" * 56)
    print(" 0. SQL 控制台    (手动执行 SQL)")
    print(" 1. 更新数据      (外部同步 + 门禁；末尾自动补复权/特征)")
    print(" 2. 筛选股票      (全量池 → 训练池)")
    print(" 3. 检查数据质量  (联网比对与修复)")
    print(" 4. 数据库状态")
    print(" 5. 备份数据库")
    print(" 6. 离线质量审计  (扫当前生效池 → data_issues)")
    print(" 7. 采集逐日状态  (tradestatus/isST，PIT 池的前置)")
    print(" 8. 生成 PIT 池   (逐日市值 + 逐日非ST)")
    print(" 9. 系统自检      (不变量断言)")
    print("10. 更新大盘指数  (index_daily：上证/深证/沪深300 等)")
    print("12. 采集复权因子  (除权事件因子，按股票水位线续拉)")
    print("11. 退出")
    print("=" * 56)


def handle_sql(db: DatabaseManager):
    """SQL 控制台"""
    print("\n--- SQL 控制台 ---")
    print("输入 SQL 语句执行，输入空行或 quit 返回主菜单")

    while True:
        try:
            sql = input("\nSQL> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not sql or sql.lower() in ('quit', 'exit', 'q'):
            break

        is_select = sql.upper().lstrip().startswith('SELECT')
        try:
            if is_select:
                cursor = db._conn.execute(sql)
                columns = [desc[0] for desc in cursor.description] if cursor.description else []
                rows = cursor.fetchall()
                if columns:
                    print(' | '.join(columns))
                    print('-' * (len(' | '.join(columns))))
                    for row in rows[:50]:
                        print(' | '.join(str(v) for v in row))
                    if len(rows) > 50:
                        print(f"... 共 {len(rows)} 行 (仅显示前 50 行)")
                    elif rows:
                        print(f"({len(rows)} 行)")
                else:
                    print("（无结果）")
            else:
                cursor = db._conn.execute(sql)
                db._conn.commit()
                print(f"✓ 执行成功，影响 {cursor.rowcount} 行")
        except Exception as e:
            print(f"✗ 错误: {e}")


def handle_update(db: DatabaseManager):
    """更新数据"""
    print("\n--- 更新数据 ---")
    print("模式:")
    print("  1. 增量更新 (更新全量池已有股票)")
    print("  2. 全量更新 (拉取所有 A 股)")
    print("  3. 训练更新 (更新训练池股票，快速)")
    print("  0. 返回")

    choice = input("请选择模式 [1-3]: ").strip()
    mode_map = {'1': 'incremental', '2': 'full', '3': 'train'}
    mode = mode_map.get(choice)
    if mode is None:
        print("返回主菜单")
        return

    custom_stocks = input("指定股票代码 (留空=全部，空格分隔): ").strip()
    stock_codes = custom_stocks.split() if custom_stocks else None

    backup = input("是否备份？(Y/n): ").strip().lower()
    enable_backup = backup != 'n'

    data_source = resolve_data_source()
    from .update import create_updater
    updater = create_updater(db, data_source, enable_backup)
    summary = updater.update_all_stocks(mode, stock_codes)
    if summary and (summary.get('failed') or summary.get('partial_gate')
                    or summary.get('feature_failed') or summary.get('selfheal_error')
                    or summary.get('error')):
        return 1
    return 0


def handle_select(db: DatabaseManager):
    """筛选股票"""
    print("\n--- 筛选股票 ---")

    dry_run = input("仅预览不修改？(y/N): ").strip().lower() == 'y'

    from .select import run_select
    try:
        selected = run_select(db, dry_run=dry_run)
    except (RuntimeError, ValueError) as e:
        # 筛选是「静默筛错」的高危环节（ST 过滤失效 / 空结果清池）。
        # 这些失败必须显式中止，不能带着错的池继续跑。
        print(f"\n✗ 筛选中止：{e}")
        print("  未对 selected 池做任何修改。")
        return

    if dry_run:
        print(f"\n预览: 筛选出 {len(selected)} 只股票")
        if selected[:10]:
            print(f"  前10只: {', '.join(selected[:10])}")
            if len(selected) > 10:
                print(f"  ... 共 {len(selected)} 只")


def handle_check(db: DatabaseManager):
    """检查数据质量"""
    print("\n--- 检查数据质量 ---")

    pool_choice = input("检查池 (1=全量池all, 2=训练池selected) [1]: ").strip()
    pool_type = 'selected' if pool_choice == '2' else 'all'

    days_input = input("检查最近天数 [100]: ").strip()
    check_days = int(days_input) if days_input else 100

    verbose = input("详细输出？(y/N): ").strip().lower() == 'y'
    backup = input("检查前备份？(Y/n): ").strip().lower() != 'n'

    custom_stocks = input("指定股票 (留空=全部): ").strip()
    stock_codes = custom_stocks.split() if custom_stocks else None

    data_source = resolve_data_source()
    from .check import create_checker
    checker = create_checker(db, data_source, check_days, backup)
    checker.run_full_check(stock_codes, pool_type, verbose)


def handle_status(db: DatabaseManager):
    """显示数据库状态"""
    print("\n--- 数据库状态 ---")

    stats = db.get_db_stats()
    print(f"数据库路径: {db.db_path}")
    print(f"数据库大小: {stats['db_size_mb']:.1f} MB")
    print(f"总行情数据: {stats['total_rows']:,} 条")
    print(f"总股票数:   {stats['total_stocks']}")
    print(f"全量池(all):      {stats['all_count']} 只")
    print(f"训练池(selected):  {stats['selected_count']} 只")
    print(f"缺特征股票:  {stats['stocks_missing_features']} 只")

    if stats['date_range'][0]:
        print(f"日期范围:   {stats['date_range'][0]} ~ {stats['date_range'][1]}")

    names = db.get_index_names()
    print(f"大盘指数:   {stats['index_count']} 只 / {stats['index_rows']:,} 条")
    if stats['index_date_range'][0]:
        print(f"指数范围:   {stats['index_date_range'][0]} ~ {stats['index_date_range'][1]}"
              f"（{'、'.join(names.values()) if names else '未登记名称'}）")


def handle_backup(db: DatabaseManager):
    """备份数据库"""
    print("\n--- 备份数据库 ---")
    db.backup_database()


def _run_with_argv(module, argv):
    """以指定命令行参数调用模块的 main()"""
    old = sys.argv
    sys.argv = argv
    try:
        module.main()
    finally:
        sys.argv = old


def _ask_workers() -> int:
    """并行度。默认取 contract.MAX_WORKERS（本机 31.7 GB 且与用户共用，
    `min(cpu_count(), 8)` 这种按核数定的默认值曾把机器压死过一次）。"""
    from .contract import MAX_WORKERS
    s = input(f"并行度 [{MAX_WORKERS}]（本机内存受限，别按核数填）: ").strip()
    return int(s) if s.isdigit() and int(s) > 0 else MAX_WORKERS


def handle_quality_audit(db: DatabaseManager):
    """离线数据质量审计（不联网，不修改行情数据）"""
    from .contract import CURRENT_POOL
    print("\n--- 离线数据质量审计 ---")
    print("扫描 OHLC 自洽性 / 非有限数 / 零成交 / 占位垃圾行 / vwap 量纲 / 真错价 / 僵尸价格。")
    print("产出 data_issues（逐条问题日），训练侧用 SAMPLING 展开成")
    print("被污染的采样位置后跳过。**扫描范围必须等于训练用的池**，否则会有股票")
    print("没有任何质量筛查就进训练集（自检会拦）。")

    pool = input(f"扫描池 (1=全量池all, 2=训练池selected, 3=PIT池) [{CURRENT_POOL}]: ").strip()
    pool = {'1': 'all', '2': 'selected', '3': 'pit'}.get(pool, CURRENT_POOL)
    write = input("结果写入 data_issues 并登记 provenance？(Y/n): ").strip().lower() != 'n'

    argv = ['audit', '--db', db.db_path, '--pool', pool, '--workers', str(_ask_workers())]
    if write:
        argv.append('--write')

    from . import audit
    _run_with_argv(audit, argv)


def handle_fetch_status(db: DatabaseManager):
    """采集逐日 tradestatus / isST"""
    print("\n--- 采集逐日交易状态与 ST 标记 ---")
    print("PIT 池排除「当时是 ST」的股票靠它；判定库里零成交行是停牌还是噪声也靠它。")
    print("全市场约 2,000 万行，4 进程约 30-50 分钟。中断后可断点续拉。")

    only_missing = input("按股票水位线续拉（只补已有股票的新日期）？(y/N): ").strip().lower() == 'y'
    argv = ['fetch_status', '--db', db.db_path, '--fetch',
            '--workers', str(_ask_workers())]
    if only_missing:
        argv.append('--only-missing')

    from . import fetch_status
    _run_with_argv(fetch_status, argv)


def handle_adjust_factor(db: DatabaseManager):
    """采集后复权因子（除权事件）"""
    print("\n--- 采集复权因子 ---")
    print("按除权事件记录每只股票的后复权因子；新的除权事件没进库，")
    print("复权价就会把「除权缺口」当成真实下跌。")

    only_missing = input("按股票水位线续拉（只补最大除权日之后的新事件）？(y/N): ").strip().lower() == 'y'
    recheck = False
    if only_missing:
        recheck = input("对「从未除权」的股票也全量复核（较慢）？(y/N): ").strip().lower() == 'y'
    materialize = input("是否随后物化复权列？(Y/n): ").strip().lower() != 'n'

    argv = ['adjust_factor', '--db', db.db_path, '--fetch',
            '--workers', str(_ask_workers())]
    if only_missing:
        argv.append('--only-missing')
    if recheck:
        argv.append('--recheck-no-event')
    if materialize:
        argv.append('--materialize')

    if materialize:
        print("本次先更新事件表，随后物化复权列。")
    else:
        print("本次只更新事件表；未物化的话复权价不会变，需再跑 "
              "adjust_factor --materialize 或菜单 1。")
    from . import adjust_factor
    _run_with_argv(adjust_factor, argv)


def handle_selfcheck(db: DatabaseManager):
    """系统自检"""
    print("\n--- 系统自检 ---")
    print("把「系统内部是否自洽」编码成可执行断言：契约列存在性、复权物化、")
    print("特征完整性、审计范围=训练池、派生状态新鲜度。")
    fast = input("只跑快速档（不做全库扫描，秒级）？(Y/n): ").strip().lower() != 'n'

    argv = ['selfcheck', '--db', db.db_path]
    if fast:
        argv.append('--fast')

    from . import selfcheck
    _run_with_argv(selfcheck, argv)


def handle_pit_pool(db: DatabaseManager):
    """生成 Point-in-Time 股票池"""
    print("\n--- 生成 PIT 股票池 ---")
    print("逐日重算流通市值 = amount × 100 / exchange，按日判定入池资格。")
    print("入池条件含「当日非 ST」（来自 stock_status），故需先跑「7. 采集逐日状态」。")
    print("退市股在其存续期内仍保留 —— 这正是修正幸存者偏差的关键。")

    days = input("最短连续区间天数 [60]: ").strip()
    min_run = int(days) if days.isdigit() else 60
    write = input("写入 pool_membership 表？(Y/n): ").strip().lower() != 'n'

    argv = ['pit_pool', '--db', db.db_path, '--min-run-days', str(min_run),
            '--workers', str(_ask_workers())]
    if write:
        argv.append('--write')

    from . import pit_pool
    _run_with_argv(pit_pool, argv)


def handle_index_update(db: DatabaseManager):
    """更新大盘指数行情"""
    print("\n--- 更新大盘指数 ---")
    from .index_data import INDEX_REGISTRY
    print("默认清单: " + '、'.join(f'{c}({n})' for c, n in INDEX_REGISTRY))
    print("指数表与个股表分开：代码带 sh./sz. 前缀，字段含前收与涨跌幅。")

    codes = input("指定指数代码 (留空=默认清单，空格分隔): ").strip()
    full = input("全量重拉（忽略库内进度）？(y/N): ").strip().lower() == 'y'
    prune = input("清理不在默认清单/本次指定里的指数（--prune）？(y/N): ").strip().lower() == 'y'

    argv = ['index_data', '--db', db.db_path]
    if codes:
        argv += ['--codes'] + codes.split()
    if full:
        argv.append('--full')
    if prune:
        argv.append('--prune')

    from . import index_data
    _run_with_argv(index_data, argv)


def main():
    """主交互循环"""
    db = DatabaseManager()
    exit_code = 0

    try:
        while True:
            print_header()
            choice = input("请选择 [0-12]: ").strip()

            if choice == '0':
                handle_sql(db)
            elif choice == '1':
                # 退出码取会话内累计最大值，只增不减：下一次 update 成功也不会重置，
                # 本轮出现过失败则进程最终以 1 退出。其它 handler 返回 None，按 0 处理。
                exit_code = max(exit_code, handle_update(db) or 0)
            elif choice == '2':
                handle_select(db)
            elif choice == '3':
                handle_check(db)
            elif choice == '4':
                handle_status(db)
            elif choice == '5':
                handle_backup(db)
            elif choice == '6':
                handle_quality_audit(db)
            elif choice == '7':
                handle_fetch_status(db)
            elif choice == '8':
                handle_pit_pool(db)
            elif choice == '9':
                handle_selfcheck(db)
            elif choice == '10':
                handle_index_update(db)
            elif choice == '11':
                print("退出")
                break
            elif choice == '12':
                handle_adjust_factor(db)
            else:
                print("无效选择，请重试")

    except KeyboardInterrupt:
        print("\n中断退出")
    finally:
        db.close()

    sys.exit(exit_code)


if __name__ == '__main__':
    main()
