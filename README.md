# equinet-data-manager

EquiNet 的数据仓库与数据维护工具。行情数据库、数据契约、抓数/质检/审计/自检流水线都在这里，
训练侧（EquiNet 仓库）只读库、只 import 契约，不含任何数据维护代码。

本仓库是 EquiNet 的专职数据层：它按 EquiNet 需要的数据格式与数据类型提供结构，
需要新东西就在这里加模块，不改 EquiNet 的数据访问代码。别的项目要用同一份副本数据，
也指向这个仓库即可。

## 对外边界

训练侧只需要一个路径就能定位数据：

```python
DATA_MANAGER_ROOT = os.path.join(os.path.dirname(PROJECT_ROOT), 'equinet-data-manager')
DB_PATH = os.path.join(DATA_MANAGER_ROOT, 'data', 'equinet.db')
```

除此之外它只用 `equinet_data_manager.contract` —— 采样几何、样本列语义、股票池口径、
特征基准的唯一定义处。

## 目录结构

```
equinet-data-manager/
├── data/                      # 全部可变状态（不入库）
│   ├── equinet.db             # SQLite 行情库
│   ├── backup/                # 数据库备份
│   └── update_progress.json   # 增量更新断点
├── equinet_data_manager/
│   ├── paths.py               # 数据位置唯一定义处
│   ├── contract.py            # 数据契约（只依赖标准库）
│   ├── settings.py            # 数据源选择
│   ├── database.py            # 库操作与写入门禁
│   ├── update.py              # 增量/全量/训练池更新
│   ├── index_data.py          # 大盘指数行情（index_daily / index_meta）
│   ├── check.py               # 联网质检与修复
│   ├── quality.py             # 门禁规则与离线扫描
│   ├── audit.py               # 离线质量审计 → data_issues
│   ├── adjust_factor.py       # 后复权因子采集与物化
│   ├── features.py            # MA / MACD / 布林带
│   ├── pit_pool.py            # 逐日股票池
│   ├── fetch_status.py        # 逐日 tradestatus / isST
│   ├── provenance.py          # 派生状态血缘
│   ├── selfcheck.py           # 不变量自检
│   └── __main__.py            # 交互式菜单
├── pyproject.toml
└── requirements.txt
```

## 使用

```bash
pip install -r requirements.txt      # 或 pip install -e . （把 [fetch] 一起装上）

python -m equinet_data_manager            # 交互式菜单（更新 / 筛选 / 质检 / 审计 / PIT / 自检）
python -m equinet_data_manager.index_data # 大盘指数（增量补齐；--full 全量重拉；--prune 清理不在清单/本次代码里的指数）
python -m equinet_data_manager.audit --write --pool pit
python -m equinet_data_manager.selfcheck --fast
```

数据目录固定是本仓库下的 `data/`；要从别的目录启动也没关系，路径按文件位置推，不看工作目录。

## 数据模型

- `stock_daily`：日行情（OHLCV、成交额、换手率、vwap、9 个衍生特征、后复权列、复权因子）
- `index_daily`：大盘指数日行情（开高低收、前收、成交量、成交额、涨跌幅）
- `index_meta`：指数代码 ↔ 名称
- `stock_pool`：今日口径的股票池（`all` / `selected`）
- `pool_membership`：PIT 池的逐日区间（当前生效池）
- `stock_status`：逐日交易状态与 ST 标记
- `data_issues`：逐条问题日（离线审计产出）
- `data_meta`：每份派生状态的血缘与新鲜度
- `adjust_factor`：除权事件级复权因子
- `stock_metadata` / `schema_info`

个股行情的写入路径只有一条：`DatabaseManager.upsert_daily_data`，所有落库都过写入门禁
（`quality.gate_dataframe`），结构性非法的行直接拒绝入库。指数走 `upsert_index_data`，
门禁收口同样在 `DatabaseManager` 里（规则集是 `quality.INDEX_HARD_RULES`）。

### 大盘指数

`index_daily` 的代码带交易所前缀（`sh.000001` 上证指数、`sz.399001` 深证成指），
不用裸 6 位码 —— 个股表的 `000001` 是平安银行，裸码混用必然撞车。列也刻意与个股表
不同：没有换手率 / vwap / 复权，多了前收 `preclose` 与 `pct_chg`（涨跌幅，百分数）。

- 只从 baostock 取，与个股源 `settings.DATA_SOURCE` 解耦；默认清单 9 只宽基
  （上证指数、上证50、沪深300、中证500、中证1000、深证成指、深证100、中小100、创业板指），
  `--codes` 可加任意 baostock 指数。baostock 没有科创板指数（科创50 查不到历史）。
- 默认起点 2010-01-01（与个股库对齐），`--start` 可追更早。`--full` 只从起点重拉，
  不删除其它代码；清理是显式 `--prune`（删除不在 `INDEX_REGISTRY ∪ --codes` 的行情，
  并同步删除 `index_meta`）。非 full 校验本轮请求 + 库内实际存在的默认清单代码，
  full 才校验清理后库内全部代码。
- 写入门禁用 `quality.INDEX_HARD_RULES`：只查「非有限数 + 点位自洽」，
  点位自洽带 2e-4 相对容差（指数是聚合后舍入，末位级矛盾不算错，见 `INDEX_OHLC_TOL`）；
  个股的停牌 / vwap / 零成交规则不适用于指数。
- 已知源端缺口：中证1000 缺 2011 全年 243 个交易日。指数更新登记
  `index_daily.ingest` 血缘，个股更新后没跟着更新指数会在自检里显示过期。

## 与 EquiNet 的契约

- 训练侧 `src/config.py` 从本包 import 契约并做启动断言（列数、下标、污染半径）。
- 训练启动前调用 `equinet_data_manager.selfcheck.prerequisites()`，校验审计范围=训练池、
  派生状态未过期、契约列在库里真实存在；`STRICT_SELFCHECK=True` 时有 error 直接中止训练。
- 训练侧对库**只读**，写入只发生在本仓库。
- `DEAL_SAMPLING`：决策任务（上下文槽位数、持仓上限、决策污染半径）的几何。
  与监督任务的 `SAMPLING` 相互独立，改它不影响监督链路。
- `index_daily` / `index_meta` 对下游是公开只读数据：任何项目要大盘基准直接查这两张表，
  取数代码不必再各自维护指数抓取。
