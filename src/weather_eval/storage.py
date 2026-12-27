"""数据存档层。

所有数据以 JSON 落盘到 <项目根>/data/ 下，随 main 末尾的单个数据快照提交保存
（每轮 Action 只替换该数据提交，代码提交历史照常追踪，不累积数据历史）：
  data/obs/{station_id}/{YYYY-MM}.json           观测（按时间键去重合并）
  data/forecasts/{station_id}/{model}/{issue}.json  起报快照（幂等，当月的热层）
  data/forecasts/{station_id}/{model}/{YYYY-MM}.json.gz  已结束月份的月度 bundle（冷层）
  data/metrics/{period}/{file}.json              评估结果（月度摘要随快照长期保存，见 §体积治理）
  data/manifest/{period}.json                    哈希链清单

写入采用"临时文件 + 原子 rename"避免半文件；观测月文件与预报快照的读-改-写
合并窗口都用文件锁（POSIX flock，锁文件 *.lock 不入 git）保护——CI 有
concurrency 组兜底，本地多进程并发抓取时无锁会丢合并更新或重复写。
读取容错：损坏文件（git 冲突残留、外部改写等导致 JSONDecodeError）告警并跳过，
不拖垮整体评估/报告。

--------------------------------------------------------------- 体积治理（2026-09）
**问题的第一性原理**：本项目的预报快照是**只增不减的证据流**（实测 ~170 份/天、
单份中位 18.9 KB、约 2.8 MB/天），而 git 会永久保存每一个版本。于是仓库体积
单调增长，与"能否持续自动化运行"直接冲突。两个独立的增长机制必须分开治理：

  (1) **新数据的字节数**——由布局决定。实测单份快照的 59.8% 是**同一条时间轴**
      （`hourly_time` 在 27 个模型间几乎完全相同），而逐文件 gzip 完全吃不到这份
      跨快照冗余。
  (2) **git 永久保存每个版本**——工作区压缩只能减缓、不能封顶。真正的封顶只有两条
      路：让数据离开仓库（保留期），或重写历史（人工决策，见 README）。

本模块负责 (1) 与保留期的机械部分：把**已结束的自然月**的逐份快照合并成一份
`{YYYY-MM}.json.gz`（容器格式见 `BUNDLE_MARK`）。实测收益（单站 27 模型 17.0 MB
原始 JSON）：

    逐文件 gzip      1.95 MB（8.7×）     ← 旧 `archive` 命令的口径
    月度 bundle gzip 0.70 MB（24.2×）    ← 现在：再省 66%
    文件数           4119 份 → 27 份/月/站

**冻结不变量**：bundle 一经写出即永不重写（与 `reports/monthly/` 的冻结档案同一
哲学）。这不是为了省事，而是为了让 git 侧可预测——一份永不改动的 .gz 在 git 里
只存一次，不产生任何后续 delta；而"每月重新打包一次"会让每个版本都是全新 blob，
把省下的字节又还给 git。

**安全不变量**：先写临时文件 → **解压回读并逐份比对** → 原子改名 → **最后才删除
源文件**。中途任何一步失败，源 `.json` 都原封不动（沿用 `_atomic_gzip_replace` 的
纪律：绝不允许出现"半截归档 + 源文件已删"）。

**口径不变**：读取侧（`list_forecast_snapshots`）对 bundle 与散装 `.json` 一视同仁，
并把两层展开成同一批快照。归档因此**不改变任何指标口径，也不改变 Merkle 根**——
后者由回归测试钉死（`test_bundle_preserves_merkle_root`）。
"""
from __future__ import annotations

import fcntl
import gzip
import json
import math
import logging
import os
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .timeutil import BEIJING, now_beijing, ym

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 月度 bundle 容器格式版本。容器是自描述的（带 BUNDLE_MARK），读取侧据此区分
# "一份快照"与"一包快照"——两种 .gz 在同一目录里共存也不会被搞混。
BUNDLE_MARK = "__bundle__"
BUNDLE_SCHEMA_VERSION = 1
BUNDLE_SUFFIX = ".json.gz"

# 观测记录里"不参与变化比较"的字段：source 记录的是这条实况由哪条链路抓回来
# （抓取通道的元数据，不是可测量的实况值），revisions 是历史数组本身，filled_by
# 是 obs/chain 要素级补位的留痕（哪些要素由哪个低优先级源补的值）——三者都是
# "这条记录怎么来的"，不是"实况是多少"。
_PROVENANCE_KEYS = frozenset({"source", "revisions", "filled_by"})

# 数据版本号：本进程内每次观测/快照写路径落盘后 +1。evaluate._preload 据此缓存
# "一次全量读盘"的解析结果——同一进程里 report→health→月度重建不需要各自再把
# 数千个文件读一遍（版本变了缓存自动失效，正确性不依赖时序假设）。
_DATA_VERSION = 0


def data_version() -> int:
    return _DATA_VERSION


def _bump_data_version() -> None:
    global _DATA_VERSION
    _DATA_VERSION += 1



def _root() -> Path:
    return Path(os.environ.get("WEATHER_EVAL_DATA_ROOT", PROJECT_ROOT / "data"))


@contextmanager
def _exclusive_lock(path: Path):
    """对目标文件的读-改-写窗口加进程间排他锁（flock，随进程退出自动释放）。

    仅覆盖"读最新 → 合并 → 写回"这一临界区；写入本身仍走原子 rename，
    因此即使锁意外失效也不会产生半文件，最多退化为丢更新（与无锁一致）。
    """
    # ⚠️ **绝不 unlink 锁文件**（第五轮 P2-2）：A 释放并删除锁文件后，此前已在
    # 该 inode 上排队的 B 拿到锁，而 C 打开的是**新建的同名文件**（另一个
    # inode）于是立刻也拿到锁——B 与 C 同时进入读-改-写临界区，`save_obs` 的
    # 合并更新会互相丢失。旧实现在 release 路径里 unlink，把三进程竞态从"理论
    # 上存在"变成了"每天 ~170 次机会"，代价只是换来不堆积孤儿文件。
    # 锁文件留在原处（空文件、不入 git，见 .gitignore），临界区安全性优先。
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _load_json(path: Path) -> Any | None:
    """读取 JSON（自动识别 .json.gz）；损坏文件告警并返回 None（调用方按缺失处理）。"""
    try:
        if path.suffix == ".gz":
            return _read_gz(path)
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, UnicodeDecodeError, OSError, EOFError) as e:
        logger.warning("存档文件损坏，已跳过: %s (%s)", path, e)
        return None


def _read_gz(path: Path) -> Any:
    """读 gzip 压缩的 JSON（失败时抛原始异常，由调用方决定是告警还是致命）。"""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _fsync_dir(d: Path) -> None:
    """同步目录项：rename 落盘后必须补的那一脚（对**机器掉电**而非进程崩溃）。

    只同步文件内容时，断电后可能出现"文件内容已落盘、但它挂到目录上的那一步
    没落盘"——文件整个消失。某些文件系统不支持同步目录，故一律吞掉 OSError：
    绝不因它让整次写入失败。
    """
    try:
        dir_fd = os.open(str(d), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _json_safe(obj: Any) -> Any:
    """递归把非有限浮点换成 None，使 payload 严格符合 RFC 8259。

    为什么必须做：`json.dump` 默认 `allow_nan=True`，会把 `float('inf')` 写成
    裸字面量 `Infinity`——那不是合法 JSON（Python 自己的 `json.loads` 能吃，
    其他任何语言的解析器都不能）。而预报源的 `_num_or_none` 只挡 NaN、不挡
    inf（accuweather / msn / qweather / fuxi 都是这样），一个上游的
    `"Temperature": {"Value": 1e999}` 或除法产物就能让**整份存档**变成别的
    工具读不了的文件；更隐蔽的是有限哨兵（999.0 °C）能通过 `isfinite` 过滤，
    被当成真样本算进 RMSE。

    选 None 而不是抛错：非有限值在语义上就是"这个点没有值"，与本项目
    缺测一律记 None 的口径一致；抛错会连带丢掉该快照其余所有正常点，把
    一个点的脏数据放大成一整份存档的损失。
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj
def _atomic_write_json(path: Path, obj: Any, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            # _json_safe 已把非有限值折成 None；allow_nan=False 是第二道闸：
            # 万一将来有人绕过它写入 inf，这里会**立刻报错**而不是产出非法 JSON。
            # indent=None（紧凑输出）留给机器消费的大文件：面向人的留痕数据
            # 保持 indent=2，diff 可读；导出件只被程序整读，紧凑省 30%+ 体积。
            json.dump(_json_safe(obj), f, ensure_ascii=False, indent=indent,
                      allow_nan=False)
            f.flush()
            os.fsync(f.fileno())   # 断电/panic 后"名字对、内容全零"比半截更毒
        os.chmod(tmp, 0o644)   # mkstemp 默认 0600，恢复常规读权限（部署/他人可读）
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        # os.fdopen 抛错时它还没接管 fd，描述符会就此泄漏——每天三次的长跑
        # 进程里，这种"一次泄漏一个 fd"最终会撞到 ulimit（审查 P2-2）。
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ------------------------------------------------- 派生缓存（可删、可重建）
# 这三样东西都是**派生物**，不是证据：文件清单指纹、快照哈希摘要、报告结果。
# 它们全部落在 `data/cache/`（.gitignore 覆盖），删掉之后一切照旧重算。
# 纪律：缓存命中只允许"跳过重复劳动"，绝不改变任何对外数字；键里必须包含
# 全部输入指纹，任何输入变化都使缓存失效（宁可多算一次，绝不给旧结论）。
_CACHE_DIRNAME = "cache"


def cache_root() -> Path:
    return _root() / _CACHE_DIRNAME


def forecast_catalog_digest() -> str | None:
    """`data/forecasts` 的**文件清单指纹**：路径 + 大小 + mtime_ns 的 SHA-256。

    为什么不是内容哈希：报告路径要判断的是"这批文件与上次是否同一批"，
    而内容哈希正是我们想省掉的那 6 秒。mtime/size 变化只会造成**误miss**
    （多算一次，结论正确），不会造成误命中；真正的完整性核对仍由 `verify`
    按内容重算（那条路径一行未改）。
    """
    import hashlib
    base = _root() / "forecasts"
    if not base.exists():
        return None
    h = hashlib.sha256()
    rows: list[tuple[str, int, int]] = []
    for dirpath, _dirnames, filenames in os.walk(base):
        for name in filenames:
            p = Path(dirpath) / name
            try:
                st = p.stat()
            except OSError:
                continue
            rows.append((str(p.relative_to(base)), st.st_size, st.st_mtime_ns))
    rows.sort()
    for rel, size, mtime in rows:
        h.update(f"{rel}\0{size}\0{mtime}\n".encode("utf-8"))
    return h.hexdigest()


def load_json_cache(kind: str, digest: str, max_entries: int = 4) -> Any | None:
    """读派生 JSON 缓存；缺失/损坏/版本不符一律返回 None（回退重算）。"""
    path = cache_root() / kind / f"{digest}.json"
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_json_cache(kind: str, digest: str, obj: Any,
                    max_entries: int = 4) -> None:
    """写派生 JSON 缓存，并把同类旧条目裁到 `max_entries` 条。

    写失败（只读挂载/配额）只打日志，绝不让报告失败——缓存是加速器，不是依赖。
    """
    path = cache_root() / kind / f"{digest}.json"
    try:
        _atomic_write_json(path, obj, indent=None)
    except OSError as e:
        logger.warning("派生缓存写入失败（%s/%s）：%s", kind, digest[:12], e)
        return
    try:
        entries = sorted(path.parent.glob("*.json"),
                         key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for old in entries[max_entries:]:
            old.unlink()
    except OSError:
        pass


# ------------------------------------------------------------------ 观测
def save_obs(station_id: str, records: list[dict]) -> int:
    """把一批观测记录合并写入该站当月文件，按时间键去重；返回新增/更新的条数。

    读-改-写全程持文件锁：两个进程并发保存同站观测时不会互相覆盖丢更新。

    **观测回改写进 revisions 数组而不是只打日志**（P2-2）：第三方观测源会修正
    早期错报，旧实现静默覆盖旧值，"当时的实况"从此不可复原——而实况是评估里
    唯一的真值来源，它一旦不可追溯，所有历史结论都失去了可复核性。revisions
    保留每次改动的时间戳与新旧值，日志照打（可见性不变），但证据不再丢失。

    **"变化"的定义排除来源标记**（2026-09，随观测多源编排引入）：抓取通道
    （`source`）不是可测量的实况值。主源故障恢复后，同一小时会从备用源换成主源，
    若把来源计入比较，每一小时都会被记成一次"回改"，revisions 立刻被噪声淹没，
    真正的错报修正反而看不见了。故比较时只看要素本身（见 `_comparable`）。
    """
    if not records:
        return 0
    months: dict[str, dict] = {}
    for r in records:
        try:
            months.setdefault(ym(parse_dt(r["time"])), {})[r["time"]] = r
        except (ValueError, TypeError, KeyError) as e:
            # 单条时间不可解析只丢该条（第四轮 P2-8）：让它冒泡会拖垮整批
            # 好数据的写盘，与"单条不拖垮整站"的编排纪律相悖
            logger.warning("观测记录时间不可解析，已跳过: %s (%s)", r.get("time"), e)
    updated = 0
    revised_at = now_beijing().strftime("%Y-%m-%dT%H:%M:%S")
    for month, rec_map in months.items():
        path = _root() / "obs" / station_id / f"{month}.json"
        with _exclusive_lock(path):
            # "文件不存在"与"存在但读不出来"必须分开（第四轮 P1-1）：
            # 半截 JSON 被 _load_json 折算成空 dict 后，下面这次合并写入会把
            # 整月观测静默覆盖掉——观测是唯一真值来源，宁可让该站计为失败，
            # 也绝不拿本轮的几十条去覆盖一个月的档案。
            existing = _load_json(path) if path.exists() else {}
            if existing is None:
                raise RuntimeError(
                    f"观测档案损坏，拒绝覆写（请人工处理后再试）: {path}")
            existing = existing or {}
            for k, v in rec_map.items():
                old = existing.get(k)
                changed = old is None or not _same_obs(old, v)
                if changed:
                    updated += 1
                if old is not None and changed:
                    logger.warning(
                        "观测回改 %s %s：temp %s→%s，rain %s→%s",
                        station_id, k, old.get("temp"), v.get("temp"),
                        old.get("rain"), v.get("rain"))
                    v = _with_revision(v, old, revised_at)
                existing[k] = v
            _atomic_write_json(path, existing)
    if updated:
        _bump_data_version()
    return updated


def _comparable(rec: dict) -> dict:
    """观测记录的"可测量部分"：剔除来源标记与历史数组，供变化比较使用。"""
    return {k: v for k, v in rec.items() if k not in _PROVENANCE_KEYS}


def _same_obs(a: dict, b: dict) -> bool:
    """两条观测在"可测量部分"上是否等价（来源通道不同不算变化）。"""
    return _comparable(a) == _comparable(b)


# revisions 数组的长度上限：回改是罕见事件，但畸形/抖动源可能反复改写同一时刻；
# 截断保留最近若干次，避免单条观测把月文件撑大
MAX_OBS_REVISIONS = 10


def _with_revision(new: dict, old: dict, ts: str) -> dict:
    """把被改写的旧值挂进新记录的 revisions 数组（不覆盖新值本身）。"""
    rec = dict(new)
    history = list(old.get("revisions") or [])
    # 只记**确实存在**的键：old 仅有 rain 时写 "temp": None 是含糊的——
    # 读者分不清"当时温度就是 None"与"当时没有温度这个字段"（审查 P2-1）。
    present = [k for k in ("temp", "rain", "time") if k in old]
    if not present:
        present = [k for k in old if k != "revisions"]
    history.append({"at": ts, "prev": {k: old.get(k) for k in present}})
    # 截断保首保尾（第四轮 P3-13）：只留尾部会把"第一次回改"——信息量最大的
    # 那条（原始值从此不可复原的拐点）——静默挤掉
    if len(history) > MAX_OBS_REVISIONS:
        history = [history[0]] + history[-(MAX_OBS_REVISIONS - 1):]
    rec["revisions"] = history
    return rec


def load_obs(station_id: str, month: str | None = None) -> dict[str, dict]:
    """读取某站全部观测（指定 month 时只取该月）。返回 time_iso -> record。"""
    result: dict[str, dict] = {}
    base = _root() / "obs" / station_id
    if not base.exists():
        return result
    for p in sorted(base.glob("*.json")):
        if month and p.stem != month:
            continue
        data = _load_json(p)
        if isinstance(data, dict):
            result.update(data)
    return result


def available_months() -> set[str]:
    """扫描 data/ 里已归档数据的全部自然月（观测 + 预报快照冷热两层）。

    给"实时总榜跨月累计"做窗口探测（``__main__._live_window``）：总榜的对账
    起点取这里最早的月份——历史月的预报误差与本月是同一个物理量的独立观测，
    信息不因换月失效，总榜月初不该清零重攒样本。只做文件名级扫描（iterdir /
    glob，不读任何内容），全量约数千文件名，毫秒级。

    三个来源的月份藏在不同的文件名里：
      obs/{station}/{YYYY-MM}.json          → stem 即月份
      forecasts/{station}/{model}/{YYYY-MM}.json.gz → 冷层月度 bundle
      forecasts/{station}/{model}/{issue}.json → 热层散装快照，issue 形如
        "2026-10-01T0600"（见 _issue_filename），前 7 位即月份
    """
    root = _root()
    months: set[str] = set()
    obs_dir = root / "obs"
    if obs_dir.is_dir():
        for st in obs_dir.iterdir():
            if st.is_dir():
                months.update(p.stem for p in st.glob("*.json")
                              if _looks_like_month(p.stem))
    fc_dir = root / "forecasts"
    if fc_dir.is_dir():
        for st in fc_dir.iterdir():
            if not st.is_dir():
                continue
            for mdir in st.iterdir():
                if not mdir.is_dir():
                    continue
                for p in mdir.iterdir():
                    name = p.name
                    if name.endswith(BUNDLE_SUFFIX):
                        m = name[:-len(BUNDLE_SUFFIX)]
                    elif p.suffix == ".json":
                        m = p.stem[:7]      # 热层：issue 文件名前 7 位
                    else:
                        continue            # 锁文件等杂项
                    if _looks_like_month(m):
                        months.add(m)
    return months


# ------------------------------------------------------------------ 预报快照
def _issue_filename(issue_iso: str) -> str:
    return issue_iso.replace(":", "") + ".json"


def _as_int(v: object) -> int:
    """配置值 → int（str/float/int 均可，非法值由调用方 except 兜底）。"""
    return int(float(str(v)))


def _eval_daily_max_offset() -> int:
    """日产品评测范围（eval.daily_max_offset_days）的读取。

    政策的单一出处是评估配置（stations.yaml 的 eval 段）；惰性导入避免
    storage→config 的模块级耦合，配置不可得时回退内置默认值——截断是
    体积优化与政策强制，绝不能因配置缺失让写路径瘫痪。
    """
    from .config import DEFAULT_EVAL, load_config
    try:
        raw = load_config().eval.get("daily_max_offset_days",
                                    DEFAULT_EVAL["daily_max_offset_days"])
        return _as_int(raw)
    except (TypeError, ValueError, OSError):  # 配置文件缺失/损坏时回退内置默认
        return _as_int(DEFAULT_EVAL["daily_max_offset_days"])


def save_forecast_snapshot(station_id: str, model: str, snapshot: dict, *,
                           daily_max_offset_days: int | None = None) -> bool:
    """写入起报快照；若同站同模型同起报时刻已存在则跳过（幂等）。返回是否新建。

    exists 检查与写入之间不是原子的——两个进程并发保存同一快照时可能都通过
    检查、都写一遍（TOCTOU）。与观测侧同一把 flock 锁住整个临界区：内容通常
    相同、原子 rename 也不会产生半文件，实际危害有限，但观测侧已建锁机制，
    快照侧补上是零成本的正确性。

    **落盘前统一盖契约元数据**（P1-1 / P0-6）：抓取时刻、内容哈希、起报锚点语义、
    完整性标记。这是全项目唯一的快照写入口，把"每份存档都要带 fetched_at"这件事
    从各 provider 的自觉变成写路径的强制——漏盖字段在物理上不可能发生。

    **落盘前截除评测范围外的日产品**（daily_max_offset_days，默认 16）：逐日预报
    块只服务按天评估，超出评测范围的日产品（实测某源 90 天）永远不会被评测，
    却要随每份快照永久占据仓库体积——截断必须在 stamp 之前完成，让内容哈希
    覆盖截断后的实际存档。评测侧的日偏移过滤（collect）是第二道闸，两者口径
    同源（同一配置项），详见 snapshot_meta.truncate_daily_block。
    """
    from .snapshot_meta import sanitize_hourly_arrays, stamp_snapshot, truncate_daily_block
    issue_iso = snapshot["issue_iso"]
    path = _root() / "forecasts" / station_id / model / _issue_filename(issue_iso)
    with _exclusive_lock(path):
        if path.exists():
            return False
        snapshot, n_dirty = sanitize_hourly_arrays(snapshot)
        if n_dirty:
            # 写时告警（而非读时每轮重刷）：脏数据到达的那一刻是最可行动的时机
            logging.getLogger(__name__).warning(
                "快照落盘前清洗了 %d 个非法值（非数值/inf/NaN/非物理哨兵，已按缺测"
                "归一）：station=%s model=%s issue=%s——请核对相应 provider 的解析",
                n_dirty, station_id, model, issue_iso)
        truncate_daily_block(
            snapshot,
            daily_max_offset_days if daily_max_offset_days is not None
            else _eval_daily_max_offset())
        now = _stamp_now()
        # ⚠️ `now` 是**无时区的北京墙钟**（timeutil 的设计约定）。对它直接调
        # `.astimezone(utc)` 会被 Python 当作"系统本地时"来换算——只有在
        # TZ=Asia/Shanghai 的机器/CI 上才碰巧正确，换台机器就差 8 小时。
        # 而 fetched_at_utc 参与 payload_sha256（snapshot_meta 已把它纳入哈希），
        # 错位会让 `verify` 对一份完好存档报红。故先显式钉回北京时区再换算。
        now_utc = now.replace(tzinfo=BEIJING).astimezone(timezone.utc)
        stamp_snapshot(
            snapshot,
            fetched_bj=now.strftime("%Y-%m-%dT%H:%M:%S"),
            fetched_utc=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        _atomic_write_json(path, snapshot)
    _bump_data_version()
    return True


def _stamp_now():
    """快照盖章用的"当前时刻"，可由环境变量固定（测试注入点）。

    真实运行时就是 :func:`now_beijing`。测试里的合成快照描述的是**过去**的
    预报（issue 在 2026-07/08），而盖章时刻是跑测试的那一刻——若直接用 now，
    "有效时刻 ≥ 抓取时刻"这条封存门槛（审查 P1-4）会把全部合成样本判成
    "实况之后才抓回来"而排除掉，于是测试测不到它们本来要测的东西。
    固定成一个早于所有合成数据的时刻即可让夹具回归真实语义（真实抓取中，
    抓取时刻必然早于被预报的时刻）。

    与 WEATHER_EVAL_DATA_ROOT 同款：生产代码读环境变量不是为了让生产可配置，
    而是为了让**测试不必依赖机器状态**。
    """
    import os
    from .timeutil import parse_iso
    fixed = os.environ.get("WEATHER_EVAL_FETCHED_AT")
    if fixed:
        got = parse_iso(fixed)
        if got is not None:
            return got
    from .timeutil import now_beijing
    return now_beijing()


# ------------------------------------------------------- 模型 id 沿袭（lineage）
# 同一模式产品的"服务形态变更"（换服务 id）不构成新系列：历史存档以旧 id 落盘、
# 永不改写（payload_sha256 锚定封存那一刻的字典），读取时把旧 id 目录的快照原样
# 并入接替 id 的系列，评估记录的归属映射到接替 id（见 evaluate 的两处记录构造与
# report/diagnostics 的归属）。前置条件：新旧 id 已逐站核实是同一产品，而非不同
# 的模式——不同的产品必须各自独立成系列，绝不归并。
# 现有成员：Open-Meteo 公告 2026-11-30 起 dwd_icon_global 改用原生格点，2026-10-24
# 提前切换为 dwd_icon_global_native；经逐站核对两 id 的逐小时序列基本一致。
FORECAST_MODEL_LINEAGE: dict[str, str] = {
    "dwd_icon_global": "dwd_icon_global_native",
}


def canonical_model(model: str) -> str:
    """系列 id 的规范名：沿袭表里的旧 id 映射到接替 id，其余原样返回。"""
    return FORECAST_MODEL_LINEAGE.get(model, model)


def canonical_models(models) -> list[str]:
    """模型列表规范名去重（保序）：沿袭前身的旧 id 折叠到接替 id。

    防御性入口：正常配置只写接替 id，但若旧 id 混进 models（手工改配置、旧
    结论摘要重放），折叠保证同一系列绝不被两条 id 重复入样。
    """
    out: list[str] = []
    for m in models:
        c = canonical_model(str(m))
        if c not in out:
            out.append(c)
    return out


def list_forecast_snapshots(station_id: str, model: str) -> list[dict]:
    """该站该**系列**的全部快照（热层散装 .json 与冷层月度 bundle 透明合并）。

    系列身份按 :data:`FORECAST_MODEL_LINEAGE` 归并：请求接替 id 时，旧服务 id
    目录里的历史存档**原样**并入合并 listing——绝不改写任何键或值，快照的
    ``payload_sha256`` 锚定封存那一刻的字典，读取侧改键等于篡改证据。请求旧 id
    本身也返回同一份合并 listing（旧 id 只是该系列的历史别名，不再独立成系列）。

    两层展开后**按 `issue_iso` 去重**：同一份起报在多处出现时以**接替 id 目录**
    为准（切换日两侧可能都抓过同一起报，接替 id 是现行真相）；散装 .json 对
    bundle 的优先规则保留在单目录 listing 内。目录合并顺序为"旧 id 在先、接替
    id 在后"——同刻有效时间的滚动预报由消费侧"后发布覆盖同刻旧值"的约定取得
    接替 id 的更新值。
    """
    fc_base = _root() / "forecasts" / station_id
    target = canonical_model(model)
    merged: dict[Any, dict] = {}
    dirs: list[tuple[str, Path]] = [
        (old, fc_base / old)
        for old in FORECAST_MODEL_LINEAGE if FORECAST_MODEL_LINEAGE[old] == target
    ]
    dirs.append((target, fc_base / target))
    for dir_id, d in dirs:
        anon = 0
        for issue, snap in _list_dir_snapshots(d).items():
            if isinstance(issue, str) and issue.startswith("__anon__"):
                # 无起报时刻的存档仍须保留，不得丢弃；跨目录合并时键必须
                # 带目录名（各目录的 __anon__N 会相撞）
                anon += 1
                merged[f"__anon__{dir_id}#{anon}"] = snap
            else:
                merged[issue] = snap       # 后写覆盖：接替 id 目录最后处理
    return [merged[k] for k in merged]


def _list_dir_snapshots(base: Path) -> dict[Any, dict]:
    """单模型目录的快照 listing（按 `issue_iso` 去重，散装 .json 优先）。

    原 ``list_forecast_snapshots`` 的目录内逻辑，提出为沿袭归并的构件：
    `_snapshot_files` 已按文件名排序，且散装 .json（"2026-08-26T2100.json"）的
    文件名恒排在 bundle（"2026-08.json.gz"）之前，故"先到者优先 + 散装覆盖"
    的组合即为"散装优先"。
    """
    out: dict[Any, dict] = {}
    anon = 0
    if not base.exists():
        return out
    for p in sorted(_snapshot_files(base)):
        for snap in _expand_snapshots(_load_json(p)):
            issue = snap.get("issue_iso")
            if issue is None:
                anon += 1
                out[f"__anon__{anon}"] = snap
            elif issue not in out or p.suffix == ".json":
                out[issue] = snap
    return out


def _expand_snapshots(loaded: Any) -> list[dict]:
    """把一次文件读取的结果展开成快照列表（兼容"单份快照"与"月度 bundle"两种布局）。"""
    if not isinstance(loaded, dict):
        return []
    if loaded.get(BUNDLE_MARK):
        snaps = loaded.get("snapshots")
        if not isinstance(snaps, dict):
            logger.warning("bundle 容器缺少 snapshots 映射，已跳过（%s）", loaded.get("period"))
            return []
        return [v for _, v in sorted(snaps.items()) if isinstance(v, dict)]
    return [loaded]


def _snapshot_files(base: Path) -> list[Path]:
    """该模型目录下的全部快照文件（.json 与归档 .json.gz，按文件名合并排序）。

    同名并存时（归档后残留的旧 .json 不应出现，但防御一下）普通文件优先——
    归档流程保证两者内容一致，取哪个都不影响结果。
    """
    by_stem: dict[str, Path] = {}
    for p in list(base.glob("*.json")) + list(base.glob("*.json.gz")):
        key = p.name.removesuffix(".gz")
        if key not in by_stem or p.suffix == ".json":
            by_stem[key] = p
    return sorted(by_stem.values())


def archive_old_snapshots(older_than_days: int, apply: bool = False) -> list[Path]:
    """把 issue 早于保留窗口的快照 gzip 归档（.json → .json.gz，原文件删除）。

    返回（或将）被归档的源文件列表。默认 dry-run 只列出候选不落盘；apply=True
    才真正压缩。幂等：已归档（.json.gz）与已删除的文件自然不在候选里。
    评估读取侧对两种扩展名一视同仁，归档不改变任何指标口径。
    """
    from .timeutil import now_beijing, parse_iso

    cutoff = now_beijing() - timedelta(days=older_than_days)
    changed: list[Path] = []
    forecasts_root = _root() / "forecasts"
    if not forecasts_root.exists():
        return changed
    for path in _snapshot_files_iter(forecasts_root):
        if path.suffix != ".json":
            continue
        snap = _load_json(path)
        issue = snap.get("issue_iso") if isinstance(snap, dict) else None
        if not issue:
            continue
        try:
            if parse_iso(issue) >= cutoff:
                continue
        except ValueError:
            continue
        changed.append(path)
        if apply:
            _atomic_gzip_replace(path)
    if apply and changed:
        _bump_data_version()
    return changed


def _atomic_gzip_replace(path: Path) -> None:
    """把 path 原地替换为 path.gz，全程走"临时文件 + os.replace"（P2-1）。

    旧实现直接写目标 .gz 再 unlink 源文件：中断（磁盘满、CI 被杀）会留下半截
    .gz，而它会被下一次 `git add data` 收进仓库——一份永久损坏的"档案"。
    先写临时文件再原子改名，则中断只会留下一个临时文件（不入 git、可清理），
    源 .json 只有在 .gz 完整落盘之后才被删除。
    """
    gz_path = path.with_name(path.name + ".gz")
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".gz.tmp")
    os.close(fd)
    try:
        with open(path, "rb") as src, gzip.open(tmp, "wb", compresslevel=9) as dst:
            dst.writelines(src)
        # ⚠️ rename 之前必须 fsync 内容 + 目录项（第五轮 P1-3）：旧实现只靠
        # rename 的原子性，而 rename 只对**进程崩溃**是原子的、对机器掉电不是。
        # 未同步就改名会在掉电后留下一个内容全零的 .gz，紧接着下面又把源
        # .json 删掉——正是本模块 docstring 声明"绝不允许"的那个不可恢复结局。
        with open(tmp, "rb") as chk:
            os.fsync(chk.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, gz_path)
        _fsync_dir(gz_path.parent)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    path.unlink()


def _snapshot_files_iter(forecasts_root: Path):
    for model_dir in sorted(forecasts_root.glob("*/*")):
        if not model_dir.is_dir():
            continue
        yield from _snapshot_files(model_dir)


# ------------------------------------------------------- 月度 bundle（体积治理）
def _looks_like_month(s: str) -> bool:
    """'2026-08' 形态的月份串（用于从文件名安全地区分月份与起报时刻）。

    月序必须校验：只判"两位数字"会让 '2026-99'、'2026-00' 通过，而本函数的
    结论会流进 `available_months` → 总榜窗口起点 → 一整轮的样本集合。一个拼错的
    目录名因此能静默改变评测窗口，且全程不会有任何报错。
    """
    if not (len(s) == 7 and s[4] == "-" and s[:4].isdigit() and s[5:].isdigit()):
        return False
    return 1 <= int(s[5:]) <= 12


def shift_month(period: str, delta: int) -> str:
    """月份串位移（'2026-09' −13 → '2025-08'）。"""
    year, month = int(period[:4]), int(period[5:7])
    total = year * 12 + (month - 1) + delta
    return f"{total // 12:04d}-{total % 12 + 1:02d}"


def compact_snapshots(*, grace_days: int = 2, retain_months: int = 13,
                      apply: bool = False, force: bool = False,
                      now: datetime | None = None) -> dict:
    """把快照从"逐份 .json（热层）"降级为"月度 bundle（冷层）"，并把超期冷层出仓。

    这是让仓库能**持续**自动化运行的那一步：不做它，`data/` 每天新增约 170 个文件、
    2.8 MB，一年后 6 万文件、约 1 GB。

    分层规则（用自然月而不是"最近 N 天"，因此**幂等、可重放、结果与运行时刻无关**）：

        当月（及宽限期内）   逐份 .json，追加写入、随时可读 —— 支撑主报告/月度冻结/verify
        超过 retain_months   出仓（删除）—— 其结论已由冻结的月度报告与该月指标摘要固化

    **先固化、后删除**是这里的核心纪律：删除原始快照之前，调用方（CLI 的 `monthly`）
    必须已经写下该月的指标摘要。"体积变小"永远不能以"结论不可复核"为代价。

    默认 dry-run（只报告不落盘）。返回报告 dict：
      bundles_created / bundles_skipped / files_removed / bytes_before / bytes_after /
      expired / expired_bytes / errors
    """
    now = now or now_beijing()
    # 满 grace_days 天的已结束月份才冻结：月初那几轮运行仍可能补上月末最后几小时的
    # 预报与观测，抢在那之前冻结会把它们挡在归档之外。
    freezable_before = ym(now - timedelta(days=grace_days))
    # ⚠️ 保留月数是**含当月**的（第五轮 P2-1）：retain_months=13 应当留下最近 13
    # 个自然月（含当月）。旧式 `-abs(retain_months)` 配合下面的
    # `month >= expire_before` 实际留下 14 个月——多留一个月意味着仓库永久多背一份
    # 冷层 bundle，与"体积治理"这个立项目标直接相反。
    expire_before = shift_month(ym(now), -(abs(int(retain_months)) - 1))
    report: dict[str, Any] = {
        "apply": bool(apply),
        "force": bool(force),
        "grace_days": grace_days,
        "retain_months": retain_months,
        "freezable_before": freezable_before,
        "expire_before": expire_before,
        "bundles_created": [],
        "bundles_skipped": [],
        "expired": [],
        "expiry_blocked": [],      # 因结论摘要缺失而拒绝出仓的 bundle（先固化后删除）
        "files_removed": 0,        # apply 时实际删除的源文件数
        "files_pending": 0,        # dry-run 时"若执行将会删除"的源文件数
        "bytes_before": 0,
        "bytes_after": 0,
        "expired_bytes": 0,
        "errors": [],
    }

    forecasts_root = _root() / "forecasts"
    if not forecasts_root.exists():
        return report

    for station_dir in sorted(p for p in forecasts_root.iterdir() if p.is_dir()):
        for model_dir in sorted(p for p in station_dir.iterdir() if p.is_dir()):
            # ---- (1) 冻结已结束月份 ----
            by_month: dict[str, list[Path]] = defaultdict(list)
            for p in sorted(model_dir.glob("*.json")):
                month = p.stem[:7]
                if _looks_like_month(month):
                    by_month[month].append(p)
            for month in sorted(by_month):
                if month >= freezable_before:
                    continue                      # 当月 / 宽限期内：保持逐份
                paths = by_month[month]
                target = model_dir / f"{month}{BUNDLE_SUFFIX}"
                if target.exists():
                    # 冻结档案永不重写。残留的散装 .json 交由读取侧的"散装优先"
                    # 规则处理，绝不把它们塞进已冻结的包（那会让包每月都变一次，
                    # 把省下来的字节原样还给 git）。
                    report["bundles_skipped"].append(str(target))
                    if apply and paths:
                        logger.warning(
                            "%s 已冻结但仍有 %d 份散装快照：按读取侧规则以散装为准，"
                            "冻结包保持不动", target.parent.name, len(paths))
                    continue
                try:
                    res = _write_month_bundle(model_dir, month, paths,
                                              station_id=station_dir.name,
                                              model=model_dir.name, apply=apply)
                except Exception as e:  # noqa: BLE001  单包失败不拖垮其余模型
                    logger.error("冻结 %s/%s %s 失败: %s",
                                 station_dir.name, model_dir.name, month, e)
                    report["errors"].append(f"{station_dir.name}/{model_dir.name}/{month}: {e}")
                    continue
                report["bundles_created"].append(res["target"])
                report["bytes_before"] += res["bytes_before"]
                report["bytes_after"] += res["bytes_after"]
                report["files_removed"] += res["files_removed"]
                report["files_pending"] += res["files_pending"]

            # ---- (2) 超期冷层出仓 ----
            for gz in sorted(model_dir.glob(f"*{BUNDLE_SUFFIX}")):
                month = gz.name[: -len(BUNDLE_SUFFIX)]
                if not _looks_like_month(month) or month >= expire_before:
                    continue
                # 先固化、后删除：该月的结论摘要不在，就不许删（见 has_period_summary）
                if not force and not has_period_summary(month):
                    report["expiry_blocked"].append(str(gz))
                    logger.error(
                        "拒绝出仓 %s：该月结论摘要缺失（data/metrics/%s/summary.json）。"
                        "原始快照一旦删除，长期结论将无法复核——先跑 monthly 固化该月，"
                        "或用 --force 明确接受这个代价", gz.name, month)
                    continue
                size = gz.stat().st_size
                report["expired"].append(str(gz))
                report["expired_bytes"] += size
                if apply:
                    try:
                        gz.unlink()
                    except OSError as e:
                        report["errors"].append(f"{gz}: {e}")
                        logger.error("出仓失败 %s: %s", gz, e)
    if apply and (report["bundles_created"] or report["expired"]):
        _bump_data_version()
    return report


def _write_month_bundle(model_dir: Path, month: str, paths: list[Path], *,
                        station_id: str, model: str, apply: bool = False) -> dict:
    """把某月散装快照写成一份 bundle。apply=False 时只测算收益，不落盘。

    安全顺序（任何一步失败，源 .json 都原封不动）：
        读取全部源快照 → 序列化 → 写临时文件 → **解压回读并逐份比对** →
        原子改名 → 删除源文件
    """
    snaps: dict[str, dict] = {}
    for p in paths:
        snap = _load_json(p)
        if not isinstance(snap, dict):
            raise RuntimeError(f"源快照不可读，拒绝冻结（{p.name}）")
        snaps[snap.get("issue_iso") or p.stem] = snap
    if len(snaps) != len(paths):
        # 同一起报出现两份文件名不同的快照：字典合并会静默丢一份还删光源文件
        # （第四轮 P2-9）。幂等键冲突说明写入侧出了问题，响亮失败。
        raise RuntimeError(
            f"bundle 键冲突：{len(paths) - len(snaps)} 份快照的 issue_iso 重复，拒绝冻结")
    bytes_before = sum(p.stat().st_size for p in paths)
    container = {
        BUNDLE_MARK: BUNDLE_SCHEMA_VERSION,
        "station_id": station_id,
        "model": model,
        "period": month,
        "n_snapshots": len(snaps),
        "snapshots": snaps,
    }
    blob = json.dumps(container, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    target = model_dir / f"{month}{BUNDLE_SUFFIX}"

    if not apply:
        est = len(gzip.compress(blob, compresslevel=9))
        return {"target": str(target), "files_removed": 0, "files_pending": len(paths),
                "bytes_before": bytes_before, "bytes_after": est}

    with _exclusive_lock(target):
        if target.exists():          # 并发下另一个进程已冻结：放弃并保留源文件
            return {"target": str(target), "files_removed": 0, "files_pending": 0,
                    "bytes_before": bytes_before, "bytes_after": target.stat().st_size}
        fd, tmp = tempfile.mkstemp(dir=str(model_dir), suffix=".gz.tmp")
        os.close(fd)
        try:
            with gzip.open(tmp, "wb", compresslevel=9) as f:
                f.write(blob)
            os.chmod(tmp, 0o644)
            # 回读校验：解压后必须完整还原同一批快照，才允许进入下一步。
            # 这是"先验证、后销毁"的落点——半截归档 + 源文件已删是唯一不可恢复的失败。
            back = _read_gz(Path(tmp))
            if not isinstance(back, dict) or back.get("snapshots") != snaps:
                raise RuntimeError(f"bundle 回读校验未通过（{target.name}），源文件保持不动")
            # ⚠️ 与 _atomic_gzip_replace 同一条纪律（第五轮 P1-3）：改名与**删源
            # 文件**之前必须先 fsync 内容与目录项。回读校验只证明"进程看来内容
            # 对"，证明不了"已落盘"——掉电后这里同样会留下一个内容全零的 bundle
            # 而源文件已被删除，是唯一不可恢复的失败。
            with open(tmp, "rb") as chk:
                os.fsync(chk.fileno())
            os.replace(tmp, target)
            _fsync_dir(target.parent)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    # bundle 已完整落盘且校验通过：此时才删除源文件
    removed = 0
    for p in paths:
        try:
            p.unlink()
            removed += 1
        except OSError as e:
            logger.warning("源快照删除失败（bundle 已就绪，可安全重试）%s: %s", p, e)
    ratio = (bytes_before / target.stat().st_size) if target.stat().st_size else 0.0
    logger.info("冻结 %s/%s %s：%d 份快照 %.2f MB → %.2f MB（%.1f×）",
                station_id, model, month, len(snaps),
                bytes_before / 1e6, target.stat().st_size / 1e6, ratio)
    return {"target": str(target), "files_removed": removed, "files_pending": len(paths),
            "bytes_before": bytes_before, "bytes_after": target.stat().st_size}


def data_footprint() -> dict:
    """data/ 的体量画像（按层拆分文件数与字节数）。供体积看门狗与 compact 报告使用。

    分层口径与 `compact_snapshots` 的冷热分层一一对应，"哪一层在涨"因此可分辨：
    冷层是不可变的月度 bundle（一份只存一次），热层才是每天新增的部分。
    """
    root = _root()
    out = {
        "total_files": 0, "total_bytes": 0,
        "forecast_hot_files": 0, "forecast_hot_bytes": 0,   # 散装起报快照（当月）
        "forecast_cold_files": 0, "forecast_cold_bytes": 0,  # 月度 bundle（冻结）
        "obs_files": 0, "obs_bytes": 0,
        "manifest_files": 0, "manifest_bytes": 0,
        "other_files": 0, "other_bytes": 0,
    }
    if not root.exists():
        return out
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        # 锁文件（*.lock）是 flock 机制的副产物、不入 git，且数量随 bundle 数增长
        # （每包一个）。计入的话会把"热层是否按月冻结"这个判据稀释掉。
        if p.suffix == ".lock":
            continue
        size = p.stat().st_size
        out["total_files"] += 1
        out["total_bytes"] += size
        rel = p.relative_to(root)
        top = rel.parts[0] if rel.parts else ""
        if top == "forecasts":
            if p.name.endswith(BUNDLE_SUFFIX):
                key = "forecast_cold"
            elif p.suffix == ".json":
                key = "forecast_hot"
            else:
                key = "other"
        elif top == "obs":
            key = "obs"
        elif top == "manifest":
            key = "manifest"
        else:
            key = "other"
        out[f"{key}_files"] += 1
        out[f"{key}_bytes"] += size
    return out


# 报告侧体积阈值（对抗式审查 P0-3）：reports/ 此前是看门狗的唯一盲区——
# 它有 8 个看门狗盯着 data/，却不看那个每轮全量重写、且是冷层 bundle 三倍大的产物。
REPORT_WARN_BYTES = 5 * 1024 * 1024        # reports/ 整体软阈值
REPORT_FAIL_BYTES = 20 * 1024 * 1024       # reports/ 整体硬阈值
REPORT_SINGLE_WARN_BYTES = int(1.2 * 1024 * 1024)   # 单个 HTML 软阈值


def reports_footprint(root: Path | None = None) -> dict:
    """reports/ 的体量画像：主报告 / 月度归档 / 数据 / 静态资源 / vendor 分层。

    为什么必须补这一块（第一性原理）：data/ 被治理到"逐文件 gzip 吃不到跨快照
    冗余 → 改月度 bundle 拿 21× 压缩"的精细度，而 reports/index.html 是一个
    每轮全量重写、体积 1.9 MB、且**完全不在看门狗视野里**的产物。问题不在于
    "体积一定失控"（.git 对相似 blob 有 delta 压缩，不能把 1.9 MB 直接当成每轮
    1.9 MB 的历史增量），而在于**这块从未被测量**。

    分层是刻意的：主报告每天重写 3 次（增量风险最大），月度归档只增不改
    （随月份线性增长），vendor 基本不变（增长即为异常）。三层混成一个总数，
    就分不清"报告又胖了"和"归档在自然增长"。
    """
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2] / "reports"
    keys = ("main", "monthly", "data", "assets", "vendor", "other")
    out: dict[str, Any] = {f"{k}_files": 0 for k in keys}
    out.update({f"{k}_bytes": 0 for k in keys})
    out.update({"total_files": 0, "total_bytes": 0, "largest": [],
                "over_single_threshold": []})
    if not base.exists():
        return out
    largest: list[tuple[int, str]] = []
    for p in base.rglob("*"):
        if not p.is_file() or p.suffix == ".lock":
            continue
        # 隐藏目录（.baseline 等）是本地留档，不进 git、也不部署到 Pages，
        # 计入会把"主报告又胖了"这个判据稀释掉
        if any(part.startswith(".") for part in p.relative_to(base).parts[:-1]):
            continue
        try:
            size = p.stat().st_size
        except OSError:
            continue
        rel = p.relative_to(base)
        top = rel.parts[0] if rel.parts else ""
        if top == "monthly":
            key = "monthly"
        elif top == "data":
            key = "data"
        elif top == "assets":
            key = "assets"
        elif top == "vendor":
            key = "vendor"
        elif p.suffix == ".html":
            key = "main"
        else:
            key = "other"
        out[f"{key}_files"] += 1
        out[f"{key}_bytes"] += size
        out["total_files"] += 1
        out["total_bytes"] += size
        largest.append((size, str(rel)))
        if p.suffix == ".html" and size > REPORT_SINGLE_WARN_BYTES:
            out["over_single_threshold"].append({"file": str(rel), "bytes": size})
    largest.sort(reverse=True)
    out["largest"] = [{"file": f, "bytes": s} for s, f in largest[:6]]
    out["warn_bytes"] = REPORT_WARN_BYTES
    out["fail_bytes"] = REPORT_FAIL_BYTES
    out["single_warn_bytes"] = REPORT_SINGLE_WARN_BYTES
    out["over_warn"] = out["total_bytes"] > REPORT_WARN_BYTES
    out["over_fail"] = out["total_bytes"] > REPORT_FAIL_BYTES
    return out


# ------------------------------------------------------------------ 指标（可选缓存，当前实现每次重算）
def save_metrics(period: str, name: str, obj: Any) -> None:
    _atomic_write_json(_root() / "metrics" / period / f"{name}.json", obj)


def block_cells_path(block_start: str, block_end: str) -> Path:
    """7 天分块单元缓存的落点（data/metrics/blocks/{起}_{止}.json）。

    键含**实际裁剪后的起止日期**：月初/月末与周一不重合时，块会被窗口裁剪；
    同一日历块在不同窗口里的有效样本不同，缓存绝不能跨窗口混用。
    """
    return _root() / "metrics" / "blocks" / f"{block_start}_{block_end}.json"


def load_block_cells(block_start: str, block_end: str) -> dict | None:
    """读分块单元缓存；不存在或不可读一律返回 None（调用方重算）。"""
    path = block_cells_path(block_start, block_end)
    if not path.is_file():
        return None
    data = _load_json(path)
    return data if isinstance(data, dict) else None


def save_block_cells(block_start: str, block_end: str, obj: dict) -> Path:
    """原子写分块单元缓存；返回落点。"""
    path = block_cells_path(block_start, block_end)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(path, obj)
    return path


def period_summary_path(period: str) -> Path:
    """某月结论摘要的落点（data/metrics/{period}/summary.json）。"""
    return _root() / "metrics" / period / "summary.json"


def has_period_summary(period: str) -> bool:
    """该月是否已有**可读且完整**的结论摘要。

    这是"先固化、后删除"的机械化落点：`compact` 出仓一个月的 bundle 之前会查这里。
    原始快照被删掉之后，长期趋势只能靠这份摘要复核；摘要不在就不许删——宁可让
    体积治理卡住并告警，也不能把"体积变小"换成"结论不可复核"。
    第四轮 P1-2：只查 is_file() 会把 0 字节/半截的摘要当成已固化（摘要曾是
    非原子写的裸 open），出仓闸门于是形同虚设——现在必须解析成功且含该月的
    非空总榜。
    """
    path = period_summary_path(period)
    if not path.is_file():
        return False
    data = _load_json(path)
    if not isinstance(data, dict) or data.get("period") != period:
        logger.error("结论摘要存在但不可读或期号不符，视为未固化: %s", path)
        return False
    leaderboards = data.get("leaderboards")
    if not isinstance(leaderboards, dict) or not leaderboards:
        logger.error("结论摘要缺少总榜数据，视为未固化: %s", path)
        return False
    return True


# ------------------------------------------------------------------ 完整性清单
def save_manifest(period: str, obj: Any) -> Path:
    """写 data/manifest/{period}.json（哈希链清单，§7.1）。

    进 git 的目的是**公示**：归档页与月度清单都带 Merkle 根，任何人克隆仓库后
    重算一遍就能验证存档未被事后改写。放在 data/ 下随数据一起提交。
    """
    path = _root() / "manifest" / f"{period}.json"
    _atomic_write_json(path, obj)
    return path


def load_manifest(period: str | None = None) -> dict:
    """读清单；period 缺省时取最新的（文件名排序）。"""
    base = _root() / "manifest"
    if not base.exists():
        return {}
    if period is not None:
        return _load_json(base / f"{period}.json") or {}
    files = sorted(base.glob("*.json"))
    if not files:
        return {}
    return _load_json(files[-1]) or {}


def parse_dt(s: str) -> Any:
    from .timeutil import parse_iso, parse_obs_time
    try:
        return parse_iso(s)
    except ValueError:
        return parse_obs_time(s)
