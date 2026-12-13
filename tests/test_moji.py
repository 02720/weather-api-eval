"""MojiProvider（墨迹天气官网内部接口）接入测试。

mock 契约来自 2026-12-13 线上实测（4 站逐点核对 + 全国 11 城抽样，
见 forecast/moji.py docstring）：

  GET https://wwwapi.moji.com/app-api/cms/official-website/getCityWeatherAndIndex
      ?lat={lat}&lon={lon}       # 只传坐标；带 cityId 会被它压过
      → {"code":0,"data":{"current":{...},"hourly":[{predict_time,predict_date,
         predict_hour,temp,qpf,update_time,...} 共 25 点],"daily":[{predict_date,
         temp_high,temp_low,qpf,...} 共 16 条]}}
  GET https://wwwapi.moji.com/app-api/cms/official-website/getCityData
      ?lat={lat}&lon={lon}
      → {"code":0,"data":{"city":{"id":285163,"name":"万秀区","latitude":...,
         "longtitude":...}}}

重点覆盖五处容易**静默**出错的契约：
1. `current` 是实况/分析块——把它当预报入库等于 hindsight，必须一个字段都不进快照；
2. 天气请求**只能带 lat/lon、绝不能带 cityId**——实测 cityId 会压过坐标
   （cityId=2 + 梧州坐标返回北京）；坐标解析到最近行政区，getCityData 仅作披露；
3. `predict_time` 的小时位不补零（"0:00:00"），且必须与 predict_date/
   predict_hour 三重互证——时区错 8 小时不会报任何错，只会让样本静默归零；
4. 逐小时首点可能早于抓取整点（数据更新所在整点），锚点取 update_time 下取整
   与轴首点的较晚者；update_time 不早于有效时刻的未来点必须按"事后修订"丢弃；
5. 逐日列表首条是昨天——不按起报日过滤会把日历回看项当预报，污染日轨样本。
"""
import json
from datetime import date, datetime, time, timedelta

import pytest
from conftest import FakeResp

from weather_eval.forecast.moji import (
    CITY_PATH,
    DAILY_POINTS,
    HOURLY_POINTS,
    MODEL_NAME,
    WEATHER_PATH,
    MojiPayloadError,
    MojiProvider,
    check_city_resolution,
    check_envelope,
    choose_issue,
    extract_daily_block,
    extract_hour_points,
)

NOW = datetime(2026, 12, 13, 15, 0)      # 抓取时刻（北京时整点）
UPDATE = datetime(2026, 12, 13, 15, 16, 44)
# 梧州站坐标按墨迹 getCityData 解析到的最近行政区（万秀区 285163）
CITY_ID = "285163"
CITY_NAME = "万秀区"
CITY_LAT, CITY_LON = 23.472962, 111.320542


class Station:
    id, name, lat, lon = "wuzhou", "梧州", 23.4783, 111.304


class RoutingSession:
    """按 URL 路由的假会话；记录 (url, params) 供请求参数契约断言。"""

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[tuple[str, dict]] = []

    def request(self, method, url, **kw):
        self.calls.append((url, dict(kw.get("params") or {})))
        status, text = self.responder(url)
        return FakeResp(text, status_code=status)

    def get(self, url, **kw):
        return self.request("GET", url, **kw)


def _clock(dt: datetime) -> str:
    """还原线上形态：小时位不补零（"2026-12-14 0:00:00"）。"""
    return f"{dt:%Y-%m-%d} {dt.hour}:{dt:%M:%S}"


def _hour_entry(dt: datetime, temp=20.0, qpf=0.0,
                update: datetime | None = UPDATE) -> dict:
    return {
        "predict_time": _clock(dt),
        "predict_date": dt.strftime("%Y-%m-%d"),
        "predict_hour": dt.hour,
        "temp": temp,
        "qpf": qpf,
        "pop": 0,
        "weather": "晴",
        "update_time": update.strftime("%Y-%m-%d %H:%M:%S") if update else None,
    }


def _day_entry(day: date, tmax=30, tmin=20, qpf=0.0) -> dict:
    return {"predict_date": day.isoformat(), "temp_high": tmax, "temp_low": tmin,
            "qpf": qpf, "pop": 0, "weather_day": "晴", "weather_night": "晴"}


def _happy_hours() -> list[dict]:
    """25 点连续轴：NOW..NOW+24h（首点=更新所在整点）。"""
    return [_hour_entry(NOW + timedelta(hours=i), temp=20.0 + i,
                        qpf=1.4 if i == 5 else 0.0)
            for i in range(HOURLY_POINTS)]


def _happy_days(issue_day: date = NOW.date()) -> list[dict]:
    """16 条：昨天（回看项，必须被滤除）+ 今天 + 未来 14 天。"""
    base = datetime.combine(issue_day, time())
    days = [_day_entry((base - timedelta(days=1)).date(), tmax=99, tmin=99, qpf=99.0)]
    for off in range(DAILY_POINTS - 1):
        days.append(_day_entry((base + timedelta(days=off)).date(),
                               tmax=30 + off, tmin=20 + off,
                               qpf=2.5 if off == 0 else 0.0))
    return days


def _city_payload(city_id: str = CITY_ID, name: str = CITY_NAME,
                  lat: float = CITY_LAT, lon: float = CITY_LON,
                  code: int = 0) -> dict:
    payload = {"code": code, "msg": "success",
               "rc": {"c": code, "p": "success"}}
    if code == 0:
        payload["data"] = {"city": {
            "id": int(city_id), "name": name,
            "latitude": lat, "longtitude": lon,
        }}
    return payload


def _weather_payload(hours: list[dict], days: list[dict] | None) -> dict:
    data = {
        # current 是实况/分析：故意填入极端值，任何入样都会让断言立刻失败
        "current": {"temp": 99.0, "precip_1h": 999.0, "weather": "实况"},
        "hourly": hours,
    }
    if days is not None:
        data["daily"] = days
    return {"code": 0, "msg": "success", "rc": {"c": 0, "p": "success"},
            "data": data}


def _provider(city_payload=None, weather_payload=None, weather_status=200,
              retries=0) -> MojiProvider:
    city_payload = city_payload if city_payload is not None else _city_payload()
    weather_payload = weather_payload if weather_payload is not None else \
        _weather_payload(_happy_hours(), _happy_days())

    def responder(url: str):
        if CITY_PATH in url:
            return 200, json.dumps(city_payload)
        if WEATHER_PATH in url:
            return weather_status, json.dumps(weather_payload)
        return 404, "{}"

    return MojiProvider(session=RoutingSession(responder), retries=retries)


# ------------------------------------------------------------------ 纯函数：外壳与城市回显
def test_check_envelope_accepts_success_and_rejects_business_error():
    assert check_envelope({"code": 0, "data": {}}, "x")["code"] == 0
    with pytest.raises(MojiPayloadError, match="业务码"):
        check_envelope({"code": 10, "msg": "Out Of Query Range"}, "x")
    with pytest.raises(MojiPayloadError, match="业务码"):
        check_envelope({"code": False}, "x")       # bool 是 int 子类，必须先挡
    with pytest.raises(MojiPayloadError, match="rc.c"):
        check_envelope({"code": 0, "rc": {"c": 10}}, "x")


def test_check_city_resolution_accepts_city():
    city = check_city_resolution(_city_payload())
    assert city["name"] == CITY_NAME and city["id"] == int(CITY_ID)


def test_check_city_resolution_rejects_missing_city():
    with pytest.raises(MojiPayloadError, match="data.city"):
        check_city_resolution({"code": 0, "data": {}})
    with pytest.raises(MojiPayloadError, match="city.id"):
        check_city_resolution({"code": 0, "data": {"city": {"name": "x"}}})


# ------------------------------------------------------------------ 纯函数：逐小时
def test_extract_hour_points_parses_axis():
    points, meta = extract_hour_points(
        _weather_payload(_happy_hours(), None)["data"], {})
    assert len(points) == HOURLY_POINTS
    assert points[0][0] == NOW and points[-1][0] == NOW + timedelta(hours=24)
    assert points[5][1]["precipitation"] == 1.4
    assert meta["earliest_update"] == UPDATE and meta["latest_update"] == UPDATE


def test_extract_hour_points_accepts_single_digit_hour():
    """线上实测 "2026-12-14 0:00:00" 不补零；严格正则若要求两位会静默丢点。"""
    dt = datetime(2026, 12, 14, 0, 0)
    points, _ = extract_hour_points(
        _weather_payload([_hour_entry(dt)], None)["data"], {})
    assert points[0][0] == dt


def test_extract_hour_points_skips_time_disagreement():
    hours = _happy_hours()
    hours[3]["predict_date"] = "2026-12-12"   # 日期声明打架
    hours[7]["predict_hour"] = 23             # 小时声明打架
    stats: dict = {}
    points, _ = extract_hour_points(
        _weather_payload(hours, None)["data"], stats)
    assert len(points) == HOURLY_POINTS - 2
    assert stats["time_disagreement"] == 2


def test_extract_hour_points_rejects_empty_hour_list():
    with pytest.raises(MojiPayloadError, match="hourly"):
        extract_hour_points({"hourly": []}, {})


def test_extract_hour_points_nonphysical_values_missing():
    stats: dict = {}
    hours = [_hour_entry(NOW, temp=150.0, qpf=-0.5),
             _hour_entry(NOW + timedelta(hours=1), temp=-200.0, qpf=999.9),
             _hour_entry(NOW + timedelta(hours=2), temp=20.0, qpf=2500.0)]
    points, _ = extract_hour_points(
        _weather_payload(hours, None)["data"], stats)
    assert [r["temperature_2m"] for _, r in points] == [None, None, 20.0]
    assert [r["precipitation"] for _, r in points] == [None, None, None]
    assert stats["temp_implausible"] == 2
    assert stats["negative"] == 1 and stats["sentinel"] == 1
    assert stats["precip_implausible"] == 1


def test_choose_issue_prefers_update_floor():
    """轴首点 14:00、更新 14:45 → 锚点 14:00（数据更新时间下取整）。"""
    hours = [_hour_entry(NOW - timedelta(hours=1),
                         update=datetime(2026, 12, 13, 14, 45, 22))]
    parsed, _ = extract_hour_points(_weather_payload(hours, None)["data"], {})
    issue, source, raw = choose_issue(parsed)
    assert issue == NOW - timedelta(hours=1)
    assert source == "data_updated" and raw == "2026-12-13 14:45:22"


def test_choose_issue_uses_later_update_to_avoid_hindsight():
    """更新已跨到 15:45、轴首点仍是 14:00 → 锚点必须取 15:00，不能把 15:00
    当作 lead 1（它在 15:45 已被修订过）。"""
    hours = [_hour_entry(NOW - timedelta(hours=1),
                         update=datetime(2026, 12, 13, 15, 45, 0)),
             _hour_entry(NOW, update=datetime(2026, 12, 13, 15, 45, 0))]
    parsed, _ = extract_hour_points(_weather_payload(hours, None)["data"], {})
    issue, source, _ = choose_issue(parsed)
    assert issue == NOW and source == "data_updated"


def test_choose_issue_falls_back_to_axis_start():
    hours = [_hour_entry(NOW + timedelta(hours=i), update=None)
             for i in range(3)]
    parsed, _ = extract_hour_points(_weather_payload(hours, None)["data"], {})
    issue, source, raw = choose_issue(parsed)
    assert issue == NOW and source == "axis_start"
    assert raw == "2026-12-13T15:00"


# ------------------------------------------------------------------ 纯函数：逐日
def test_extract_daily_block_filters_yesterday():
    stats: dict = {}
    days = extract_daily_block(
        _weather_payload(_happy_hours(), _happy_days())["data"],
        NOW.date(), stats)
    assert len(days) == DAILY_POINTS - 1          # 昨天被滤除
    assert days[0][0] == "2026-12-13"
    assert days[0][1]["precipitation"] == 2.5
    # 昨天回看项的 99 一个都不许混进来
    assert all(row["temp_max"] != 99 for _, row in days)
    assert stats["pre_issue_days"] == 1


def test_extract_daily_block_nonphysical_values_missing():
    stats: dict = {}
    days = extract_daily_block(
        _weather_payload(_happy_hours(), [
            _day_entry(NOW.date(), tmax=150, tmin=-200, qpf=-0.5),
            _day_entry(NOW.date() + timedelta(days=1), qpf=999.9),
        ])["data"], NOW.date(), stats)
    assert days[0][1] == {"temp_max": None, "temp_min": None,
                          "precipitation": None}
    assert days[1][1]["precipitation"] is None
    assert stats["temp_implausible"] == 2
    assert stats["negative"] == 1 and stats["sentinel"] == 1


# ------------------------------------------------------------------ 快照整体
def test_snapshot_shape_and_contract():
    snap = _provider().fetch_snapshot(Station, [MODEL_NAME])
    assert snap["issue_iso"] == "2026-12-13T15:00"
    # 数据更新时间下取整（同 MSN 的 data_updated 语义，≈抓取时刻 → 疑似口径）
    assert snap["issue_source"] == "data_updated"
    assert snap["issue_raw"] == "2026-12-13 15:16:44"
    assert snap["last_updated"] == "2026-12-13 15:16:44"
    assert snap["source"] == "moji" and snap["models"] == [MODEL_NAME]
    assert snap["resolution_hours"] == 1 and snap["precip_unit"] == "mm"
    assert snap["precip_accum_window_hours"] == 1
    # 整数摄氏度：±0.5°C 量化误差必须跨源知情
    assert snap["quantized_temp"] is True
    # grid_* 是坐标解析到的行政区中心；requested_* 是站点坐标；吸附距离留档
    assert snap["grid_lat"] == CITY_LAT and snap["grid_lon"] == CITY_LON
    assert snap["requested_lat"] == Station.lat
    assert snap["requested_lon"] == Station.lon
    assert snap["city_code"] == CITY_ID and snap["city_name"] == CITY_NAME
    assert snap["location_name"] == CITY_NAME
    assert snap["location_distance_km"] == pytest.approx(1.789, abs=0.01)
    # 逐小时轴 25 点、首尾对齐、缺测列与轴等长
    assert snap["hourly_time"] == [
        (NOW + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M")
        for i in range(HOURLY_POINTS)]
    series = snap["data"][MODEL_NAME]
    assert len(series["temperature_2m"]) == HOURLY_POINTS
    assert series["precipitation"][5] == 1.4
    # current 是实况，极端值 99/999 绝不能进预报序列
    assert 99.0 not in series["temperature_2m"]
    assert 999.0 not in series["precipitation"]
    # 逐日块：昨天被滤除，今天起 15 条
    assert snap["daily_time"][0] == "2026-12-13"
    assert len(snap["daily_time"]) == DAILY_POINTS - 1
    daily = snap["daily"][MODEL_NAME]
    for key in ("temp_max", "temp_min", "precipitation"):
        assert len(daily[key]) == len(snap["daily_time"])
    assert daily["precipitation"][0] == 2.5


def test_snapshot_drops_nowcast_future_point():
    """update_time 不早于有效时刻的未来点不是预报：丢弃并留痕。"""
    hours = _happy_hours()
    hours[5]["update_time"] = _clock(NOW + timedelta(hours=6))  # 过点后才更新
    snap = _provider(weather_payload=_weather_payload(hours, _happy_days())) \
        .fetch_snapshot(Station, [MODEL_NAME])
    assert len(snap["hourly_time"]) == HOURLY_POINTS - 1
    assert (NOW + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M") \
        not in snap["hourly_time"]
    assert any("事后修订" in n for n in snap["issue_notes"])


def test_snapshot_daily_without_issue_day_dropped():
    """逐日块已滚到明天（不含起报日）：丢弃日块保逐小时主干（日界翻转形态）。"""
    base = datetime.combine(NOW.date() + timedelta(days=1), time())
    days = [_day_entry((base + timedelta(days=i)).date())
            for i in range(DAILY_POINTS)]
    snap = _provider(weather_payload=_weather_payload(_happy_hours(), days)) \
        .fetch_snapshot(Station, [MODEL_NAME])
    assert "daily_time" not in snap and "daily" not in snap
    assert any("不含起报日" in n for n in snap["issue_notes"])


def test_snapshot_missing_daily_keeps_hourly():
    """逐日块缺失绝不拖垮逐小时主干（base.py 的延长线契约）。"""
    snap = _provider(weather_payload=_weather_payload(_happy_hours(), None)) \
        .fetch_snapshot(Station, [MODEL_NAME])
    assert "daily_time" not in snap
    assert len(snap["hourly_time"]) == HOURLY_POINTS
    assert any("逐日块不可用" in n or "0 个不早于起报日" in n
               for n in snap["issue_notes"])


def test_snapshot_rejects_all_null_hourly():
    hours = [_hour_entry(NOW + timedelta(hours=i), temp=None, qpf=None)
             for i in range(HOURLY_POINTS)]
    with pytest.raises(RuntimeError, match="空快照"):
        _provider(weather_payload=_weather_payload(hours, _happy_days())) \
            .fetch_snapshot(Station, [MODEL_NAME])


def test_snapshot_hourly_count_drift_warns():
    snap = _provider(weather_payload=_weather_payload(
        _happy_hours()[:20], _happy_days())).fetch_snapshot(Station, [MODEL_NAME])
    assert len(snap["hourly_time"]) == 20
    assert any("20 点" in n for n in snap["issue_notes"])


def test_snapshot_requests_use_latlon_without_city_id():
    """天气/行政区请求都只能带 lat/lon：实测 cityId 会压过坐标，混进去就不是坐标寻址。"""
    prov = _provider()
    prov.fetch_snapshot(Station, [MODEL_NAME])
    weather_calls = [(u, p) for u, p in prov.session.calls if WEATHER_PATH in u]
    city_calls = [(u, p) for u, p in prov.session.calls if CITY_PATH in u]
    assert len(weather_calls) == 1 and len(city_calls) == 1
    for _, params in weather_calls + city_calls:
        assert "cityId" not in params
        assert params["lat"] == Station.lat and params["lon"] == Station.lon


def test_snapshot_city_metadata_failure_does_not_block():
    """getCityData 只是身份披露：失败也必须保住时间敏感的天气快照。"""
    def responder(url: str):
        if CITY_PATH in url:
            return 200, json.dumps({"code": 10, "msg": "Out Of Query Range"})
        if WEATHER_PATH in url:
            return 200, json.dumps(
                _weather_payload(_happy_hours(), _happy_days()))
        return 404, "{}"

    snap = MojiProvider(session=RoutingSession(responder), retries=0) \
        .fetch_snapshot(Station, [MODEL_NAME])
    assert len(snap["hourly_time"]) == HOURLY_POINTS
    assert snap["city_code"] is None and snap["city_name"] is None
    assert snap["location_distance_km"] is None
    assert snap["grid_lat"] == Station.lat and snap["grid_lon"] == Station.lon
    assert any("getCityData" in n for n in snap["issue_notes"])


def test_snapshot_weather_business_error_fails_without_retry():
    """天气主接口 code=10 是确定性失败：响亮上抛且不重试。"""
    prov = MojiProvider(
        session=RoutingSession(lambda url: (200, json.dumps(
            {"code": 10, "msg": "Out Of Query Range"}))),
        retries=3)
    with pytest.raises(MojiPayloadError, match="业务码"):
        prov.fetch_snapshot(Station, [MODEL_NAME])
    assert len(prov.session.calls) == 1    # 天气请求先发，失败后不再发城市请求


# ------------------------------------------------------------------ 接线
def test_source_registered_for_cli():
    """CLI SOURCE_SPECS 与 forecast/__init__ 的登记必须同步（缺一即运行期 KeyError）。"""
    from weather_eval.__main__ import SOURCE_MODELS
    assert "moji" in SOURCE_MODELS
    assert SOURCE_MODELS["moji"] == {MODEL_NAME}


def test_station_config_does_not_require_moji_city_id():
    """坐标寻址后站点不再需要墨迹专属码；config 层也不应再暴露该字段。"""
    from weather_eval.config import load_config
    cfg = load_config()
    assert MODEL_NAME in cfg.models
    assert all(not hasattr(s, "moji_city_id") for s in cfg.stations)
