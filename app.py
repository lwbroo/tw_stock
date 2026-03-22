"""
╔══════════════════════════════════════════════════════╗
║          台股 PRO — 後端 API Server v2.0            ║
║          完整版：TWSE + MOPS + 三大法人 + 月營收     ║
╠══════════════════════════════════════════════════════╣
║  啟動: python app.py                                ║
║  文件: http://localhost:8000/docs                   ║
╚══════════════════════════════════════════════════════╝
"""

import sys, subprocess, os

# ── 自動安裝缺少的套件 ──
def ensure_packages():
    import importlib
    pkg_map = {"fastapi":"fastapi","uvicorn":"uvicorn","aiohttp":"aiohttp","aiofiles":"aiofiles"}
    missing = [pkg for pkg, mod in pkg_map.items() if not importlib.util.find_spec(mod)]
    if missing:
        print(f"📦 安裝缺少的套件: {', '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("✅ 安裝完成\n")

ensure_packages()

# ─────────────────────────────────────────────────────
import asyncio, json, time, re, logging, os
from datetime import datetime, date, timedelta
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

# 載入 .env 環境變數
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv 未安裝時直接跳過

FINMIND_TOKEN   = os.environ.get("FINMIND_TOKEN", "")
FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"

# ── FinMind 用量控制 ──────────────────────────────────
# 每小時上限 600，保守設定每日上限避免超用
_fm_usage: Dict[str, int] = {}   # { "2026-03-22": 42 }
_FM_DAILY_LIMIT = 400            # 每日最多用 400 次（留 buffer）
_FM_HOURLY_LIMIT = 500           # 每小時最多用 500 次（低於 600 上限）
_fm_hourly: Dict[str, int] = {}  # { "2026-03-22-16": 12 }

def fm_can_call(n: int = 1) -> bool:
    """檢查是否還有 FinMind 用量"""
    day  = datetime.now().strftime("%Y-%m-%d")
    hour = datetime.now().strftime("%Y-%m-%d-%H")
    daily  = _fm_usage.get(day,  0)
    hourly = _fm_hourly.get(hour, 0)
    return daily + n <= _FM_DAILY_LIMIT and hourly + n <= _FM_HOURLY_LIMIT

def fm_record(n: int = 1):
    """記錄 FinMind 用量"""
    day  = datetime.now().strftime("%Y-%m-%d")
    hour = datetime.now().strftime("%Y-%m-%d-%H")
    _fm_usage[day]   = _fm_usage.get(day,   0) + n
    _fm_hourly[hour] = _fm_hourly.get(hour, 0) + n

def fm_usage_today() -> dict:
    day  = datetime.now().strftime("%Y-%m-%d")
    hour = datetime.now().strftime("%Y-%m-%d-%H")
    used_day  = _fm_usage.get(day,  0)
    used_hour = _fm_hourly.get(hour, 0)
    return {
        "today":         used_day,
        "daily_limit":   _FM_DAILY_LIMIT,
        "daily_pct":     round(used_day / _FM_DAILY_LIMIT * 100, 1),
        "this_hour":     used_hour,
        "hourly_limit":  _FM_HOURLY_LIMIT,
        "can_call":      fm_can_call(),
    }

import aiohttp
from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from analysis import (
    run_factor_regression, run_backtest, update_weights_from_regression,
    build_samples_from_history, generate_synthetic_samples,
    extract_features, score_stock, load_weights, save_weights,
    weights_info, FEATURE_NAMES, DEFAULT_WEIGHTS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger("twse-pro")

# ═══════════════════════════════════════════════════════
# 快取
# ═══════════════════════════════════════════════════════
class Cache:
    def __init__(self): self._store: Dict[str, dict] = {}

    def get(self, key: str, ttl: int):
        e = self._store.get(key)
        if e and (time.time() - e["ts"]) < ttl:
            return e["data"]
        return None

    def set(self, key: str, data: Any):
        self._store[key] = {"ts": time.time(), "data": data}

    def clear(self):
        self._store.clear()

    def stats(self):
        now = time.time()
        return {k: {"age_s": round(now - v["ts"])} for k, v in self._store.items()}

cache = Cache()

# ─────────────────────────────────────────────────────
def is_market_open() -> bool:
    n = datetime.now()
    if n.weekday() >= 5: return False
    m = n.hour * 60 + n.minute
    return 9 * 60 <= m < 13 * 60 + 30

def today_str() -> str:
    return datetime.now().strftime("%Y%m%d")

def roc_year() -> int:
    return datetime.now().year - 1911

def recent_trading_days(n: int = 10) -> List[str]:
    days, d = [], date.today()
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d.strftime("%Y%m%d"))
        d -= timedelta(days=1)
    return days

def to_float(v, default=0.0) -> float:
    try:
        return float(str(v).replace(",", "").replace("+", "").strip())
    except:
        return default

def to_int(v, default=0) -> int:
    try:
        return int(str(v).replace(",", "").replace("+", "").strip())
    except:
        return default

def strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s).replace("\xa0", "").replace("&nbsp;", "").strip()

# ═══════════════════════════════════════════════════════
# HTTP Session
# ═══════════════════════════════════════════════════════
SESSION: Optional[aiohttp.ClientSession] = None

def headers(referer: str = "https://www.twse.com.tw/") -> dict:
    return {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept":          "application/json, text/html, */*;q=0.9",
        "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8",
        "Accept-Encoding": "gzip, deflate",
        "Referer":         referer,
    }

async def get_json(url: str, params: dict = None,
                   referer: str = "https://www.twse.com.tw/",
                   timeout: int = 15) -> Any:
    async with SESSION.get(
        url, params=params, headers=headers(referer),
        timeout=aiohttp.ClientTimeout(total=timeout), ssl=False
    ) as r:
        r.raise_for_status()
        return await r.json(content_type=None)

async def get_text(url: str, params: dict = None, data: dict = None,
                   method: str = "GET",
                   referer: str = "https://mops.twse.com.tw/",
                   timeout: int = 20, encoding: str = "utf-8") -> str:
    kw = dict(headers=headers(referer),
              timeout=aiohttp.ClientTimeout(total=timeout), ssl=False)
    if params: kw["params"] = params
    if data:   kw["data"]   = data
    if method == "GET":
        async with SESSION.get(url, **kw) as r:
            r.raise_for_status()
            return await r.text(encoding=encoding, errors="replace")
    else:
        async with SESSION.post(url, **kw) as r:
            r.raise_for_status()
            return await r.text(encoding=encoding, errors="replace")


# ═══════════════════════════════════════════════════════
# FinMind API — 穩定資料來源（取代 TWSE 直抓）
# ═══════════════════════════════════════════════════════

async def finmind_get(dataset: str, data_id: str = "",
                      start_date: str = "", end_date: str = "",
                      timeout: int = 20) -> List[dict]:
    """FinMind 統一取資料函式（含用量控制）"""
    if not FINMIND_TOKEN:
        raise ValueError("FINMIND_TOKEN 未設定，請檢查 .env 檔案")
    if not fm_can_call():
        u = fm_usage_today()
        raise ValueError(
            f"FinMind 今日用量已達上限 {u['today']}/{u['daily_limit']} 次，"
            f"本小時 {u['this_hour']}/{u['hourly_limit']} 次"
        )
    params = {
        "dataset":    dataset,
        "token":      FINMIND_TOKEN,
    }
    if data_id:    params["data_id"]    = data_id
    if start_date: params["start_date"] = start_date
    if end_date:   params["end_date"]   = end_date

    try:
        fm_record(1)  # 記錄用量
        raw = await get_json(FINMIND_API_URL, params=params,
                             referer="https://finmindtrade.com/", timeout=timeout)
        if raw.get("status") != 200:
            msg = raw.get("msg", "unknown error")
            log.warning(f"FinMind {dataset} {data_id}: {msg}")
            return []
        data = raw.get("data", [])
        log.debug(f"FinMind {dataset} {data_id}: {len(data)} 筆 "
                  f"[今日用量: {fm_usage_today()['today']}/{_FM_DAILY_LIMIT}]")
        return data
    except ValueError:
        raise
    except Exception as e:
        log.warning(f"FinMind {dataset} {data_id} 失敗: {e}")
        return []

async def _prices_finmind(codes: List[str], start_date: str = "") -> List[dict]:
    """FinMind TaiwanStockPrice — 取多支股票收盤（當日）"""
    if not start_date:
        start_date = datetime.now().strftime("%Y-%m-%d")
    results = []
    # FinMind 一次只能查一支，用小批次循序查
    for code in codes:
        try:
            rows = await finmind_get("TaiwanStockPrice", data_id=code,
                                     start_date=start_date)
            if rows:
                r = rows[-1]  # 最新一筆
                prev = to_float(rows[-2]["close"]) if len(rows) > 1 else to_float(r["close"])
                chg  = round(to_float(r["close"]) - prev, 2)
                results.append({
                    "code":       code,
                    "name":       "",
                    "open":       to_float(r.get("open")),
                    "high":       to_float(r.get("max")),
                    "low":        to_float(r.get("min")),
                    "close":      to_float(r.get("close")),
                    "change":     chg,
                    "change_pct": round(chg / prev * 100, 2) if prev else 0,
                    "volume":     to_int(r.get("Trading_Volume")),
                    "turnover":   to_int(r.get("Trading_money")),
                })
            await asyncio.sleep(0.2)
        except Exception as e:
            log.debug(f"FinMind price {code}: {e}")
    return results

async def _kline_finmind(code: str, months: int = 3) -> List[dict]:
    """FinMind TaiwanStockPrice — 個股日K歷史（穩定，週末可用）"""
    start = (datetime.now() - timedelta(days=months * 31)).strftime("%Y-%m-%d")
    rows  = await finmind_get("TaiwanStockPrice", data_id=code, start_date=start)
    result = []
    for r in rows:
        try:
            c = to_float(r.get("close"))
            if c <= 0: continue
            result.append({
                "date":   str(r.get("date", ""))[:10],
                "open":   to_float(r.get("open")),
                "high":   to_float(r.get("max")),
                "low":    to_float(r.get("min")),
                "close":  c,
                "volume": to_int(r.get("Trading_Volume")),
            })
        except Exception:
            continue
    result.sort(key=lambda x: x["date"])
    return result

async def _institutional_finmind_stock(code: str, start_date: str, end_date: str = "") -> dict:
    """FinMind — 單一個股法人買賣歷史（免費版可用，需指定 data_id）"""
    if not end_date: end_date = start_date
    if len(start_date) == 8 and "-" not in start_date:
        start_date = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}"
    if len(end_date) == 8 and "-" not in end_date:
        end_date = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"
    rows = await finmind_get("TaiwanStockInstitutionalInvestorsBuySell",
                              data_id=code, start_date=start_date, end_date=end_date)
    result = {"code": code, "foreign_net": 0, "trust_net": 0, "dealer_net": 0, "total_net": 0,
              "foreign_buy": 0, "foreign_sell": 0, "trust_buy": 0, "trust_sell": 0}
    for r in rows:
        name = str(r.get("name",""))
        buy  = to_int(r.get("buy")); sell = to_int(r.get("sell")); net = buy - sell
        if "外資" in name:
            result["foreign_buy"] += buy; result["foreign_sell"] += sell; result["foreign_net"] += net
        elif "投信" in name:
            result["trust_buy"] += buy; result["trust_sell"] += sell; result["trust_net"] += net
        elif "自營" in name:
            result["dealer_net"] += net
        result["total_net"] += net
    return result

async def _institutional_finmind(date_s: str = "") -> List[dict]:
    """FinMind 全市場法人 — 免費版不支援，回傳空 (付費才能用)"""
    # 免費版必須指定 data_id，全市場查詢是付費功能
    # 請改用 _institutional_finmind_stock(code, date) 查單支
    return []

async def _dummy_inst_placeholder(date_s: str = "") -> List[dict]:
    # placeholder，保留函式名稱避免其他地方呼叫出錯
    return []

async def __old_inst_fm(date_s: str = "") -> List[dict]:
    """已棄用 — 全市場法人需付費"""
    if not date_s:
        date_s = datetime.now().strftime("%Y-%m-%d")
    # 確保格式是 YYYY-MM-DD（FinMind 要求）
    if len(date_s) == 8 and "-" not in date_s:
        date_s = f"{date_s[:4]}-{date_s[4:6]}-{date_s[6:]}"
    rows = await finmind_get("TaiwanStockInstitutionalInvestorsBuySell",
                              start_date=date_s, end_date=date_s)
    # 聚合：每支股票三筆（外資/投信/自營），合成一筆
    agg: Dict[str, dict] = {}
    for r in rows:
        code = str(r.get("stock_id", ""))
        if not code: continue
        if code not in agg:
            agg[code] = {"code": code, "name": r.get("stock_name",""),
                         "foreign_net":0,"trust_net":0,"dealer_net":0,"total_net":0,
                         "foreign_buy":0,"foreign_sell":0,"trust_buy":0,"trust_sell":0}
        name = str(r.get("name", ""))
        buy  = to_int(r.get("buy"))
        sell = to_int(r.get("sell"))
        net  = buy - sell
        if "外資" in name:
            agg[code]["foreign_buy"]  += buy
            agg[code]["foreign_sell"] += sell
            agg[code]["foreign_net"]  += net
        elif "投信" in name:
            agg[code]["trust_buy"]  += buy
            agg[code]["trust_sell"] += sell
            agg[code]["trust_net"]  += net
        elif "自營" in name:
            agg[code]["dealer_net"] += net
        agg[code]["total_net"] += net
    return list(agg.values())

async def _revenue_finmind(year_roc: int = None, month: int = None) -> List[dict]:
    """FinMind TaiwanStockMonthRevenue — 月營收"""
    n = datetime.now()
    if year_roc is None:
        year_roc = n.year - 1911
        month    = n.month - 1 if n.month > 1 else 12
        if month == 12: year_roc -= 1
    # FinMind 使用西元年
    import calendar as _cal
    year_ce   = year_roc + 1911
    month_str = str(month).zfill(2)
    last_day  = _cal.monthrange(year_ce, month)[1]  # 正確的月末日期
    start     = f"{year_ce}-{month_str}-01"
    end       = f"{year_ce}-{month_str}-{last_day:02d}"
    rows      = await finmind_get("TaiwanStockMonthRevenue",
                                   start_date=start, end_date=end)
    result = []
    for r in rows:
        try:
            rev      = to_int(r.get("revenue"))
            rev_prev = to_int(r.get("last_month_revenue"))
            rev_ly   = to_int(r.get("last_year_revenue"))
            mom_pct  = round((rev - rev_prev) / rev_prev * 100, 2) if rev_prev else 0
            yoy_pct  = round((rev - rev_ly)   / rev_ly   * 100, 2) if rev_ly   else 0
            result.append({
                "code":         str(r.get("stock_id","")),
                "name":         r.get("company_name",""),
                "revenue":      rev,
                "revenue_prev": rev_prev,
                "revenue_ly":   rev_ly,
                "mom_pct":      mom_pct,
                "yoy_pct":      yoy_pct,
            })
        except Exception:
            continue
    return result

async def _margin_finmind(code: str, start_date: str = "") -> dict:
    """FinMind TaiwanStockMarginPurchaseShortSale — 融資融券"""
    if not start_date:
        start_date = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    rows = await finmind_get("TaiwanStockMarginPurchaseShortSale",
                              data_id=code, start_date=start_date)
    if not rows:
        return {"code": code, "margin_buy": 0, "margin_sell": 0, "margin_balance": 0}
    r = rows[-1]
    return {
        "code":            code,
        "margin_buy":      to_int(r.get("MarginPurchaseBuy")),
        "margin_sell":     to_int(r.get("MarginPurchaseSell")),
        "margin_balance":  to_int(r.get("MarginPurchaseBalance")),
        "short_sell":      to_int(r.get("ShortSaleSell")),
        "short_balance":   to_int(r.get("ShortSaleBalance")),
        "date":            str(r.get("date",""))[:10],
    }

# ═══════════════════════════════════════════════════════
# 1. 股價
# ═══════════════════════════════════════════════════════

async def _prices_finmind_all() -> List[dict]:
    """FinMind TaiwanStockPrice — 批次查主要股票（境外 IP 備用）"""
    # 主要上市股票清單（市值前100）
    MAJOR_CODES = [
        "2330","2317","2454","2881","2882","2412","1301","1303","2002","2308",
        "3008","2886","2303","2382","6505","2891","2892","2357","3711","2395",
        "4938","2379","2345","2409","3037","2498","2207","2301","2323","2327",
        "2376","2377","2385","2408","2448","2474","2492","2542","2543","2603",
        "2609","2615","2618","2633","2634","2637","2639","2641","2642","2645",
        "2801","2812","2820","2834","2836","2838","2845","2849","2850","2851",
        "2855","2867","2880","2883","2884","2885","2887","2888","2890","2897",
        "2912","3034","3045","3231","3474","3481","3673","4904","4958","5854",
        "6176","6239","6269","6278","6415","6446","6533","6669","8008","9910",
        "2393","2393","2352","2353","2356","2358","1590","2002","2006","2014",
    ]
    # 取最近3天確保有資料
    start = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d")
    end   = datetime.now().strftime("%Y-%m-%d")

    results = []
    # 每次查5支，批次處理節省用量
    batch_size = 5
    for i in range(0, min(len(MAJOR_CODES), 80), batch_size):
        batch = MAJOR_CODES[i:i+batch_size]
        tasks = [finmind_get("TaiwanStockPrice", data_id=code,
                              start_date=start, end_date=end) for code in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        for j, code in enumerate(batch):
            rows = batch_results[j]
            if isinstance(rows, Exception) or not rows:
                continue
            # 取最新一筆
            rows_sorted = sorted(rows, key=lambda r: str(r.get("date","")))
            r    = rows_sorted[-1]
            prev = to_float(rows_sorted[-2]["close"]) if len(rows_sorted) > 1 else to_float(r["close"])
            close = to_float(r.get("close"))
            if close <= 0: continue
            chg  = round(close - prev, 2)
            results.append({
                "code":       code,
                "name":       r.get("stock_id",""),
                "open":       to_float(r.get("open")),
                "high":       to_float(r.get("max")),
                "low":        to_float(r.get("min")),
                "close":      close,
                "change":     chg,
                "change_pct": round(chg / prev * 100, 2) if prev else 0,
                "volume":     to_int(r.get("Trading_Volume")),
                "turnover":   to_int(r.get("Trading_money")),
                "date":       str(r.get("date",""))[:10],
            })
        await asyncio.sleep(0.2)
    return results

async def _prices_all() -> List[dict]:
    """TWSE Open API — 全市場收盤"""
    raw = await get_json("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=12)
    out = []
    for item in raw:
        code = str(item.get("Code", "")).strip()
        if not code or len(code) != 4 or not code.isdigit():
            continue
        close = to_float(item.get("ClosingPrice"))
        opn   = to_float(item.get("OpeningPrice"))
        high  = to_float(item.get("HighestPrice"))
        low   = to_float(item.get("LowestPrice"))
        chg   = to_float(item.get("Change"))
        vol   = to_int(item.get("TradeVolume"))
        if close <= 0:
            continue
        out.append({
            "code":       code,
            "name":       item.get("Name", "").strip(),
            "open":       opn,
            "high":       high,
            "low":        low,
            "close":      close,
            "change":     chg,
            "change_pct": round(chg / opn * 100, 2) if opn else 0,
            "volume":     vol,
            "turnover":   to_int(item.get("TradeValue")),
        })
    return out

async def _prices_realtime(codes: List[str]) -> List[dict]:
    """TWSE MIS — 盤中即時報價"""
    ex_ids = "|".join(f"tse_{c}.tw" for c in codes)
    raw = await get_json(
        "https://mis.twse.com.tw/stock/api/getStockInfo.jsp",
        params={"ex_ch": ex_ids, "json": "1", "delay": "0"},
        referer="https://mis.twse.com.tw/", timeout=8
    )
    out = []
    for item in raw.get("msgArray", []):
        code = item.get("c", "")
        if not code:
            continue
        close = to_float(item.get("z") or item.get("y"))
        prev  = to_float(item.get("y"))
        chg   = round(close - prev, 2) if close and prev else 0
        out.append({
            "code":       code,
            "name":       item.get("n", ""),
            "open":       to_float(item.get("o")),
            "high":       to_float(item.get("h")),
            "low":        to_float(item.get("l")),
            "close":      close,
            "prev_close": prev,
            "change":     chg,
            "change_pct": round(chg / prev * 100, 2) if prev else 0,
            "volume":     to_int(item.get("v")),
            "bid":        to_float(item.get("b", "").split("_")[0]),
            "ask":        to_float(item.get("a", "").split("_")[0]),
            "realtime":   True,
        })
    return out

async def _price_history(code: str, days: int = 60, months: int = None) -> List[dict]:
    """TWSE STOCK_DAY — 個股日K
    days:   取最後幾個交易日
    months: 取最近幾個月（優先於 days，用於歷史訓練）
    """
    url = "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY"
    now = datetime.now()
    n_months = months if months else max(3, days // 20 + 1)
    rows = []
    for i in range(n_months):
        d  = now - timedelta(days=30 * i)
        ds = d.strftime("%Y%m%d")
        try:
            raw = await get_json(url, params={"response":"json","date":ds,"stockNo":code}, timeout=12)
            stat = raw.get("stat", "")
            data = raw.get("data", [])
            if stat == "OK" and data:
                for row in data:
                    if len(row) < 9: continue
                    rows.append({
                        "date":   row[0].replace("/", "-"),
                        "open":   to_float(row[3]),
                        "high":   to_float(row[4]),
                        "low":    to_float(row[5]),
                        "close":  to_float(row[6]),
                        "volume": to_int(row[1]),
                    })
                log.debug(f"K線 {code} {ds}: OK, {len(data)} 筆")
            else:
                log.debug(f"K線 {code} {ds}: stat={stat!r}, rows={len(data)}")
            await asyncio.sleep(0.3)
        except Exception as e:
            log.warning(f"K線 {code} {ds} 錯誤: {type(e).__name__}: {e}")
    rows.sort(key=lambda r: r["date"])
    # Remove duplicates
    seen, unique = set(), []
    for r in rows:
        if r["date"] not in seen:
            seen.add(r["date"]); unique.append(r)
    return unique[-days:] if not months else unique


async def _price_history_yahoo(code: str, months: int = 3) -> List[dict]:
    """用 yfinance 套件取得 K 線（週末 TWSE 被擋時備用）"""
    try:
        import yfinance as yf
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "yfinance", "-q"])
        import yfinance as yf

    import asyncio
    from datetime import datetime as _dt, timedelta as _td

    symbol   = f"{code}.TW"
    end_dt   = _dt.now()
    start_dt = end_dt - _td(days=months * 31)

    def _fetch():
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start_dt.strftime("%Y-%m-%d"),
                            end=end_dt.strftime("%Y-%m-%d"),
                            interval="1d", auto_adjust=True)
        return df

    try:
        # yfinance 是同步的，放到執行緒裡跑
        loop = asyncio.get_event_loop()
        df   = await loop.run_in_executor(None, _fetch)

        if df is None or df.empty:
            return []

        rows = []
        for idx, row in df.iterrows():
            try:
                c = float(row["Close"])
                if c <= 0: continue
                rows.append({
                    "date":   idx.strftime("%Y-%m-%d"),
                    "open":   round(float(row["Open"]),   2),
                    "high":   round(float(row["High"]),   2),
                    "low":    round(float(row["Low"]),    2),
                    "close":  round(c,                    2),
                    "volume": int(row.get("Volume", 0)),
                })
            except Exception:
                continue
        rows.sort(key=lambda x: x["date"])
        log.info(f"  yfinance {code}: {len(rows)} 筆")
        return rows
    except Exception as e:
        log.warning(f"  yfinance {code} 失敗: {e}")
        return []


async def _fetch_indices() -> dict:
    """TWSE + TWOTC 大盤指數（含日期）"""
    result = {
        "taiex": {"value": None, "change": None, "change_pct": None, "date": None},
        "otc":   {"value": None, "change": None, "change_pct": None, "date": None},
    }

    # TAIEX 加權指數
    try:
        raw = await get_json(
            "https://openapi.twse.com.tw/v1/exchangeReport/MI_INDEX",
            timeout=10
        )
        # 找 "發行量加權股價指數" 那筆
        for item in raw:
            name = item.get("指數名稱","") or item.get("Index","")
            if "發行量加權" in name or "TAIEX" in name.upper():
                val  = to_float(item.get("收盤指數") or item.get("ClosingIndex"))
                prev = to_float(item.get("前日收盤指數") or item.get("PreviousClosingIndex"))
                chg  = round(val - prev, 2) if val and prev else None
                pct  = round(chg / prev * 100, 2) if chg and prev else None
                date = item.get("資料日期") or item.get("Date") or datetime.now().strftime("%Y-%m-%d")
                result["taiex"] = {"value": val, "change": chg,
                                   "change_pct": pct, "date": date, "source": "TWSE"}
                break
    except Exception as e:
        log.debug(f"TAIEX index: {e}")

    # 若 TWSE 沒拿到，用 FinMind
    if not result["taiex"]["value"] and FINMIND_TOKEN:
        try:
            start = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d")
            rows  = await finmind_get("TaiwanStockTotalInstitutionalInvestors",
                                       start_date=start)
            # FinMind 無加權指數直接API，改用備用
        except Exception:
            pass

    # OTC 櫃買指數
    try:
        raw = await get_json(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainindex",
            referer="https://www.tpex.org.tw/", timeout=10
        )
        if raw and len(raw) > 0:
            item = raw[-1]  # 最新一筆
            val  = to_float(item.get("ClosePrice") or item.get("closeprice"))
            prev = to_float(item.get("PreviousClosePrice") or item.get("previouscloseprice"))
            chg  = round(val - prev, 2) if val and prev else None
            pct  = round(chg / prev * 100, 2) if chg and prev else None
            date = item.get("Date") or item.get("date") or datetime.now().strftime("%Y-%m-%d")
            result["otc"] = {"value": val, "change": chg,
                             "change_pct": pct, "date": date, "source": "TPEX"}
    except Exception as e:
        log.debug(f"OTC index: {e}")

    # 備用：從 prices 計算大盤近似值
    if not result["taiex"]["value"]:
        try:
            raw = await get_json(
                "https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL",
                timeout=8
            )
            # 這個API沒有指數，只是備用嘗試
        except Exception:
            pass

    return result

# ═══════════════════════════════════════════════════════
# 2. 三大法人
# ═══════════════════════════════════════════════════════
async def _institutional(date_s: str) -> List[dict]:
    """TWSE T86 — 三大法人"""
    raw = await get_json(
        "https://www.twse.com.tw/rwd/zh/fund/T86",
        params={"response": "json", "date": date_s, "selectType": "ALLBUT0999"},
        timeout=12
    )
    if raw.get("stat") != "OK":
        raise ValueError(f"T86 stat={raw.get('stat')}")
    out = []
    for row in raw.get("data", []):
        if len(row) < 9:
            continue
        code = str(row[0]).strip()
        if not code.isdigit():
            continue
        try:
            out.append({
                "code":         code,
                "name":         str(row[1]).strip(),
                "foreign_buy":  to_int(row[2]),
                "foreign_sell": to_int(row[3]),
                "foreign_net":  to_int(row[4]),
                "trust_buy":    to_int(row[6]),
                "trust_sell":   to_int(row[7]),
                "trust_net":    to_int(row[8]),
                "dealer_net":   to_int(row[10]) if len(row) > 10 else 0,
                "total_net":    to_int(row[-1]),
            })
        except Exception:
            continue
    return out

async def _consecutive(code: str) -> dict:
    """計算連續買超/賣超天數"""
    days, f_ser, t_ser = recent_trading_days(10), [], []
    for d in days:
        try:
            rows = await _institutional(d)
            for r in rows:
                if r["code"] == code:
                    f_ser.append(r["foreign_net"])
                    t_ser.append(r["trust_net"])
                    break
            await asyncio.sleep(0.35)
        except Exception:
            continue

    def consec(arr: List[int]) -> int:
        if not arr: return 0
        sign = 1 if arr[-1] > 0 else -1
        cnt  = 0
        for v in reversed(arr):
            if (v > 0) == (sign > 0): cnt += 1
            else: break
        return cnt * sign

    return {
        "code":           code,
        "foreign_days":   consec(f_ser),
        "trust_days":     consec(t_ser),
        "foreign_series": f_ser,
        "trust_series":   t_ser,
    }

# ═══════════════════════════════════════════════════════
# 3. MOPS 大股東異動
# ═══════════════════════════════════════════════════════
async def _mops_insiders(year: int, month: int) -> List[dict]:
    """MOPS ajax_t107s3 — 董監事持股異動"""
    html = await get_text(
        "https://mops.twse.com.tw/mops/web/ajax_t107s3",
        data={"encodeURIComponent":"1","step":"1","firstin":"1",
              "off":"1","TYPEK":"sii","year":str(year),"month":str(month).zfill(2)},
        method="POST", referer="https://mops.twse.com.tw/", encoding="utf-8"
    )
    out = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.DOTALL | re.IGNORECASE):
        tds   = re.findall(r"<td[^>]*>(.*?)</td>", row, re.DOTALL | re.IGNORECASE)
        if len(tds) < 8: continue
        cells = [strip_tags(td) for td in tds]
        code  = cells[0]
        if not code or not code.isdigit() or len(code) != 4: continue
        try:
            raw_sh = cells[6].replace(",", "").replace("+", "")
            shares = int(raw_sh) if raw_sh.lstrip("-").isdigit() else 0
            out.append({
                "code":         code,
                "company":      cells[1],
                "title":        cells[2],
                "person":       cells[3],
                "date_report":  cells[4],
                "type":         cells[5],
                "shares_delta": shares,
                "shares_after": to_int(cells[7]) if len(cells) > 7 else 0,
                "reason":       cells[8] if len(cells) > 8 else "",
                "is_buy":       shares > 0,
            })
        except Exception:
            continue
    return out

# ═══════════════════════════════════════════════════════
# 4. 月營收
# ═══════════════════════════════════════════════════════
async def _revenue(year: int, month: int) -> List[dict]:
    """MOPS nas/t21 — 月營收"""
    m_s = str(month).zfill(2)
    for market in ["sii", "otc"]:
        try:
            url  = f"https://mops.twse.com.tw/nas/t21/{market}/t21sc03_{year}_{m_s}_0.html"
            html = await get_text(url, referer="https://mops.twse.com.tw/", encoding="big5")
            rows = _parse_rev(html)
            if rows: return rows
        except Exception as e:
            log.debug(f"月營收 {market} {year}/{month}: {e}")
    return []

def _parse_rev(html: str) -> List[dict]:
    out = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.DOTALL | re.IGNORECASE):
        tds   = re.findall(r"<td[^>]*>(.*?)</td>", row, re.DOTALL | re.IGNORECASE)
        if len(tds) < 10: continue
        cells = [strip_tags(td) for td in tds]
        code  = cells[0]
        if not code or not code.isdigit() or len(code) != 4: continue
        try:
            out.append({
                "code":           code,
                "name":           cells[1],
                "revenue":        to_int(cells[2]),
                "revenue_prev":   to_int(cells[3]),
                "revenue_ly":     to_int(cells[4]),
                "mom_pct":        to_float(cells[5]),
                "yoy_pct":        to_float(cells[6]),
                "revenue_ytd":    to_int(cells[7]),
                "revenue_ytd_ly": to_int(cells[8]),
                "ytd_yoy_pct":    to_float(cells[9]),
            })
        except Exception:
            continue
    return out

# ═══════════════════════════════════════════════════════
# 5. 技術指標
# ═══════════════════════════════════════════════════════
def calc_indicators(prices: List[float]) -> dict:
    if not prices: return {}

    def sma(arr, n):
        sl = arr[-n:]
        return round(sum(sl) / len(sl), 2) if sl else 0

    def ema(arr, n):
        if len(arr) < 2: return arr[-1] if arr else 0
        k, e = 2 / (n + 1), arr[0]
        for v in arr[1:]: e = v * k + e * (1 - k)
        return round(e, 2)

    def rsi(arr, n=14):
        if len(arr) < n + 1: return None
        ch = [arr[i] - arr[i-1] for i in range(1, len(arr))][-n:]
        g  = [max(v, 0) for v in ch]
        l  = [max(-v, 0) for v in ch]
        ag, al = sum(g)/n, sum(l)/n
        return round(100 - 100 / (1 + ag / al), 1) if al else 100.0

    sl   = prices[-35:] if len(prices) >= 35 else prices
    ma5  = sma(prices, 5)
    ma20 = sma(prices, 20)
    cur  = prices[-1]
    macd_val = round(ema(sl, 12) - ema(sl, 26), 2) if len(sl) >= 26 else None

    return {
        "ma5":         ma5,
        "ma10":        sma(prices, 10),
        "ma20":        ma20,
        "ma60":        sma(prices, 60),
        "macd":        macd_val,
        "rsi14":       rsi(prices),
        "above_ma5":   cur > ma5  if cur and ma5  else None,
        "above_ma20":  cur > ma20 if cur and ma20 else None,
        "golden_cross": ma5 > ma20 if ma5 and ma20 else None,
    }

# ═══════════════════════════════════════════════════════
# FastAPI
# ═══════════════════════════════════════════════════════
@asynccontextmanager
async def lifespan(app: FastAPI):
    global SESSION
    connector = aiohttp.TCPConnector(limit=20, ssl=False)
    SESSION = aiohttp.ClientSession(connector=connector)
    log.info("✅ HTTP Session 就緒")
    yield
    await SESSION.close()
    log.info("HTTP Session 已關閉")

app = FastAPI(
    title="台股 PRO API",
    description="TWSE 即時/收盤股價 · 三大法人 · MOPS 大股東 · 月營收 · 技術指標 · 飆股評分",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

def ok(data: Any, source: str = "", extra: dict = None) -> dict:
    r = {
        "success":    True,
        "data":       data,
        "source":     source,
        "count":      len(data) if isinstance(data, list) else None,
        "updated_at": datetime.now().isoformat(),
    }
    if extra: r.update(extra)
    return r

def fail(msg: str, status: int = 502):
    raise HTTPException(status_code=status, detail={"success": False, "error": msg})

# ───── Routes ─────────────────────────────────────────


@app.get('/api/debug/kline/{code}', tags=['系統'], summary='測試個股K線是否可取得')
async def debug_kline(code: str, date_str: str = None):
    """直接測試 TWSE STOCK_DAY API，看能不能拿到資料"""
    from datetime import datetime, timedelta
    url = "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY"
    results = []
    now = datetime.now()
    for i in range(3):
        d  = now - timedelta(days=30 * i)
        ds = d.strftime("%Y%m%d")
        try:
            raw = await get_json(url, params={"response":"json","date":ds,"stockNo":code}, timeout=12)
            stat = raw.get("stat","")
            data = raw.get("data",[])
            results.append({
                "date_query": ds,
                "stat": stat,
                "rows": len(data),
                "first_row": data[0] if data else None,
                "last_row":  data[-1] if data else None,
            })
        except Exception as e:
            results.append({"date_query": ds, "error": str(e)})
        await asyncio.sleep(0.5)
    return {"code": code, "results": results}


@app.get("/api/finmind/usage", tags=["系統"], summary="FinMind API 用量查詢")
def api_fm_usage():
    """查看今日 FinMind API 使用量"""
    u = fm_usage_today()
    return {
        **u,
        "status":  "⚠️ 接近上限" if u["daily_pct"] > 80 else "✅ 正常",
        "tip":     "歷史訓練約消耗 15-50 次，每日訓練 1-2 次即可",
    }

@app.get("/", tags=["系統"])
def root():
    return {
        "service":     "台股 PRO API v2.0",
        "status":      "running 🟢",
        "market_open": is_market_open(),
        "docs":        "http://localhost:8000/docs",
        "cache_keys":  list(cache._store.keys()),
    }

@app.get("/api/health", tags=["系統"])
def health():
    return {"ok": True, "ts": datetime.now().isoformat(), "market_open": is_market_open()}

# ── 股價 ──────────────────────────────────────────────


@app.get("/api/indices", tags=["指數"], summary="大盤指數（加權 + 櫃買）")
async def api_indices():
    """
    來源: TWSE + TPEX OpenAPI
    回傳: TAIEX 加權指數 + OTC 櫃買指數，含日期與漲跌
    快取: 5 分鐘
    """
    if c := cache.get("indices", 300): return c
    try:
        data = await _fetch_indices()
        res  = ok(data, "TWSE + TPEX")
        cache.set("indices", res)
        return res
    except Exception as e:
        fail(f"指數取得失敗: {e}")

@app.get("/api/prices", tags=["股價"], summary="全市場收盤股價")
async def api_prices():
    """股價資料：TWSE Open API（台灣IP）→ FinMind（境外IP備援）"""
    ttl = 60 if is_market_open() else 600
    if c := cache.get("prices", ttl): return c

    # 先試 TWSE（速度快，台灣IP可用）
    try:
        data = await _prices_all()
        if data and len(data) > 100:   # 確認有足夠資料
            res = ok(data, "TWSE Open API")
            cache.set("prices", res)
            return res
    except Exception as e:
        log.info(f"TWSE Open API 失敗（可能境外IP），改用 FinMind: {e}")

    # TWSE 失敗 → FinMind 備援（境外部署時使用）
    if FINMIND_TOKEN:
        try:
            data = await _prices_finmind_all()
            if data:
                res = ok(data, "FinMind TaiwanStockPrice")
                cache.set("prices", res)
                return res
        except Exception as e:
            log.warning(f"FinMind 股價也失敗: {e}")

    fail("股價 API 暫時無法取得，請稍後再試")

@app.get("/api/realtime", tags=["股價"], summary="盤中即時報價")
async def api_realtime(codes: str = Query(..., description="代號，逗號分隔 e.g. 2330,2317")):
    """TWSE MIS — 僅開盤時間有效，含買賣報價。快取: 5秒"""
    code_list = [c.strip() for c in codes.split(",") if c.strip()]
    if not code_list: fail("請提供股票代號", 400)
    key = "rt_" + "_".join(sorted(code_list))
    if c := cache.get(key, 5): return c
    try:
        data = await _prices_realtime(code_list)
        res  = ok(data, "TWSE MIS Realtime")
        cache.set(key, res)
        return res
    except Exception as e:
        fail(f"即時報價失敗: {e}")

@app.get("/api/history/{code}", tags=["股價"], summary="個股K線歷史 + 技術指標")
async def api_history(code: str, days: int = Query(60, ge=5, le=120)):
    """TWSE STOCK_DAY — 日K + MA5/MA20/RSI/MACD。快取: 10分鐘"""
    key = f"hist_{code}_{days}"
    if c := cache.get(key, 600): return c
    try:
        rows       = await _price_history(code, days)
        closes     = [r["close"] for r in rows]
        indicators = calc_indicators(closes)
        res        = ok(rows, "TWSE STOCK_DAY", {"indicators": indicators})
        cache.set(key, res)
        return res
    except Exception as e:
        fail(f"K線歷史失敗 ({code}): {e}")

# ── 三大法人 ─────────────────────────────────────────

@app.get("/api/institutional", tags=["三大法人"], summary="三大法人買賣超")
async def api_institutional(
    date_str: Optional[str] = Query(None, description="YYYYMMDD，預設今日")
):
    """TWSE T86 — 外資/投信/自營商 淨買超。快取: 5分鐘。自動回退到最近交易日"""
    ds  = date_str or today_str()
    key = f"inst_{ds}"
    if c := cache.get(key, 300): return c
    # 法人全市場資料：FinMind 免費版不支援，直接用 TWSE T86
    # (FinMind 全市場法人查詢需付費 backer/sponsor 方案)
    for fallback in [ds] + recent_trading_days(5):
        try:
            data = await _institutional(fallback)
            if data:
                res = ok(data, f"TWSE T86 ({fallback})", {"date": fallback})
                cache.set(key, res)
                return res
        except Exception as e:
            log.warning(f"三大法人 {fallback}: {e}")
        await asyncio.sleep(0.5)
    fail("三大法人資料暫時無法取得")

@app.get("/api/institutional/consecutive/{code}", tags=["三大法人"], summary="連續買超天數")
async def api_consecutive(code: str):
    """計算外資/投信連續買超天數 (查最近10個交易日)。快取: 15分鐘"""
    key = f"consec_{code}"
    if c := cache.get(key, 900): return c
    try:
        data = await _consecutive(code)
        res  = {**data, "success": True, "updated_at": datetime.now().isoformat()}
        cache.set(key, res)
        return res
    except Exception as e:
        fail(f"連續買超計算失敗 ({code}): {e}")

# ── MOPS 大股東 ───────────────────────────────────────

@app.get("/api/mops/insiders", tags=["MOPS"], summary="大股東持股異動月報")
async def api_mops(
    year:  Optional[int] = Query(None, description="民國年 e.g. 113"),
    month: Optional[int] = Query(None, description="月份 1-12"),
):
    """MOPS ajax_t107s3 — 董事長/董事/監察人/大股東異動。快取: 1小時"""
    n = datetime.now()
    y = year  or (n.year - 1911)
    m = month or n.month
    key = f"mops_{y}_{m}"
    if c := cache.get(key, 3600): return c
    try:
        data = await _mops_insiders(y, m)
        res  = ok(data, "MOPS 公開資訊觀測站",
                  {"year_roc":   y, "month": m,
                   "buy_count":  sum(1 for d in data if d["is_buy"]),
                   "sell_count": sum(1 for d in data if not d["is_buy"])})
        cache.set(key, res)
        return res
    except Exception as e:
        fail(f"MOPS 大股東異動失敗: {e}")

@app.get("/api/mops/insiders/{code}", tags=["MOPS"], summary="個股大股東異動 (本月+上月)")
async def api_mops_code(code: str):
    """個股大股東異動，合併本月與上月。快取: 1小時"""
    key = f"mops_code_{code}"
    if c := cache.get(key, 3600): return c
    n = datetime.now()
    all_data: List[dict] = []
    for yr, mo in [(n.year-1911, n.month),
                   (n.year-1911 if n.month>1 else n.year-1912, n.month-1 if n.month>1 else 12)]:
        try:
            rows      = await _mops_insiders(yr, mo)
            all_data += [r for r in rows if r["code"] == code]
            await asyncio.sleep(0.3)
        except Exception:
            pass
    all_data.sort(key=lambda r: r.get("date_report", ""), reverse=True)
    res = ok(all_data, "MOPS 公開資訊觀測站")
    cache.set(key, res)
    return res

# ── 月營收 ────────────────────────────────────────────

@app.get("/api/revenue", tags=["月營收"], summary="上市公司月營收")
async def api_revenue(
    year:  Optional[int] = Query(None, description="民國年"),
    month: Optional[int] = Query(None, description="月份 1-12"),
):
    """MOPS nas/t21/sii — 月增率/年增率/累計。快取: 1小時。10日前取上上月"""
    n = datetime.now()
    # 月營收通常於次月10日前公告
    if month is None:
        if n.day <= 10:
            m = n.month - 2 if n.month > 2 else (12 + n.month - 2)
        else:
            m = n.month - 1 if n.month > 1 else 12
    else:
        m = month
    if year is None:
        y = n.year - 1911
        if m >= n.month: y -= 1   # 跨年修正
    else:
        y = year
    key = f"rev_{y}_{m}"
    if c := cache.get(key, 3600): return c
    try:
        data = await _revenue(y, m)
        res  = ok(data, "MOPS 月營收", {"year_roc": y, "month": m})
        cache.set(key, res)
        return res
    except Exception as e:
        fail(f"月營收失敗: {e}")

# ── 飆股評分 ──────────────────────────────────────────

@app.get("/api/radar", tags=["飆股雷達"], summary="飆股評分排行 (整合四維)")
async def api_radar(top: int = Query(30, ge=5, le=100)):
    """
    平行抓取: 股價 + 三大法人 + MOPS + 月營收 → 計算飆股評分
    籌碼面(40) + 技術面(30) + 基本面(20) + 大股東(10) = 100分
    快取: 3分鐘
    """
    key = f"radar_{top}"
    if c := cache.get(key, 180): return c

    n        = datetime.now()
    rev_m    = n.month - 1 if n.month > 1 else 12
    rev_y    = n.year - 1911 if n.month > 1 else n.year - 1912
    mops_y, mops_m = n.year - 1911, n.month

    results = await asyncio.gather(
        _prices_all(),
        _institutional(today_str()),
        _revenue(rev_y, rev_m),
        _mops_insiders(mops_y, mops_m),
        return_exceptions=True
    )

    prices = results[0] if not isinstance(results[0], Exception) else []
    inst   = results[1] if not isinstance(results[1], Exception) else []
    rev    = results[2] if not isinstance(results[2], Exception) else []
    mops   = results[3] if not isinstance(results[3], Exception) else []

    inst_idx  = {r["code"]: r for r in inst}
    rev_idx   = {r["code"]: r for r in rev}
    mops_cnt  = {}
    for r in mops:
        if r.get("is_buy"):
            mops_cnt[r["code"]] = mops_cnt.get(r["code"], 0) + 1

    scored = []
    for p in prices:
        code = p["code"]
        i    = inst_idx.get(code, {})
        r    = rev_idx.get(code, {})
        fn   = i.get("foreign_net",  0)
        tn   = i.get("trust_net",    0)
        dn   = i.get("dealer_net",   0)
        mom  = r.get("mom_pct", 0)
        yoy  = r.get("yoy_pct", 0)

        # ── 籌碼面 (40) ──
        chip = 0
        if fn > 10000: chip += 20
        elif fn > 3000: chip += 13
        elif fn > 0:    chip += 6
        if tn > 2000: chip += 12
        elif tn > 500:  chip += 7
        elif tn > 0:    chip += 3
        if dn > 0: chip += 4
        if fn > 0 and tn > 0: chip += 4   # 外資投信同步買，加分
        chip = min(chip, 40)

        # ── 技術面 (30) ──
        tech  = 0
        cpct  = p.get("change_pct", 0)
        close = p.get("close", 0)
        opn   = p.get("open",  0)
        if cpct > 5:  tech += 10
        elif cpct > 2: tech += 7
        elif cpct > 0: tech += 4
        if close > opn and opn > 0: tech += 5   # 收上影K
        vol = p.get("volume", 0)
        if vol > 30000:  tech += 8
        elif vol > 10000: tech += 5
        elif vol > 3000:  tech += 2
        tech = min(tech, 30)

        # ── 基本面 (20) ──
        fund = 0
        if mom > 30:  fund += 12
        elif mom > 15: fund += 8
        elif mom > 5:  fund += 4
        elif mom > 0:  fund += 2
        if yoy > 50:  fund += 8
        elif yoy > 20: fund += 5
        elif yoy > 0:  fund += 2
        fund = min(fund, 20)

        # ── 大股東 (10) ──
        insider = min(mops_cnt.get(code, 0) * 4, 10)

        score = round(chip + tech + fund + insider)

        signals = []
        if fn > 5000:              signals.append(f"外資+{fn//1000}萬張")
        if tn > 1000:              signals.append(f"投信+{tn//1000}萬張")
        if code in mops_cnt:       signals.append("大股東買進")
        if mom > 20:               signals.append(f"月增+{mom:.1f}%")
        if yoy > 30:               signals.append(f"年增+{yoy:.1f}%")
        if cpct > 3:               signals.append(f"今漲{cpct:.1f}%")
        if fn > 0 and tn > 0:      signals.append("外資投信共買")

        scored.append({
            **p,
            "foreign_net":   fn,
            "trust_net":     tn,
            "dealer_net":    dn,
            "total_net":     i.get("total_net", 0),
            "mom_pct":       mom,
            "yoy_pct":       yoy,
            "score":         score,
            "score_chip":    chip,
            "score_tech":    tech,
            "score_fund":    fund,
            "score_insider": insider,
            "signals":       signals,
            "mops_buy":      code in mops_cnt,
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    top_list = scored[:top]

    res = ok(top_list, "TWSE + MOPS 整合評分", {
        "total_stocks":  len(scored),
        "strong_80":     sum(1 for s in scored if s["score"] >= 80),
        "potential_60":  sum(1 for s in scored if s["score"] >= 60),
        "with_mops_buy": sum(1 for s in scored if s["mops_buy"]),
    })
    cache.set(key, res)
    return res

# ── 個股整合摘要 ─────────────────────────────────────

@app.get("/api/stock/{code}", tags=["個股"], summary="個股整合摘要")
async def api_stock(code: str):
    """
    一次回傳: 即時價格 + 三大法人 + K線 + 技術指標 + MOPS + 月營收
    快取: 2分鐘
    """
    key = f"stock_{code}"
    if c := cache.get(key, 120): return c

    n     = datetime.now()
    rev_m = n.month - 1 if n.month > 1 else 12
    rev_y = n.year - 1911 if n.month > 1 else n.year - 1912

    results = await asyncio.gather(
        _prices_realtime([code]) if is_market_open() else _prices_all(),
        _institutional(today_str()),
        _price_history(code, 60),
        _mops_insiders(n.year - 1911, n.month),
        _revenue(rev_y, rev_m),
        return_exceptions=True
    )

    p_list = results[0] if not isinstance(results[0], Exception) else []
    i_list = results[1] if not isinstance(results[1], Exception) else []
    h_list = results[2] if not isinstance(results[2], Exception) else []
    m_list = results[3] if not isinstance(results[3], Exception) else []
    r_list = results[4] if not isinstance(results[4], Exception) else []

    price  = next((x for x in p_list if x.get("code") == code), None)
    inst   = next((x for x in i_list if x.get("code") == code), None)
    rev    = next((x for x in r_list if x.get("code") == code), None)
    mops   = [x for x in m_list if x.get("code") == code]
    closes = [h["close"] for h in h_list]

    res = {
        "success":       True,
        "code":          code,
        "price":         price,
        "institutional": inst,
        "history":       h_list,
        "indicators":    calc_indicators(closes),
        "mops":          mops,
        "revenue":       rev,
        "updated_at":    datetime.now().isoformat(),
    }
    cache.set(key, res)
    return res

# ── 快取管理 ─────────────────────────────────────────

@app.get("/api/cache/stats", tags=["系統"])
def cache_stats():
    return {"cache": cache.stats()}

@app.delete("/api/cache", tags=["系統"])
def clear_cache():
    cache.clear()
    return {"cleared": True, "ts": datetime.now().isoformat()}


# ════════════════════════════════════════════════════
# 回歸分析 + 回測 Routes
# ════════════════════════════════════════════════════

@app.get('/api/analysis/weights', tags=['回歸分析'], summary='目前模型權重')
def api_weights():
    """查看目前因子權重與上次訓練資訊"""
    return weights_info()

@app.post('/api/analysis/weights/reset', tags=['回歸分析'], summary='重設為預設權重')
def api_reset_weights():
    """重設模型權重為預設值"""
    save_weights(DEFAULT_WEIGHTS, {"reset": True})
    return {"success": True, "weights": DEFAULT_WEIGHTS}

@app.get('/api/analysis/regression', tags=['回歸分析'], summary='跑回歸分析')
async def api_regression(
    use_real: bool = Query(True,  description='True=嘗試用真實歷史資料；False=用模擬資料示範'),
    hold_days: int = Query(5,     description='持有天數（計算未來幾日報酬）'),
    min_samples: int = Query(100, description='最少需要幾筆樣本'),
    blend: float = Query(0.4,    description='新舊權重混合比例 0~1'),
    auto_update: bool = Query(False, description='True=自動更新模型權重'),
):
    """
    核心功能：對歷史資料跑 OLS 迴歸，找出最能預測未來漲跌的因子。
    - use_real=True：先嘗試從 TWSE 抓歷史 K 線建立樣本
    - use_real=False：用合成樣本示範（不依賴網路）
    - auto_update=True：回歸完自動更新模型權重
    快取: 10 分鐘
    """
    key = f'regression_{hold_days}_{use_real}'
    if c := cache.get(key, 600): return c

    samples = []

    if use_real:
        # 嘗試用真實資料
        try:
            codes = list({
                '2330','2317','2454','2881','2882','2412','1301','1303',
                '2002','2308','3008','2886','2303','2382','6505','2891',
                '2892','2357','3711','2395','4938','2379','2345','2409','3037'
            })

            # 循序爬取 K 線（避免 TWSE rate limit）
            n = datetime.now()
            rev_m = n.month - 1 if n.month > 1 else 12
            rev_y = n.year - 1911 if n.month > 1 else n.year - 1912

            hist_map = {}
            for code in list(codes)[:6]:
                try:
                    rows = await _price_history(code, days=60)
                    if rows and len(rows) >= hold_days + 5:
                        hist_map[code] = rows
                        log.info(f"  K線 {code}: {len(rows)} 筆")
                    await asyncio.sleep(0.5)
                except Exception as e:
                    log.debug(f"  K線 {code} 失敗: {e}")

            inst_map, rev_map = {}, {}
            try:
                inst_list = await _institutional(today_str())
                inst_map  = {r["code"]: r for r in inst_list}
            except Exception:
                pass
            try:
                rev_list = await _revenue(rev_y, rev_m)
                rev_map  = {r["code"]: r for r in rev_list}
            except Exception:
                pass

            reg_samples, _ = build_samples_from_history(
                hist_map, inst_map, rev_map, hold_days
            )
            samples = reg_samples
            log.info(f'真實樣本: {len(samples)} 筆（{len(hist_map)} 支 K 線）')
        except Exception as e:
            log.warning(f'真實資料取得失敗，改用合成資料: {e}')

    # 樣本不足時補充合成資料
    if len(samples) < min_samples:
        needed = min_samples - len(samples)
        log.info(f'補充合成樣本 {needed} 筆')
        synth = generate_synthetic_samples(
            ['2330','2317','2454','2881','2412','2308','3008','2303','2382','3711'],
            n_per_stock=max(10, needed // 10)
        )
        samples += synth

    if not samples:
        raise HTTPException(status_code=500, detail='無法建立訓練樣本')

    result = run_factor_regression(samples)
    if 'error' in result:
        raise HTTPException(status_code=500, detail=result['error'])

    # 自動更新權重
    if auto_update and 'suggested_weights' in result:
        new_w = update_weights_from_regression(result, blend=blend)
        result['weights_updated'] = True
        result['new_weights'] = new_w
    else:
        result['weights_updated'] = False

    cache.set(key, result)
    return result



@app.get('/api/analysis/train/historical', tags=['回歸分析'], summary='用真實歷史資料訓練（較慢但準確）')
async def api_train_historical(
    months:    int   = Query(3,   description='抓幾個月的歷史資料', ge=1, le=12),
    hold_days: int   = Query(5,   description='持有天數（計算未來幾日報酬）'),
    blend:     float = Query(0.3, description='新舊權重混合比例'),
    n_stocks:  int   = Query(8,   description='使用幾支股票'),
):
    """
    真實歷史訓練：
    1. 從 TWSE 爬取過去 N 個月每支股票的日K線
    2. 計算 10 個技術指標因子
    3. 以「未來 hold_days 日報酬」為目標做 OLS 迴歸
    4. 用回歸結果更新模型權重
    注意：約需 30-90 秒（依股票數和月份數）
    """
    codes = [
        '2330','2317','2454','2881','2882','2412',
        '1301','2002','2308','3008','2886','2303',
        '2382','6505','2891','2357','3711','2395',
        '4938','2379','2345','2409','3037','1303','2892'
    ][:n_stocks]

    log.info(f"歷史訓練開始: {n_stocks} 支股票 × {months} 個月，持有 {hold_days} 日")

    # 清快取
    for key in list(cache._store.keys()):
        if any(k in key for k in ['regression','radar','hist_','bt_']):
            cache._store.pop(key, None)

    # ── Step 1: 循序爬取 K 線歷史（避免 rate limit）──
    log.info("Step 1/4: 爬取歷史 K 線（循序，每支間隔 0.8 秒）...")
    hist_map = {}
    use_finmind = bool(FINMIND_TOKEN)
    log.info(f"  資料來源: {'FinMind ✅' if use_finmind else 'TWSE + Yahoo'}")

    for code in codes:
        rows = []
        min_rows = max(hold_days + 5, 10)

        if use_finmind:
            # FinMind 優先（穩定，週末也可用）
            try:
                rows = await _kline_finmind(code, months=months)
                if rows:
                    log.info(f"  ✅ {code}: {len(rows)} 筆 (FinMind)")
            except Exception as e:
                log.debug(f"  FinMind {code}: {e}")

        # FinMind 失敗或沒 token → TWSE
        if not rows or len(rows) < min_rows:
            try:
                rows = await _price_history(code, months=months)
                if rows: log.info(f"  ✅ {code}: {len(rows)} 筆 (TWSE)")
            except Exception as e:
                log.debug(f"  TWSE {code}: {e}")

        # 最後備援 → yfinance
        if not rows or len(rows) < min_rows:
            log.info(f"  {code} 改用 yfinance 備援...")
            try:
                rows = await _price_history_yahoo(code, months=months)
                if rows: log.info(f"  ✅ {code}: {len(rows)} 筆 (yfinance)")
            except Exception as e:
                log.debug(f"  yfinance {code}: {e}")

        if rows and len(rows) >= min_rows:
            hist_map[code] = rows
        else:
            log.info(f"  ⚠️  {code}: 只有 {len(rows) if rows else 0} 筆，跳過")

        await asyncio.sleep(0.3)

    log.info(f"  取得 {len(hist_map)}/{n_stocks} 支有效 K 線")

    if not hist_map:
        raise HTTPException(status_code=502, detail=(
            "無法取得任何 K 線資料。\n"
            "可能原因：\n"
            "1. TWSE 伺服器暫時無回應，請等 1 分鐘後再試\n"
            "2. 今日為假日，資料尚未更新\n"
            "3. 網路連線問題"
        ))

    # ── Step 2: 月營收（FinMind 優先）──
    log.info("Step 2/4: 取得月營收...")
    rev_map = {}
    try:
        if FINMIND_TOKEN:
            rev_list = await _revenue_finmind()
            rev_map  = {r["code"]: r for r in rev_list}
            log.info(f"  月營收: {len(rev_map)} 支 (FinMind)")
        if not rev_map:
            n = datetime.now()
            rev_m = n.month - 1 if n.month > 1 else 12
            rev_y = n.year - 1911 if n.month > 1 else n.year - 1912
            rev_list = await _revenue(rev_y, rev_m)
            rev_map  = {r["code"]: r for r in rev_list}
            log.info(f"  月營收: {len(rev_map)} 支 (MOPS)")
    except Exception as e:
        log.warning(f"  月營收失敗: {e}")

    # ── Step 3: 法人資料（FinMind 優先）──
    log.info("Step 3/4: 取得法人資料...")
    # 全市場法人 → TWSE T86（FinMind 免費版不支援全市場查詢）
    inst_map = {}
    for ds in recent_trading_days(5):
        try:
            inst_list = await _institutional(ds)
            if inst_list:
                inst_map = {r["code"]: r for r in inst_list}
                log.info(f"  法人資料: {len(inst_map)} 支 (TWSE, {ds})")
                break
        except Exception:
            pass
        await asyncio.sleep(0.4)
    if not inst_map:
        log.info("  法人資料：週末無資料，法人因子設為0繼續訓練")

    # ── Step 4: 建立真實訓練樣本 ──
    log.info("Step 4/4: 建立訓練樣本...")
    reg_samples, bt_records = [], []

    for code, rows in hist_map.items():
        inst  = inst_map.get(code, {})
        rev   = rev_map.get(code, {})
        prices  = [r["close"]  for r in rows]
        volumes = [r["volume"] for r in rows]

        # 計算全市場平均量（用於量比歸一化）
        avg_vol = sum(volumes[-20:]) / min(len(volumes), 20) if volumes else 10000

        # 滾動窗口建樣本
        for i in range(25, len(rows) - hold_days):
            cur_price = prices[i]
            fwd_price = prices[i + hold_days]
            if cur_price <= 0: continue
            fwd_return = (fwd_price - cur_price) / cur_price

            feat = extract_features(
                prices=prices[:i+1],
                volume=volumes[:i+1],
                foreign_net=inst.get("foreign_net", 0),
                trust_net=inst.get("trust_net", 0),
                dealer_net=inst.get("dealer_net", 0),
                mom_pct=rev.get("mom_pct", 0),
                yoy_pct=rev.get("yoy_pct", 0),
                avg_volume=avg_vol,
            )

            w     = load_weights()
            score = score_stock(feat, w)

            reg_samples.append({
                "code": code, "date": rows[i]["date"],
                "features": feat, "forward_return": fwd_return,
            })
            bt_records.append({
                "code": code, "date": rows[i]["date"],
                "close": cur_price, "forward_close": fwd_price,
                "score": score, "features": feat,
            })

    log.info(f"  樣本數: {len(reg_samples)} 筆（來自 {len(hist_map)} 支股票）")

    if len(reg_samples) < 30:
        # 補充少量合成資料讓迴歸能跑
        log.warning("真實樣本不足，補充部分合成資料")
        reg_samples += generate_synthetic_samples(list(hist_map.keys())[:5], n_per_stock=10)

    # ── 回歸分析 ──
    reg_result = run_factor_regression(reg_samples)
    if "error" in reg_result:
        raise HTTPException(status_code=500, detail=reg_result["error"])

    # ── 更新權重 ──
    new_weights = update_weights_from_regression(reg_result, blend=blend)

    # ── 回測 ──
    bt_result = {}
    if bt_records:
        try:
            bt_result = run_backtest(bt_records, top_n=8, hold_days=hold_days, min_score=50.0)
        except Exception as e:
            log.warning(f"回測失敗: {e}")

    # 統計報告
    returns = [s["forward_return"] for s in reg_samples]
    avg_ret = sum(returns) / len(returns) if returns else 0
    pos_ret = sum(1 for r in returns if r > 0) / len(returns) if returns else 0

    return {
        "success":         True,
        "mode":            "historical",
        "regression":      reg_result,
        "backtest":        bt_result,
        "new_weights":     new_weights,
        "data_summary": {
            "n_stocks":       len(hist_map),
            "n_samples":      len(reg_samples),
            "months":         months,
            "hold_days":      hold_days,
            "avg_fwd_return": round(avg_ret * 100, 3),
            "pct_positive":   round(pos_ret * 100, 1),
            "codes":          list(hist_map.keys()),
        },
        "trained_at": datetime.now().isoformat(),
    }

@app.get('/api/analysis/train', tags=['回歸分析'], summary='訓練並更新模型權重')
async def api_train(
    hold_days: int = Query(5,   description='持有天數'),
    blend:     float = Query(0.4, description='新舊權重混合比例'),
):
    """一鍵訓練：跑回歸 → 自動更新模型權重"""

    # 清除相關快取
    for key in list(cache._store.keys()):
        if 'regression' in key or 'radar' in key:
            cache._store.pop(key, None)

    codes = ['2330','2317','2454','2881','2412','2308','3008','2303','2382','3711',
             '2886','6505','2891','2357','2395','4938','2379','2345','2409','3037']

    reg_samples, bt_records = [], []

    # Step 1: 嘗試抓真實歷史資料
    try:
        n = datetime.now()
        rev_m = n.month - 1 if n.month > 1 else 12
        rev_y = n.year - 1911 if n.month > 1 else n.year - 1912

        # 分開執行，避免 index 錯位問題
        hist_results = await asyncio.gather(
            *[_price_history(code, 60) for code in codes[:12]],
            return_exceptions=True
        )
        hist_map = {
            codes[i]: hist_results[i]
            for i in range(12)
            if not isinstance(hist_results[i], Exception) and hist_results[i]
        }
        log.info(f'K線資料取得: {len(hist_map)} 支')

        # 法人資料（週末可能無資料，不影響訓練）
        try:
            inst_list = await _institutional(today_str())
            inst_map = {r["code"]: r for r in inst_list}
        except Exception:
            inst_map = {}
            log.info("法人資料無法取得（可能週末），使用空值繼續訓練")

        # 月營收
        try:
            rev_list = await _revenue(rev_y, rev_m)
            rev_map = {r["code"]: r for r in rev_list}
        except Exception:
            rev_map = {}

        if hist_map:
            reg_samples, bt_records = build_samples_from_history(
                hist_map, inst_map, rev_map, hold_days
            )
            log.info(f'真實樣本: {len(reg_samples)} 筆')

    except Exception as e:
        log.warning(f'真實資料失敗: {e}')
        reg_samples, bt_records = [], []

    # Step 2: 樣本不足時，補充合成資料
    NEED = 120
    if len(reg_samples) < NEED:
        extra = max(NEED - len(reg_samples), 60)
        n_per = max(extra // 10, 8)
        synth = generate_synthetic_samples(codes[:10], n_per_stock=n_per)
        reg_samples += synth
        log.info(f'補充合成樣本 {len(synth)} 筆，總計 {len(reg_samples)} 筆')

    if not reg_samples:
        raise HTTPException(status_code=500, detail='無法建立訓練樣本')

    # Step 3: 回歸分析
    reg_result = run_factor_regression(reg_samples)
    if 'error' in reg_result:
        # 回歸失敗時仍回傳有用資訊
        return {
            'success':     False,
            'error':       reg_result['error'],
            'n_samples':   len(reg_samples),
            'trained_at':  datetime.now().isoformat(),
        }

    # Step 4: 更新權重
    new_weights = update_weights_from_regression(reg_result, blend=blend)

    # Step 5: 回測（有真實資料才跑）
    bt_result = {}
    if bt_records:
        try:
            bt_result = run_backtest(bt_records, top_n=10, hold_days=hold_days, min_score=50.0)
        except Exception as e:
            log.warning(f'回測失敗: {e}')

    return {
        'success':     True,
        'regression':  reg_result,
        'backtest':    bt_result,
        'new_weights': new_weights,
        'n_samples':   len(reg_samples),
        'real_samples': len(bt_records),
        'trained_at':  datetime.now().isoformat(),
    }


@app.get('/api/analysis/backtest', tags=['回歸分析'], summary='回測績效')
async def api_backtest(
    top_n:     int   = Query(10,   description='每期選幾支股票'),
    hold_days: int   = Query(5,    description='持有天數'),
    min_score: float = Query(60.0, description='最低評分門檻'),
):
    """
    回測：模擬選出高分股票並持有 N 天的績效
    快取: 5 分鐘
    """
    key = f'bt_{top_n}_{hold_days}_{min_score}'
    if c := cache.get(key, 300): return c

    codes = ['2330','2317','2454','2881','2412','2308','3008','2303','2382','3711',
             '2886','6505','2891','2357','2395','4938','2379','2345','2409','3037']
    n = datetime.now()
    rev_m = n.month - 1 if n.month > 1 else 12
    rev_y = n.year - 1911 if n.month > 1 else n.year - 1912

    hist_map = {}
    try:
        for code in codes[:6]:   # 只取6支，避免太慢
            try:
                rows = await _price_history(code, days=60)
                if rows and len(rows) >= hold_days + 5:
                    hist_map[code] = rows
                await asyncio.sleep(0.5)
            except Exception as e:
                log.debug(f"backtest K線 {code}: {e}")
    except Exception as e:
        log.warning(f'K線爬取失敗: {e}')

    inst_map, rev_map = {}, {}
    try:
        inst_list = await _institutional(today_str())
        inst_map  = {r["code"]: r for r in inst_list}
    except Exception:
        pass
    try:
        rev_list = await _revenue(rev_y, rev_m)
        rev_map  = {r["code"]: r for r in rev_list}
    except Exception:
        pass

    try:
        _, bt_records = build_samples_from_history(hist_map, inst_map, rev_map, hold_days)
    except Exception as e:
        log.warning(f'回測樣本建立失敗: {e}')
        bt_records = []

    if not bt_records:
        # 用合成資料示範
        synth = generate_synthetic_samples(codes[:10], n_per_stock=20)
        bt_records = [{
            'code':          s['code'],
            'date':          '2024-01-01',
            'close':         100.0,
            'forward_close': 100.0 * (1 + s['forward_return']),
            'score':         score_stock(s['features']),
            'features':      s['features'],
        } for s in synth]

    result = run_backtest(bt_records, top_n=top_n, hold_days=hold_days, min_score=min_score)
    cache.set(key, result)
    return result

# ── 前端 HTML (解決 file:// CORS 問題) ───────────────

@app.get("/app", include_in_schema=False)
@app.get("/app/", include_in_schema=False)
async def serve_app():
    """從 API Server 直接提供前端頁面"""
    from fastapi.responses import FileResponse, HTMLResponse
    import os
    base = os.path.dirname(os.path.abspath(__file__))
    for name in ["twse_pro_live.html", "台股PRO_Mac版.html", "index.html"]:
        path = os.path.join(base, name)
        if os.path.exists(path):
            return FileResponse(path, media_type="text/html")
    return HTMLResponse("""<!DOCTYPE html><html lang="zh-TW"><head><meta charset="UTF-8">
<title>台股 PRO</title>
<style>
  body{font-family:system-ui,sans-serif;background:#0c0e12;color:#c8d6e8;
       display:flex;align-items:center;justify-content:center;height:100vh;
       margin:0;flex-direction:column;gap:12px;text-align:center;}
  code{background:#1d2433;padding:3px 10px;border-radius:6px;font-size:13px;}
  a{color:#60a5fa;text-decoration:none;}
  a:hover{text-decoration:underline;}
</style></head><body>
<div style="font-size:40px">⚠️</div>
<h2 style="margin:0">找不到前端 HTML 檔案</h2>
<p>請將 <code>twse_pro_live.html</code> 放到與 <code>app.py</code> 相同的資料夾</p>
<p style="color:#607898">然後重新整理此頁面</p>
<a href="/docs">→ 開啟 API 文件</a>
</body></html>""")

# ═══════════════════════════════════════════════════════
# 啟動
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════╗
║         台股 PRO API Server  v2.4.0                 ║
╠══════════════════════════════════════════════════════╣
║  🖥   前端介面  http://localhost:8000/app           ║
║  📖  API 文件  http://localhost:8000/docs           ║
╠══════════════════════════════════════════════════════╣
║  API 端點                                           ║
║  GET  /api/prices              全市場收盤           ║
║  GET  /api/realtime?codes=     盤中即時報價         ║
║  GET  /api/history/{code}      K線 + 技術指標       ║
║  GET  /api/institutional       三大法人買賣超       ║
║  GET  /api/mops/insiders       大股東異動月報       ║
║  GET  /api/revenue             月營收               ║
║  GET  /api/radar               飆股評分排行         ║
║  GET  /api/stock/{code}        個股整合摘要         ║
╚══════════════════════════════════════════════════════╝
""")
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False, log_level="info")
