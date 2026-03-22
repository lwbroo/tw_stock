"""
analysis.py — 回歸分析 + 回測引擎
════════════════════════════════════
功能：
  1. 特徵工程：從歷史K線 + 法人 + 月營收 計算因子
  2. OLS 迴歸：找出哪些因子最能預測未來漲跌
  3. 回測引擎：模擬買進 top-scored 股票的績效
  4. 動態權重：根據回歸結果自動更新評分模型的因子權重
════════════════════════════════════
"""

import math
import json
import os
import time
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime, date, timedelta
import logging

log = logging.getLogger("twse-analysis")

# ─── 模型權重持久化路徑 ───────────────────────────────
WEIGHTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_weights.json")

# ─── 預設因子權重（可被回歸結果覆蓋）───────────────────
DEFAULT_WEIGHTS = {
    "foreign_net_norm":    0.25,   # 外資淨買（標準化）
    "trust_net_norm":      0.15,   # 投信淨買（標準化）
    "dealer_net_norm":     0.05,   # 自營商
    "mom_pct":             0.12,   # 月增率
    "yoy_pct":             0.10,   # 年增率
    "rsi_score":           0.08,   # RSI 健康程度
    "macd_signal":         0.08,   # MACD 多空信號
    "vol_ratio":           0.07,   # 量比（今日量 / 均量）
    "above_ma20":          0.06,   # 站上 MA20
    "ma_cross":            0.04,   # MA5 > MA20 黃金交叉
}

# ════════════════════════════════════════════════════
# 工具：純 Python OLS 迴歸（不依賴 numpy）
# ════════════════════════════════════════════════════

def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))

def _mat_mul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    rows_A, cols_A = len(A), len(A[0])
    cols_B = len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(cols_A))
             for j in range(cols_B)] for i in range(rows_A)]

def _transpose(M: List[List[float]]) -> List[List[float]]:
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]

def _gauss_jordan_inverse(M: List[List[float]]) -> Optional[List[List[float]]]:
    """Gauss-Jordan 矩陣求逆"""
    n = len(M)
    aug = [M[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        # 找主元
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None  # 奇異矩陣
        aug[col], aug[pivot] = aug[pivot], aug[col]
        factor = aug[col][col]
        aug[col] = [x / factor for x in aug[col]]
        for row in range(n):
            if row != col:
                f = aug[row][col]
                aug[row] = [aug[row][k] - f * aug[col][k] for k in range(2 * n)]
    return [row[n:] for row in aug]

def ols_regression(X: List[List[float]], y: List[float]) -> Dict[str, Any]:
    """
    OLS 線性迴歸
    X: n × p 特徵矩陣（不含截距）
    y: n × 1 目標向量
    回傳: { coefficients, intercept, r_squared, residual_std }
    """
    import random as _rng
    n = len(y)
    p = len(X[0]) if X else 0
    if n < p + 2:
        return {"error": f"資料不足: {n} 筆，至少需要 {p+2} 筆"}

    # 偵測並移除常數欄（variance=0），用小擾動替代
    jitter_scale = 1e-6
    X_clean = []
    for row in X:
        new_row = []
        for j, v in enumerate(row):
            col_vals = [X[k][j] for k in range(n)]
            col_var  = sum((c - sum(col_vals)/n)**2 for c in col_vals) / n
            if col_var < 1e-10:
                # 常數欄：加微小隨機擾動
                new_row.append(v + _rng.gauss(0, jitter_scale))
            else:
                new_row.append(v)
        X_clean.append(new_row)

    # 加截距列
    Xa = [[1.0] + row for row in X_clean]
    Xt = _transpose(Xa)
    XtX = _mat_mul(Xt, Xa)
    Xty = [_dot(Xt[i], y) for i in range(len(Xt))]

    # Ridge regularization (λ=1e-4) 避免奇異
    ridge = 1e-4
    for i in range(len(XtX)):
        XtX[i][i] += ridge

    inv = _gauss_jordan_inverse(XtX)
    if inv is None:
        # 增大 ridge 再試一次
        for i in range(len(XtX)):
            XtX[i][i] += 0.01
        inv = _gauss_jordan_inverse(XtX)
        if inv is None:
            return {"error": "矩陣奇異，資料可能有問題（常數因子過多）"}

    # β = (X'X)^-1 X'y
    beta = [_dot(inv[i], Xty) for i in range(len(inv))]
    intercept = beta[0]
    coefs = beta[1:]

    # 計算 R²
    y_mean = sum(y) / n
    y_hat = [intercept + _dot(coefs, x) for x in X]
    ss_res = sum((yi - yhi) ** 2 for yi, yhi in zip(y, y_hat))
    ss_tot = sum((yi - y_mean) ** 2 for yi in y)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0
    rmse = math.sqrt(ss_res / n)

    return {
        "intercept":    round(intercept, 6),
        "coefficients": [round(c, 6) for c in coefs],
        "r_squared":    round(r2, 4),
        "rmse":         round(rmse, 4),
        "n_samples":    n,
    }

def pearson_corr(x: List[float], y: List[float]) -> float:
    """皮爾森相關係數"""
    n = len(x)
    if n < 2: return 0.0
    mx, my = sum(x)/n, sum(y)/n
    num = sum((xi-mx)*(yi-my) for xi, yi in zip(x, y))
    dx  = math.sqrt(sum((xi-mx)**2 for xi in x))
    dy  = math.sqrt(sum((yi-my)**2 for yi in y))
    return round(num / (dx * dy), 4) if dx * dy > 1e-10 else 0.0

def standardize(arr: List[float]) -> List[float]:
    """Z-score 標準化"""
    if not arr: return arr
    mu = sum(arr) / len(arr)
    std = math.sqrt(sum((x-mu)**2 for x in arr) / len(arr))
    if std < 1e-10: return [0.0] * len(arr)
    return [(x - mu) / std for x in arr]

# ════════════════════════════════════════════════════
# 特徵工程
# ════════════════════════════════════════════════════

FEATURE_NAMES = [
    "foreign_net_norm", "trust_net_norm", "dealer_net_norm",
    "mom_pct", "yoy_pct",
    "rsi_score", "macd_signal", "vol_ratio",
    "above_ma20", "ma_cross",
]

def compute_rsi(prices: List[float], n: int = 14) -> float:
    if len(prices) < n + 1: return 50.0
    ch = [prices[i] - prices[i-1] for i in range(1, len(prices))][-n:]
    g  = [max(v, 0) for v in ch]
    l  = [max(-v, 0) for v in ch]
    ag = sum(g) / n
    al = sum(l) / n
    if al < 1e-10: return 100.0
    return round(100 - 100 / (1 + ag / al), 2)

def compute_ema(prices: List[float], n: int) -> float:
    if not prices: return 0.0
    k, e = 2 / (n + 1), prices[0]
    for v in prices[1:]: e = v * k + e * (1 - k)
    return e

def compute_macd(prices: List[float]) -> float:
    if len(prices) < 26: return 0.0
    sl = prices[-35:]
    return round(compute_ema(sl, 12) - compute_ema(sl, 26), 4)

def compute_sma(prices: List[float], n: int) -> float:
    sl = prices[-n:]
    return sum(sl) / len(sl) if sl else 0.0

def rsi_score(rsi: float) -> float:
    """把 RSI 轉成 [-1, 1]：健康區 (45-65) 最高分"""
    if 45 <= rsi <= 65:  return  1.0
    if 65 < rsi <= 75:   return  0.5
    if 35 <= rsi < 45:   return  0.3
    if rsi > 75:          return -0.5  # 超買
    if rsi < 35:          return -0.3  # 超賣
    return 0.0

def extract_features(
    prices: List[float],
    volume: List[float],
    foreign_net: float,
    trust_net: float,
    dealer_net: float,
    mom_pct: float,
    yoy_pct: float,
    avg_foreign: float = 5000,
    avg_trust: float = 1000,
    avg_dealer: float = 500,
    avg_volume: float = 10000,
) -> Dict[str, float]:
    """
    計算單支股票的因子特徵向量
    回傳: { feature_name: value, ... }
    """
    if not prices or len(prices) < 5:
        return {k: 0.0 for k in FEATURE_NAMES}

    rsi   = compute_rsi(prices)
    macd  = compute_macd(prices)
    ma5   = compute_sma(prices, 5)
    ma20  = compute_sma(prices, 20)
    cur   = prices[-1]
    avg_v = sum(volume[-20:]) / min(len(volume), 20) if volume else avg_volume
    cur_v = volume[-1] if volume else avg_volume

    return {
        "foreign_net_norm":  foreign_net / max(avg_foreign, 1),
        "trust_net_norm":    trust_net   / max(avg_trust,   1),
        "dealer_net_norm":   dealer_net  / max(avg_dealer,  1),
        "mom_pct":           mom_pct     / 30.0,   # 歸一化：30% 視為上限
        "yoy_pct":           yoy_pct     / 50.0,
        "rsi_score":         rsi_score(rsi),
        "macd_signal":       1.0 if macd > 0 else -1.0,
        "vol_ratio":         cur_v / max(avg_v, 1),
        "above_ma20":        1.0 if cur > ma20 and ma20 > 0 else -1.0,
        "ma_cross":          1.0 if ma5 > ma20 and ma20 > 0 else -1.0,
    }

def features_to_vector(feat: Dict[str, float]) -> List[float]:
    return [feat.get(k, 0.0) for k in FEATURE_NAMES]

# ════════════════════════════════════════════════════
# 評分函式（使用動態權重）
# ════════════════════════════════════════════════════

def score_stock(features: Dict[str, float], weights: Dict[str, float] = None) -> float:
    """
    根據因子特徵 + 權重計算飆股分 (0-100)
    """
    w = weights or load_weights()
    raw = sum(features.get(k, 0.0) * w.get(k, 0.0) for k in FEATURE_NAMES)
    # 映射到 [0, 100]，raw 大約在 [-1, 1] 之間
    score = (raw + 1.0) / 2.0 * 100.0
    return round(max(0.0, min(100.0, score)), 1)

# ════════════════════════════════════════════════════
# 模型權重 I/O
# ════════════════════════════════════════════════════

def load_weights() -> Dict[str, float]:
    try:
        if os.path.exists(WEIGHTS_FILE):
            with open(WEIGHTS_FILE, "r") as f:
                data = json.load(f)
                return data.get("weights", DEFAULT_WEIGHTS)
    except Exception:
        pass
    return DEFAULT_WEIGHTS.copy()

def save_weights(weights: Dict[str, float], meta: Dict = None):
    data = {
        "weights":    weights,
        "updated_at": datetime.now().isoformat(),
        "meta":       meta or {},
    }
    with open(WEIGHTS_FILE, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    log.info(f"模型權重已儲存至 {WEIGHTS_FILE}")

def weights_info() -> Dict:
    try:
        if os.path.exists(WEIGHTS_FILE):
            with open(WEIGHTS_FILE, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return {"weights": DEFAULT_WEIGHTS, "updated_at": None, "meta": {}}

# ════════════════════════════════════════════════════
# 回測引擎
# ════════════════════════════════════════════════════

def run_backtest(
    stock_records: List[Dict],
    top_n: int = 10,
    hold_days: int = 5,
    min_score: float = 60.0,
) -> Dict:
    """
    回測：模擬每期選出 top-N 飆股評分的股票，持有 hold_days 天後賣出

    stock_records 格式：
    [
      {
        "code": "2330",
        "date": "2024-01-05",
        "close": 915.0,
        "forward_close": 940.0,   # hold_days 後的收盤
        "score": 78.5,
        "features": { ... }
      }, ...
    ]
    """
    if not stock_records:
        return {"error": "無回測資料"}

    # 按日期分組
    by_date: Dict[str, List[Dict]] = {}
    for r in stock_records:
        d = r.get("date", "")
        if d not in by_date:
            by_date[d] = []
        by_date[d].append(r)

    dates = sorted(by_date.keys())
    trades = []
    wins = 0
    total = 0
    total_return = 0.0
    equity = [1.0]  # 初始資金 = 1

    for d in dates:
        pool = [r for r in by_date[d]
                if r.get("score", 0) >= min_score
                and r.get("forward_close") is not None
                and r.get("close", 0) > 0]
        if not pool:
            equity.append(equity[-1])
            continue

        # 取 top_n
        pool.sort(key=lambda r: r["score"], reverse=True)
        selected = pool[:top_n]

        day_returns = []
        for s in selected:
            ret = (s["forward_close"] - s["close"]) / s["close"]
            day_returns.append(ret)
            trades.append({
                "date":     d,
                "code":     s["code"],
                "entry":    s["close"],
                "exit":     s["forward_close"],
                "return":   round(ret * 100, 2),
                "score":    s["score"],
                "win":      ret > 0,
            })
            total += 1
            if ret > 0:
                wins += 1
            total_return += ret

        avg_ret = sum(day_returns) / len(day_returns)
        equity.append(equity[-1] * (1 + avg_ret))

    if not trades:
        return {"error": "無符合條件的交易紀錄", "min_score": min_score}

    returns = [t["return"] for t in trades]
    win_rate = wins / total if total else 0
    avg_return = total_return / total * 100 if total else 0

    # 夏普值（假設無風險利率 = 0）
    if len(returns) > 1:
        mu  = sum(returns) / len(returns)
        std = math.sqrt(sum((r - mu)**2 for r in returns) / len(returns))
        sharpe = (mu / std * math.sqrt(252 / hold_days)) if std > 1e-6 else 0.0
    else:
        sharpe = 0.0

    # 最大回撤
    peak = equity[0]
    max_dd = 0.0
    for v in equity:
        if v > peak: peak = v
        dd = (peak - v) / peak
        if dd > max_dd: max_dd = dd

    # 分數桶分析
    buckets = {"80+": [], "60-80": [], "40-60": [], "<40": []}
    for t in trades:
        sc = t["score"]
        bucket = "80+" if sc >= 80 else "60-80" if sc >= 60 else "40-60" if sc >= 40 else "<40"
        buckets[bucket].append(t["return"])

    bucket_stats = {}
    for bk, rets in buckets.items():
        if rets:
            wr = sum(1 for r in rets if r > 0) / len(rets)
            bucket_stats[bk] = {
                "count":      len(rets),
                "win_rate":   round(wr * 100, 1),
                "avg_return": round(sum(rets) / len(rets), 2),
                "max_return": round(max(rets), 2),
                "min_return": round(min(rets), 2),
            }

    return {
        "summary": {
            "total_trades":   total,
            "win_rate":       round(win_rate * 100, 1),
            "avg_return_pct": round(avg_return, 2),
            "total_return_pct": round((equity[-1] - 1) * 100, 2),
            "sharpe_ratio":   round(sharpe, 2),
            "max_drawdown_pct": round(max_dd * 100, 2),
            "hold_days":      hold_days,
            "top_n":          top_n,
            "min_score":      min_score,
        },
        "equity_curve":  [round(v, 4) for v in equity],
        "bucket_stats":  bucket_stats,
        "trades":        trades[-50:],  # 最近 50 筆
        "dates":         dates,
    }

# ════════════════════════════════════════════════════
# 回歸分析：找出最能預測漲跌的因子
# ════════════════════════════════════════════════════

def run_factor_regression(
    samples: List[Dict],   # { features: {...}, forward_return: float }
    feature_names: List[str] = None,
) -> Dict:
    """
    對所有樣本跑 OLS 迴歸：forward_return ~ factors
    輸出因子係數、相關性、R²、改善建議
    """
    fn = feature_names or FEATURE_NAMES
    if len(samples) < len(fn) + 5:
        return {"error": f"樣本不足（{len(samples)} 筆），至少需要 {len(fn)+5} 筆"}

    X = [features_to_vector(s["features"]) for s in samples]
    y = [s["forward_return"] for s in samples]

    # OLS
    result = ols_regression(X, y)
    if "error" in result:
        return result

    coefs = result["coefficients"]
    r2    = result["r_squared"]

    # 因子係數表
    factor_table = []
    for i, name in enumerate(fn):
        c = coefs[i] if i < len(coefs) else 0.0
        xi = [s["features"].get(name, 0.0) for s in samples]
        corr = pearson_corr(xi, y)
        factor_table.append({
            "factor":      name,
            "coefficient": round(c, 6),
            "correlation": corr,
            "abs_coef":    abs(c),
            "direction":   "正向 ✅" if c > 0 else "負向 ⚠️",
        })

    # 按 |係數| 排序
    factor_table.sort(key=lambda x: x["abs_coef"], reverse=True)

    # 由係數推算新的建議權重（正規化）
    positive = [f for f in factor_table if f["coefficient"] > 0]
    total_pos = sum(f["abs_coef"] for f in positive) or 1.0
    suggested_weights = {}
    for f in factor_table:
        if f["coefficient"] > 0:
            suggested_weights[f["factor"]] = round(f["abs_coef"] / total_pos, 4)
        else:
            suggested_weights[f["factor"]] = 0.001   # 負相關因子給極小正權重

    # 分析報告
    top3 = factor_table[:3]
    weak = [f for f in factor_table if abs(f["correlation"]) < 0.05]
    report = {
        "r_squared":    r2,
        "quality":      "優秀 🔥" if r2 > 0.3 else "良好 ✅" if r2 > 0.15 else "待改善 ⚠️",
        "top_factors":  [f["factor"] for f in top3],
        "weak_factors": [f["factor"] for f in weak],
        "suggestion":   _generate_suggestion(r2, factor_table),
    }

    return {
        "regression":        result,
        "factor_table":      factor_table,
        "suggested_weights": suggested_weights,
        "current_weights":   load_weights(),
        "report":            report,
        "n_samples":         len(samples),
    }

def _generate_suggestion(r2: float, factors: List[Dict]) -> str:
    top = factors[0]["factor"] if factors else ""
    if r2 < 0.05:
        return f"模型解釋力偏低 (R²={r2})，建議增加更多歷史資料再重新訓練"
    if r2 < 0.15:
        return f"模型有一定解釋力，{top} 是最重要因子，可嘗試增加技術指標特徵"
    return f"模型表現良好 (R²={r2})，{top} 貢獻最大，建議定期（每週）重新訓練"

# ════════════════════════════════════════════════════
# 動態權重更新
# ════════════════════════════════════════════════════

def update_weights_from_regression(
    regression_result: Dict,
    blend: float = 0.4,    # 新舊權重混合比例 (0=全舊, 1=全新)
) -> Dict[str, float]:
    """
    把回歸建議的新權重與現有權重混合，避免劇烈變動
    blend=0.4 表示 40% 採用新回歸結果，60% 保留舊權重
    """
    current  = load_weights()
    suggested = regression_result.get("suggested_weights", {})
    if not suggested:
        return current

    blended = {}
    all_keys = set(list(current.keys()) + list(suggested.keys()))
    for k in all_keys:
        old_w = current.get(k, 0.01)
        new_w = suggested.get(k, old_w)
        blended[k] = round(old_w * (1 - blend) + new_w * blend, 4)

    # 正規化：確保總和為 1
    total = sum(blended.values())
    if total > 1e-6:
        blended = {k: round(v/total, 4) for k, v in blended.items()}

    meta = {
        "r_squared":   regression_result.get("regression", {}).get("r_squared"),
        "n_samples":   regression_result.get("n_samples"),
        "blend_ratio": blend,
        "top_factors": regression_result.get("report", {}).get("top_factors", []),
    }
    save_weights(blended, meta)
    return blended

# ════════════════════════════════════════════════════
# 模擬歷史樣本（當 TWSE 歷史 API 不夠用時）
# ════════════════════════════════════════════════════

def generate_synthetic_samples(
    stock_codes: List[str],
    n_per_stock: int = 20,
    seed: int = 42,
) -> List[Dict]:
    """
    生成模擬訓練樣本（示範用，正式部署後應替換為真實歷史資料）
    """
    import random
    rng = random.Random(seed)
    samples = []

    # 各因子對報酬率的真實影響（我們的「真理」）
    true_effects = {
        "foreign_net_norm":  0.03,
        "trust_net_norm":    0.02,
        "dealer_net_norm":   0.005,
        "mom_pct":           0.025,
        "yoy_pct":           0.015,
        "rsi_score":         0.02,
        "macd_signal":       0.015,
        "vol_ratio":         0.01,
        "above_ma20":        0.018,
        "ma_cross":          0.012,
    }

    for code in stock_codes:
        for _ in range(n_per_stock):
            feat = {k: rng.gauss(0, 1) for k in FEATURE_NAMES}
            # 目標：真實因子效果 + 噪音
            signal = sum(feat[k] * v for k, v in true_effects.items())
            noise  = rng.gauss(0, 0.02)
            fwd_return = signal + noise
            samples.append({
                "code":           code,
                "features":       feat,
                "forward_return": fwd_return,
                "synthetic":      True,
            })

    return samples

# ════════════════════════════════════════════════════
# 從真實歷史 K 線建立樣本
# ════════════════════════════════════════════════════

def build_samples_from_history(
    history_map: Dict[str, List[Dict]],   # code -> [{ date, open, high, low, close, volume }]
    inst_map:    Dict[str, Dict],         # code -> { foreign_net, trust_net, ... }
    rev_map:     Dict[str, Dict],         # code -> { mom_pct, yoy_pct }
    hold_days:   int = 5,
) -> Tuple[List[Dict], List[Dict]]:
    """
    從歷史 K 線建立（特徵, 未來報酬）訓練樣本

    回傳: (regression_samples, backtest_records)
    """
    reg_samples  = []
    bt_records   = []

    for code, rows in history_map.items():
        if len(rows) < hold_days + 20:
            continue
        inst = inst_map.get(code, {})
        rev  = rev_map.get(code, {})
        prices  = [r["close"]  for r in rows]
        volumes = [r["volume"] for r in rows]

        # 滾動窗口
        for i in range(20, len(rows) - hold_days):
            hist_prices  = prices[:i+1]
            hist_volumes = volumes[:i+1]
            cur_price    = prices[i]
            fwd_price    = prices[i + hold_days]
            fwd_return   = (fwd_price - cur_price) / cur_price if cur_price > 0 else 0.0

            feat = extract_features(
                prices=hist_prices,
                volume=hist_volumes,
                foreign_net=inst.get("foreign_net", 0),
                trust_net=inst.get("trust_net", 0),
                dealer_net=inst.get("dealer_net", 0),
                mom_pct=rev.get("mom_pct", 0),
                yoy_pct=rev.get("yoy_pct", 0),
            )

            w     = load_weights()
            score = score_stock(feat, w)

            reg_samples.append({
                "code":           code,
                "date":           rows[i]["date"],
                "features":       feat,
                "forward_return": fwd_return,
            })
            bt_records.append({
                "code":          code,
                "date":          rows[i]["date"],
                "close":         cur_price,
                "forward_close": fwd_price,
                "score":         score,
                "features":      feat,
            })

    return reg_samples, bt_records
