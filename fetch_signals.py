import json
import os
from datetime import datetime, timedelta, timezone
import akshare as ak
import numpy as np
import pandas as pd

# 监控的标的列表
TARGETS = [
    {"symbol": "510050", "name": "上证50ETF", "qvix": "50etf"},
    {"symbol": "510300", "name": "沪深300ETF", "qvix": "300etf"},
    {"symbol": "510500", "name": "中证500ETF", "qvix": "500etf"},
    {"symbol": "588000", "name": "科创50ETF", "qvix": None},
]

HISTORY_FILE = "history.json"


def get_realtime_prices():
    """批量获取新浪 ETF 实时行情，用于校准日线接口盘后归档延迟"""
    price_map = {}
    try:
        rt_df = ak.fund_etf_spot_sina()
        if isinstance(rt_df, pd.DataFrame) and not rt_df.empty:
            for t in TARGETS:
                sym = t["symbol"]
                row = rt_df[rt_df["代码"].astype(str).str.contains(sym, na=False)]
                if not row.empty:
                    val = float(row["最新价"].iloc[0])
                    if val > 0:
                        price_map[sym] = round(val, 3)
    except Exception as e:
        print(f"[RT] realtime price fetch failed: {e}")
    return price_map


def get_iv_info(qvix_type, df_close):
    """获取波动率信息：过滤NaN后优先抓QVIX波指，失败则用20日历史波动率HV20兜底"""
    try:
        if qvix_type == "50etf":
            qdf = ak.index_option_50etf_qvix()
        elif qvix_type == "300etf":
            qdf = ak.index_option_300etf_qvix()
        elif qvix_type == "500etf":
            qdf = ak.index_option_500etf_qvix()
        else:
            qdf = None

        if qdf is not None and not qdf.empty:
            valid_series = pd.to_numeric(qdf["close"], errors="coerce").dropna()
            if len(valid_series) > 0:
                val = round(float(valid_series.iloc[-1]), 2)
                hist = valid_series.tail(250)
                pct = round(float((hist < val).mean() * 100), 1) if len(hist) > 10 else None
                if pct is not None:
                    level = "高波" if pct >= 70 else ("低波" if pct <= 30 else "中波")
                    return f"{val}% ({level} · 分位{pct}%)", pct
                return f"{val}% (QVIX)", None
    except Exception:
        pass

    try:
        rets = np.log(df_close / df_close.shift(1)).dropna()
        hv20 = round(float(rets.tail(20).std() * np.sqrt(252) * 100), 2)
        level = "高波" if hv20 >= 25 else ("低波" if hv20 <= 15 else "中波")
        return f"{hv20}% (HV20·{level})", None
    except Exception:
        return "暂不可用", None


def get_pcr_info(symbol):
    """通过上交所期权当月合约链统计认沽/认购成交量比(PCR)"""
    try:
        months_info = ak.option_sse_list_sina(symbol=symbol)
        if months_info is None:
            return None

        if isinstance(months_info, pd.DataFrame):
            if months_info.empty:
                return None
            first_month = str(months_info.iloc[0, 0]).replace("-", "").strip()[:6]
        elif isinstance(months_info, list) and len(months_info) > 0:
            first_month = str(months_info[0]).replace("-", "").strip()[:6]
        else:
            return None

        call_codes = ak.option_sse_codes_sina(
            symbol="看涨期权", trade_date=first_month, underlying=symbol
        )
        put_codes = ak.option_sse_codes_sina(
            symbol="看跌期权", trade_date=first_month, underlying=symbol
        )

        call_list = (
            call_codes["期权代码"].tolist()
            if isinstance(call_codes, pd.DataFrame)
            and not call_codes.empty
            and "期权代码" in call_codes.columns
            else []
        )
        put_list = (
            put_codes["期权代码"].tolist()
            if isinstance(put_codes, pd.DataFrame)
            and not put_codes.empty
            and "期权代码" in put_codes.columns
            else []
        )

        if not call_list or not put_list:
            return None

        def extract_vol(code):
            try:
                spot = ak.option_sse_realtime_sina(symbol=code)
                if isinstance(spot, pd.DataFrame) and not spot.empty:
                    k_col = spot.columns[0]
                    v_col = spot.columns[1]
                    row = spot[spot[k_col].astype(str).str.contains("成交量|volume", case=False, na=False)]
                    if not row.empty:
                        return float(row[v_col].iloc[0])
            except Exception:
                pass
            return 0.0

        call_vol = sum(extract_vol(c) for c in call_list[:20])
        put_vol = sum(extract_vol(c) for c in put_list[:20])

        print(f"[PCR] {symbol}({first_month}): call_vol={call_vol}, put_vol={put_vol}")
        if call_vol > 0:
            return round(put_vol / call_vol, 2)
    except Exception as e:
        print(f"[PCR] fetch failed for {symbol}: {e}")
    return None


def analyze_etf(target, rt_price_map):
    symbol = target["symbol"]
    name = target["name"]
    try:
        # 1. 抓取日线行情（新浪财经接口）
        sina_symbol = f"sh{symbol}"
        df = ak.fund_etf_hist_sina(symbol=sina_symbol)
        df = df.tail(60).copy()
        df["close"] = pd.to_numeric(df["close"])
        df["volume"] = pd.to_numeric(df["volume"])

        # 2. 用实时行情校准今日最新价
        latest_close = round(float(df["close"].iloc[-1]), 3)
        if symbol in rt_price_map:
            latest_close = rt_price_map[symbol]
            df.iloc[-1, df.columns.get_loc("close")] = latest_close

        ma20_series = df["close"].rolling(20).mean()
        ma5_series = df["close"].rolling(5).mean()
        ma20 = round(float(ma20_series.iloc[-1]), 3)
        ma20_prev = round(float(ma20_series.iloc[-4]), 3)  # 3日前MA20，看斜率
        ma5 = round(float(ma5_series.iloc[-1]), 3)
        vol_ratio = round(float(df["volume"].iloc[-1] / df["volume"].rolling(5).mean().iloc[-1]), 2)

        # 3. 获取波动率(IV/QVIX/HV20) 与 PCR
        iv_status, iv_pct = get_iv_info(target.get("qvix"), df["close"])
        pcr = get_pcr_info(symbol)

        # 4. 连续精细打分 (0-100，>50偏多，<50偏空)
        score = 50.0
        reasons = []

        # 维度A：20日乖离率（每偏离1%加减6分，最高±24分）
        bias_ma20_pct = round((latest_close - ma20) / ma20 * 100, 2)
        ma20_score = max(-24.0, min(24.0, bias_ma20_pct * 6.0))
        score += ma20_score
        if latest_close >= ma20:
            reasons.append(f"站上20日线({ma20})，乖离+{bias_ma20_pct}%")
        else:
            reasons.append(f"跌破20日线({ma20})，乖离{bias_ma20_pct}%")

        # 维度B：5日乖离率（每偏离1%加减5分，最高±12分）
        bias_ma5_pct = round((latest_close - ma5) / ma5 * 100, 2)
        ma5_score = max(-12.0, min(12.0, bias_ma5_pct * 5.0))
        score += ma5_score
        if latest_close >= ma5:
            reasons.append(f"位于5日线({ma5})上方")
        else:
            reasons.append(f"受制于5日线({ma5})")

        # 维度C：20日均线斜率（向上+6，向下-6）
        if ma20 > ma20_prev:
            score += 6
            reasons.append("MA20趋势向上")
        elif ma20 < ma20_prev:
            score -= 6
            reasons.append("MA20趋势向下")

        # 量能提示
        if vol_ratio > 1.2:
            reasons.append(f"今日放量(量比{vol_ratio})")
        elif vol_ratio < 0.8:
            reasons.append(f"今日缩量(量比{vol_ratio})")

        # 维度D：PCR 情绪修正（逆向指标，线性微调）
        if pcr is not None:
            if pcr > 1.2:
                score += 8
                reasons.append(f"PCR升至{pcr}(情绪偏恐慌，留意反抽)")
            elif pcr < 0.6:
                score -= 8
                reasons.append(f"PCR降至{pcr}(情绪偏亢奋，留意回调)")
            else:
                reasons.append(f"PCR为{pcr}(多空情绪中性)")

        bull_prob = int(round(max(15, min(85, score))))
        bear_prob = 100 - bull_prob

        # 5. 结合“方向 + 波动率”给出期权策略与明日观察锚点
        is_high_iv = (iv_pct is not None and iv_pct >= 70) or ("高波" in iv_status)
        if bull_prob >= 60:
            bias = "偏多"
            strategy = "牛市认购价差（防高波回落）" if is_high_iv else "关注认购期权 / 牛市认购价差"
            anchor_tip = f"明日9:45若仍在{ma20}上方，偏多信号有效；若跌破{ma20}则放弃操作。"
        elif bear_prob >= 60:
            bias = "偏空"
            strategy = "熊市认沽价差（防高波回落）" if is_high_iv else "关注认沽期权 / 熊市认沽价差"
            anchor_tip = f"明日9:45若仍在{ma20}下方，偏空信号有效；若站上{ma20}则放弃操作。"
        else:
            bias = "震荡"
            strategy = "卖方宽跨式收租（注意控仓）" if is_high_iv else "观望为主，等待方向突破"
            anchor_tip = f"当前方向不明，建议观望，等待有效突破{ma20}后再关注。"

        return {
            "symbol": symbol,
            "name": name,
            "latest_price": latest_close,
            "ma5": ma5,
            "ma20": ma20,
            "bias_pct_ma20": bias_ma20_pct,
            "vol_ratio": vol_ratio,
            "bias": bias,
            "bull_prob": bull_prob,
            "bear_prob": bear_prob,
            "iv_status": iv_status,
            "pcr": pcr,
            "strategy": strategy,
            "anchor_tip": anchor_tip,
            "reasons": reasons,
            "risk_tip": "期权有时间损耗(Theta)和波动率回落风险，新手避免临期深度虚值合约。"
        }
    except Exception as e:
        return {
            "symbol": symbol,
            "name": name,
            "error": str(e)
        }


def update_history(bj_date, results):
    """自动维护 history.json 复盘台账，并回溯校验历史信号胜率"""
    history = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []

    price_now = {r["symbol"]: r["latest_price"] for r in results if "latest_price" in r}

    # 如果今天还没记录过，则追加今天的结果
    existing_dates = {item.get("date") for item in history}
    if bj_date not in existing_dates:
        entry = {
            "date": bj_date,
            "records": [
                {
                    "symbol": r["symbol"],
                    "name": r["name"],
                    "price": r["latest_price"],
                    "bias": r["bias"],
                    "bull_prob": r["bull_prob"],
                    "pcr": r.get("pcr"),
                    "iv_status": r.get("iv_status"),
                    "result_return_pct": None,
                    "is_hit": None,
                }
                for r in results if "latest_price" in r
            ],
        }
        history.append(entry)

    # 回溯校验：满 3 条交易日记录后，自动用今日最新价评估前第 3 天的信号准确率
    if len(history) >= 4:
        target_entry = history[-4]
        for rec in target_entry.get("records", []):
            sym = rec["symbol"]
            if rec.get("is_hit") is None and sym in price_now and rec["price"] > 0:
                ret_pct = round((price_now[sym] - rec["price"]) / rec["price"] * 100, 2)
                rec["result_return_pct"] = ret_pct
                if rec["bias"] == "偏多":
                    rec["is_hit"] = ret_pct > 0
                elif rec["bias"] == "偏空":
                    rec["is_hit"] = ret_pct < 0
                else:
                    rec["is_hit"] = abs(ret_pct) < 1.5

    # 只保留最近 60 个交易日记录
    history = history[-60:]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"history.json updated! total days={len(history)}")


def main():
    now_bj = datetime.now(timezone(timedelta(hours=8)))
    bj_time = now_bj.strftime("%Y-%m-%d %H:%M:%S")
    bj_date = now_bj.strftime("%Y-%m-%d")

    rt_price_map = get_realtime_prices()
    results = [analyze_etf(t, rt_price_map) for t in TARGETS]

    output = {
        "updated_at": f"{bj_time} (北京时间)",
        "signals": results
    }
    with open("signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("signals.json generated successfully!")

    update_history(bj_date, results)


if __name__ == "__main__":
    main()
