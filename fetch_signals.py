import json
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

def get_iv_info(qvix_type, df_close):
    """获取波动率信息：优先抓QVIX波指，失败则用20日历史波动率HV20兜底"""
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
            # 关键修复：先转数字并过滤掉 NaN 空值，再取最新有效值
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

    # 兜底：使用新浪日线计算20日年化历史波动率 HV20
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
        # 1. 获取该 ETF 对应的期权到期月份列表
        months_info = ak.option_sse_list_sina(symbol=symbol)
        if months_info is None:
            print(f"[PCR] {symbol}: months_info is None")
            return None

        if isinstance(months_info, pd.DataFrame):
            if months_info.empty:
                print(f"[PCR] {symbol}: months_info DataFrame is empty")
                return None
            first_month = str(months_info.iloc[0, 0]).replace("-", "").strip()[:6]
        elif isinstance(months_info, list) and len(months_info) > 0:
            first_month = str(months_info[0]).replace("-", "").strip()[:6]
        else:
            print(f"[PCR] {symbol}: unknown months_info type={type(months_info)}")
            return None

        # 2. 获取该月份的认购(C)和认沽(P)合约代码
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
            print(f"[PCR] {symbol}({first_month}): call_list={len(call_list)}, put_list={len(put_list)}, call_cols={list(call_codes.columns) if isinstance(call_codes, pd.DataFrame) else type(call_codes)}")
            return None

        # 3. 汇总前20个活跃合约成交量（兼容任意列名）
def extract_vol(code, debug=False):
            try:
                spot = ak.option_sse_spot_price_sina(symbol=code)
                if debug:
                    print(f"[DEBUG] code={code}, type={type(spot)}, sample={spot.head(3).to_dict() if isinstance(spot, pd.DataFrame) else spot}")
                if isinstance(spot, pd.DataFrame) and not spot.empty:
                    k_col = spot.columns[0]
                    v_col = spot.columns[1]
                    row = spot[spot[k_col].astype(str).str.contains("成交量|volume", case=False, na=False)]
                    if not row.empty:
                        return float(row[v_col].iloc[0])
            except Exception as e:
                if debug:
                    print(f"[DEBUG] code={code} ERROR: {e}")
            return 0.0

        call_vol = sum(extract_vol(c, debug=(i == 0)) for i, c in enumerate(call_list[:20]))
        put_vol = sum(extract_vol(c) for c in put_list[:20])

        print(f"[PCR] {symbol}({first_month}): call_vol={call_vol}, put_vol={put_vol}")
        if call_vol > 0:
            return round(put_vol / call_vol, 2)
    except Exception as e:
        print(f"[PCR] fetch failed for {symbol}: {e}")
    return None

def analyze_etf(target):
    symbol = target["symbol"]
    name = target["name"]
    try:
        # 1. 抓取日线行情（新浪财经接口）
        sina_symbol = f"sh{symbol}"
        df = ak.fund_etf_hist_sina(symbol=sina_symbol)
        df = df.tail(60).copy()
        df["close"] = pd.to_numeric(df["close"])
        df["volume"] = pd.to_numeric(df["volume"])

        latest_close = round(float(df["close"].iloc[-1]), 3)
        ma20 = round(float(df["close"].rolling(20).mean().iloc[-1]), 3)
        ma5 = round(float(df["close"].rolling(5).mean().iloc[-1]), 3)
        vol_ratio = round(float(df["volume"].iloc[-1] / df["volume"].rolling(5).mean().iloc[-1]), 2)

        # 2. 获取波动率(IV/QVIX/HV20) 与 PCR
        iv_status, iv_pct = get_iv_info(target.get("qvix"), df["close"])
        pcr = get_pcr_info(symbol)

        # 3. 多维综合打分 (0-100，>50偏多，<50偏空)
        score = 50
        reasons = []

        if latest_close > ma20:
            score += 20
            reasons.append(f"站上20日均线({ma20})")
        else:
            score -= 20
            reasons.append(f"跌破20日均线({ma20})")

        if latest_close > ma5:
            score += 10
            reasons.append(f"位于5日线({ma5})上方")
        else:
            score -= 10
            reasons.append(f"受制于5日线({ma5})")

        if vol_ratio > 1.2:
            reasons.append(f"今日放量(量比{vol_ratio})")
        elif vol_ratio < 0.8:
            reasons.append(f"今日缩量(量比{vol_ratio})")

        # 加入 PCR 情绪修正（逆向指标）
        if pcr is not None:
            if pcr > 1.2:
                score += 10
                reasons.append(f"PCR升至{pcr}(情绪偏恐慌，留意反抽)")
            elif pcr < 0.6:
                score -= 10
                reasons.append(f"PCR降至{pcr}(情绪偏亢奋，留意回调)")
            else:
                reasons.append(f"PCR为{pcr}(多空情绪中性)")

        bull_prob = max(20, min(80, score))
        bear_prob = 100 - bull_prob

        # 4. 结合“方向 + 波动率”给出期权策略建议
        is_high_iv = (iv_pct is not None and iv_pct >= 70) or ("高波" in iv_status)
        if bull_prob >= 65:
            bias = "偏多"
            strategy = "牛市认购价差（防高波回落）" if is_high_iv else "关注认购期权 / 牛市认购价差"
        elif bear_prob >= 65:
            bias = "偏空"
            strategy = "熊市认沽价差（防高波回落）" if is_high_iv else "关注认沽期权 / 熊市认沽价差"
        else:
            bias = "震荡"
            strategy = "卖方宽跨式收租（注意控仓）" if is_high_iv else "观望为主，等待方向突破"

        return {
            "symbol": symbol,
            "name": name,
            "latest_price": latest_close,
            "ma5": ma5,
            "ma20": ma20,
            "vol_ratio": vol_ratio,
            "bias": bias,
            "bull_prob": bull_prob,
            "bear_prob": bear_prob,
            "iv_status": iv_status,
            "pcr": pcr,
            "strategy": strategy,
            "reasons": reasons,
            "risk_tip": "期权有时间损耗(Theta)和波动率回落风险，新手避免临期深度虚值合约。"
        }
    except Exception as e:
        return {
            "symbol": symbol,
            "name": name,
            "error": str(e)
        }

def main():
    # 使用北京时间 (UTC+8)
    bj_time = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    results = [analyze_etf(t) for t in TARGETS]
    output = {
        "updated_at": f"{bj_time} (北京时间)",
        "signals": results
    }
    with open("signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("signals.json generated successfully!")

if __name__ == "__main__":
    main()
