import json
from datetime import datetime
import akshare as ak
import pandas as pd

# 监控的标的列表
TARGETS = [
    {"symbol": "510050", "name": "上证50ETF"},
    {"symbol": "510300", "name": "沪深300ETF"},
    {"symbol": "510500", "name": "中证500ETF"},
    {"symbol": "588000", "name": "科创50ETF"},
]

def analyze_etf(symbol, name):
    try:
        # 1. 抓取日线行情（改新浪财经接口）
        sina_symbol = f"sh{symbol}"
        df = ak.fund_etf_hist_sina(symbol=sina_symbol)
        df = df.tail(60).copy()
        df["close"] = pd.to_numeric(df["close"])
        df["volume"] = pd.to_numeric(df["volume"])

        latest_close = round(float(df["close"].iloc[-1]), 3)
        ma20 = round(float(df["close"].rolling(20).mean().iloc[-1]), 3)
        ma5 = round(float(df["close"].rolling(5).mean().iloc[-1]), 3)
        vol_ratio = round(float(df["volume"].iloc[-1] / df["volume"].rolling(5).mean().iloc[-1]), 2)

        # 2. 计算简单的趋势得分 (0-100)
        trend_score = 50
        reasons = []
        if latest_close > ma20:
            trend_score += 20
            reasons.append(f"站上20日均线({ma20})")
        else:
            trend_score -= 20
            reasons.append(f"跌破20日均线({ma20})")

        if latest_close > ma5:
            trend_score += 10
            reasons.append(f"位于5日线({ma5})上方")
        else:
            trend_score -= 10
            reasons.append(f"受制于5日线({ma5})")

        if vol_ratio > 1.2:
            reasons.append(f"今日放量(量比{vol_ratio})")
        elif vol_ratio < 0.8:
            reasons.append(f"今日缩量(量比{vol_ratio})")

        # 3. 根据得分映射为概率与策略建议
        bull_prob = max(20, min(80, trend_score))
        bear_prob = 100 - bull_prob

        if bull_prob >= 65:
            bias = "偏多"
            strategy = "关注认购期权 / 牛市认购价差"
        elif bear_prob >= 65:
            bias = "偏空"
            strategy = "关注认沽期权 / 熊市认沽价差"
        else:
            bias = "震荡"
            strategy = "观望为主，或考虑卖方宽跨式收租（注意控仓）"

        # 4. 构造输出字段（IV与PCR后续可扩展接期权链接口）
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
            "iv_status": "待接入实时IV分位",
            "pcr": None,
            "strategy": strategy,
            "reasons": reasons,
            "risk_tip": "期权有时间损耗(Theta)，新手避免临期深度虚值合约。"
        }
    except Exception as e:
        return {
            "symbol": symbol,
            "name": name,
            "error": str(e)
        }

def main():
    results = [analyze_etf(t["symbol"], t["name"]) for t in TARGETS]
    output = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "signals": results
    }
    with open("signals.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("signals.json generated successfully!")

if __name__ == "__main__":
    main()
