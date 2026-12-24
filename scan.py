import json
import datetime
import pandas as pd
import numpy as np
import yfinance as yf

# Clean NSE + BSE Large-Cap, F&O, Midcap & Smallcap stocks list (No forced solar watchlist)
SYMBOLS = [
    ("RELIANCE.NS", "NSE", "Energy"), ("TCS.NS", "NSE", "IT"), ("HDFCBANK.NS", "NSE", "Bank"),
    ("ICICIBANK.NS", "NSE", "Bank"), ("INFY.NS", "NSE", "IT"), ("SBIN.NS", "NSE", "Bank"),
    ("BHARTIARTL.NS", "NSE", "Telecom"), ("ITC.NS", "NSE", "FMCG"), ("LT.NS", "NSE", "Infra"),
    ("KOTAKBANK.NS", "NSE", "Bank"), ("AXISBANK.NS", "NSE", "Bank"), ("HINDUNILVR.NS", "NSE", "FMCG"),
    ("TATAMOTORS.NS", "NSE", "Auto"), ("MARUTI.NS", "NSE", "Auto"), ("SUNPHARMA.NS", "NSE", "Pharma"),
    ("M&M.NS", "NSE", "Auto"), ("NTPC.NS", "NSE", "Power"), ("POWERGRID.NS", "NSE", "Power"),
    ("TATASTEEL.NS", "NSE", "Metal"), ("JSWSTEEL.NS", "NSE", "Metal"), ("BEL.NS", "NSE", "Defence"),
    ("HAL.NS", "NSE", "Defence"), ("SJVN.NS", "NSE", "Power"), ("INDIGO.NS", "NSE", "Aviation"),
    ("DLF.NS", "NSE", "Realty"), ("DMART.NS", "NSE", "Retail"), ("TRENT.NS", "NSE", "Retail"),
    ("ADANIENT.NS", "NSE", "Infra"), ("ADANIPORTS.NS", "NSE", "Infra"), ("ONGC.NS", "NSE", "Energy"),
    ("COALINDIA.NS", "NSE", "Energy"), ("BAJFINANCE.NS", "NSE", "Finance"), ("BAJAJFINSV.NS", "NSE", "Finance"),
    ("HCLTECH.NS", "NSE", "IT"), ("WIPRO.NS", "NSE", "IT"), ("TECHM.NS", "NSE", "IT"),
    ("DRREDDY.NS", "NSE", "Pharma"), ("CIPLA.NS", "NSE", "Pharma"), ("DIVISLAB.NS", "NSE", "Pharma"),
    ("TITAN.NS", "NSE", "Consumer"), ("ASIANPAINT.NS", "NSE", "Consumer"), ("ULTRACEMCO.NS", "NSE", "Cement"),
    ("KEI.NS", "NSE", "CapGoods"), ("MUTHOOTFIN.NS", "NSE", "Finance"), ("DELHIVERY.NS", "NSE", "Logistics"),
    ("INDHOTEL.NS", "NSE", "Hotels"), ("MFSL.NS", "NSE", "Finance"), ("YESBANK.NS", "NSE", "Bank"),
    ("HFCL.NS", "NSE", "Telecom"), ("THERMAX.NS", "NSE", "CapGoods"), ("ATUL.NS", "NSE", "Chem"),
    ("BELRISE.NS", "NSE", "Auto"), ("ASKAUTOLTD.NS", "NSE", "Auto"), ("BALUFORGE.NS", "NSE", "Auto"),
    ("DEEPINDS.NS", "NSE", "Energy"), ("CARTRADE.NS", "NSE", "Tech"), ("NAZARA.NS", "NSE", "Gaming"),
    ("JUBLINGREA.NS", "NSE", "Chem"), ("HOMEFIRST.NS", "NSE", "Finance"), ("REGAAL.NS", "NSE", "Consumer"),
    ("500325.BO", "BSE", "Energy"), ("532540.BO", "BSE", "IT"), ("500180.BO", "BSE", "Bank")
]

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period-1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period-1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def main():
    results = []
    for sym, exch, sector in SYMBOLS:
        try:
            df = yf.download(sym, period="3mo", interval="1d", progress=False)
            if df is None or len(df) < 30:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            close = df["Close"].dropna()
            vol = df["Volume"].dropna()
            if len(close) < 25:
                continue

            sma20 = close.rolling(20).mean()
            std20 = close.rolling(20).std()
            bb_upper = sma20 + 2 * std20
            bb_lower = sma20 - 2 * std20
            bbw = ((bb_upper - bb_lower) / sma20) * 100

            rsi_series = calculate_rsi(close, 14)

            last_price = float(close.iloc[-1])
            prev_price = float(close.iloc[-2])
            pct_change = ((last_price - prev_price) / prev_price) * 100

            last_rsi = float(rsi_series.iloc[-1]) if not pd.isna(rsi_series.iloc[-1]) else 50.0
            last_bbw = float(bbw.iloc[-1]) if not pd.isna(bbw.iloc[-1]) else 10.0
            min_bbw_20 = float(bbw.tail(20).min())
            is_squeeze = last_bbw <= (min_bbw_20 * 1.15) or last_bbw < 6.5

            avg_vol = float(vol.tail(20).mean())
            last_vol = float(vol.iloc[-1])
            vol_ratio = (last_vol / avg_vol) if avg_vol > 0 else 1.0

            clean_symbol = sym.replace(".NS", "").replace(".BO", "")
            est_flow_cr = round((last_price * last_vol * (1 if pct_change >= 0 else -1)) / 1e7, 1)

            results.append({
                "symbol": clean_symbol,
                "exchange": exch,
                "sector": sector,
                "price": round(last_price, 2),
                "changePct": round(pct_change, 2),
                "rsi": round(last_rsi, 1),
                "bbw": round(last_bbw, 2),
                "bbUpper": round(float(bb_upper.iloc[-1]), 2),
                "bbMid": round(float(sma20.iloc[-1]), 2),
                "bbLower": round(float(bb_lower.iloc[-1]), 2),
                "squeeze": bool(is_squeeze),
                "volRatio": round(vol_ratio, 2),
                "flowCr": est_flow_cr,
                "status": "Long Build-up" if pct_change > 0.5 and vol_ratio >= 1.0 else (
                    "Short Build-up" if pct_change < -0.5 and vol_ratio >= 1.0 else (
                        "Short Covering" if pct_change > 0 else "Long Unwinding"
                    )
                )
            })
        except Exception:
            continue

    payload = {
        "updatedAt": datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "count": len(results),
        "stocks": sorted(results, key=lambda x: abs(x["flowCr"]), reverse=True)
    }

    with open("stocks_data.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved {len(results)} stocks to stocks_data.json")

if __name__ == "__main__":
    main()
