from numpy import abs as ab
from numpy import greater_equal, less_equal, nan
from pandas import DataFrame, Series, concat, to_numeric
from pandas_ta import rsi
from scipy.signal import argrelextrema


def calculate_rsi_features(
    df: DataFrame, column: str = "close", period: int = 14
) -> DataFrame:
    """
    Relative Strength Index
    """
    df = df.copy()

    df["rsi_14"] = rsi(df[column], length=period)
    df["rsi_14"] = df["rsi_14"].fillna(100)

    df["rsi_lag_1"] = df["rsi_14"].shift(1)
    df["rsi_lag_4"] = df["rsi_14"].shift(4)
    df["rsi_lag_12"] = df["rsi_14"].shift(12)

    df["rsi_slope_4"] = df["rsi_14"].diff(4)
    df["rsi_slope_12"] = df["rsi_14"].diff(12)

    df["rsi_curvature"] = df["rsi_14"].diff().diff()

    rsi_mean_24 = df["rsi_14"].rolling(window=24).mean()
    rsi_std_24 = df["rsi_14"].rolling(window=24).std()
    df["rsi_zscore_24"] = (df["rsi_14"] - rsi_mean_24) / rsi_std_24

    return df


def calculate_ema_features(df: DataFrame, column: str = "close") -> DataFrame:
    """
    Exponential Moving Average
    """
    df = df.copy()

    df["ema_9"] = df[column].ewm(span=9, adjust=False).mean()
    df["ema_21"] = df[column].ewm(span=21, adjust=False).mean()
    df["ema_50"] = df[column].ewm(span=50, adjust=False).mean()
    df["ema_200"] = df[column].ewm(span=200, adjust=False).mean()

    df["ema_9_minus_21"] = df["ema_9"] - df["ema_21"]
    df["distance_price_to_ema50"] = df[column] - df["ema_50"]

    return df


def calculate_atr_features(
    df: DataFrame, period: int = 14, zscore_period: int = 24
) -> DataFrame:
    """
    Calculating basic ATR and its associated layer 4 features
    """
    df = df.copy()

    high_low = df["high"] - df["low"]
    high_close = ab(df["high"] - df["close"].shift(1))
    low_close = ab(df["low"] - df["close"].shift(1))

    tr = concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = tr.ewm(alpha=1 / period, adjust=False).mean()

    df["atr_ratio"] = df["atr_14"] / df["close"]

    atr_mean = df["atr_14"].rolling(window=zscore_period).mean()
    atr_std = df["atr_14"].rolling(window=zscore_period).std()
    df["atr_zscore"] = (df["atr_14"] - atr_mean) / atr_std

    return df


def calculate_pivot_features(df: DataFrame, high_col: str, low_col: str, rsi_col: str, lookback: int, order: int) -> DataFrame:
    """
    Calculates price and RSI pivots and stores information about the previous pivot
    for divergence analysis.

    Args:
        df (pd.DataFrame): DataFrame with price and RSI data.
        high_col (str): Name of the high price column.
        low_col (str): Name of the low price column.
        rsi_col (str): Name of the RSI column.
        lookback (int): The lookback period for feature calculation (used for shifting).
        order (int): The number of points on each side to define a pivot.

    Returns:
        pd.DataFrame: DataFrame with new pivot features.
    """
    df = df.copy()
    n = len(df)

    # --- 1. Find Pivot Indices using Scipy ---
    highs_idx = argrelextrema(df[high_col].values, greater_equal, order=order)[0]
    lows_idx = argrelextrema(df[low_col].values, less_equal, order=order)[0]

    # A pivot at bar p is confirmed only at bar p + order; drop pivots not yet confirmed
    highs_idx = highs_idx[highs_idx + order < n]
    lows_idx = lows_idx[lows_idx + order < n]

    # Place each pivot on the bar where it becomes known
    high_pivots = df.index[highs_idx + order]
    low_pivots = df.index[lows_idx + order]

    # --- 2. Initialize Pivot Columns ---
    pivot_cols = {
        'is_pivot_high': (False, bool), 'pivot_high_val': (nan, float),
        'is_pivot_low': (False, bool), 'pivot_low_val': (nan, float),
        'is_pivot_rsi_high': (False, bool), 'pivot_rsi_high_val': (nan, float),
        'is_pivot_rsi_low': (False, bool), 'pivot_rsi_low_val': (nan, float),
    }
    for col, (default_val, dtype) in pivot_cols.items():
        df[col] = Series(default_val, index=df.index, dtype=dtype)

    # --- 3. Populate Pivot Information at Pivot Locations ---
    df.loc[high_pivots, 'is_pivot_high'] = True
    df.loc[high_pivots, 'pivot_high_val'] = df[high_col].values[highs_idx]
    df.loc[low_pivots, 'is_pivot_low'] = True
    df.loc[low_pivots, 'pivot_low_val'] = df[low_col].values[lows_idx]

    # For RSI pivots, we check the same locations as price pivots
    df.loc[high_pivots, 'is_pivot_rsi_high'] = True
    df.loc[high_pivots, 'pivot_rsi_high_val'] = df[rsi_col].values[highs_idx]
    df.loc[low_pivots, 'is_pivot_rsi_low'] = True
    df.loc[low_pivots, 'pivot_rsi_low_val'] = df[rsi_col].values[lows_idx]

    # --- 4. Calculate Previous Pivot Information (NEW SECTION) ---
    # This section is crucial for divergence calculation
    
    # Process Low Pivots
    low_pivot_data = df[df['is_pivot_low']][['pivot_low_val', 'pivot_rsi_low_val']].copy()
    low_pivot_data['prev_pivot_low_idx'] = low_pivot_data.index.to_series().shift(1)
    low_pivot_data['prev_pivot_low_val'] = low_pivot_data['pivot_low_val'].shift(1)
    low_pivot_data['prev_pivot_rsi_low_val'] = low_pivot_data['pivot_rsi_low_val'].shift(1)
    
    # Process High Pivots
    high_pivot_data = df[df['is_pivot_high']][['pivot_high_val', 'pivot_rsi_high_val']].copy()
    high_pivot_data['prev_pivot_high_idx'] = high_pivot_data.index.to_series().shift(1)
    high_pivot_data['prev_pivot_high_val'] = high_pivot_data['pivot_high_val'].shift(1)
    high_pivot_data['prev_pivot_rsi_high_val'] = high_pivot_data['pivot_rsi_high_val'].shift(1)

    # Merge the 'previous pivot' data back into the main DataFrame
    cols_to_join_low = ['prev_pivot_low_idx', 'prev_pivot_low_val', 'prev_pivot_rsi_low_val']
    cols_to_join_high = ['prev_pivot_high_idx', 'prev_pivot_high_val', 'prev_pivot_rsi_high_val']

    df = df.join(low_pivot_data[cols_to_join_low])
    df = df.join(high_pivot_data[cols_to_join_high])
    
    # Cast index columns to appropriate types to avoid issues
    df['prev_pivot_low_idx'] = to_numeric(df['prev_pivot_low_idx'], errors='coerce').astype('Int64')
    df['prev_pivot_high_idx'] = to_numeric(df['prev_pivot_high_idx'], errors='coerce').astype('Int64')

    return df


def calculate_multi_divergence_features(df, price_col='close', rsi_col='rsi_14', max_lookback_pivots=5):
    """
    Checking the regular and hidden divergences of each pivot with the past N pivots and creating separate columns for each.
    """
    df = df.copy()
    
    # Create empty columns for each Lag (regular and hidden)
    for i in range(1, max_lookback_pivots + 1):
        df[f'reg_bullish_div_lag_{i}'] = False
        df[f'hidden_bullish_div_lag_{i}'] = False
        df[f'reg_bearish_div_lag_{i}'] = False
        df[f'hidden_bearish_div_lag_{i}'] = False
        
    # Cumulative columns (total number of divergences of a pivot)
    df['total_reg_bullish_divs'] = 0
    df['total_hidden_bullish_divs'] = 0
    df['total_reg_bearish_divs'] = 0
    df['total_hidden_bearish_divs'] = 0

    pivot_lows_idx = []
    pivot_highs_idx = []

    for i in range(len(df)):
        # --- Checking divergences at bottoms (Bullish) ---
        if df['is_pivot_low'].iloc[i]:
            current_price = df[price_col].iloc[i]
            current_rsi = df[rsi_col].iloc[i]
            
            reg_bullish_count = 0
            hidden_bullish_count = 0
            
            # Fetch N past pivot lows (from newest to oldest)
            recent_lows = pivot_lows_idx[-max_lookback_pivots:]
            recent_lows.reverse()
            
            for lag_index, past_idx in enumerate(recent_lows):
                lag_num = lag_index + 1 
                past_price = df[price_col].iloc[past_idx]
                past_rsi = df[rsi_col].iloc[past_idx]
                
                # Typical bullish divergence: lower price, higher RSI
                if current_price < past_price and current_rsi > past_rsi:
                    df.at[df.index[i], f'reg_bullish_div_lag_{lag_num}'] = True
                    reg_bullish_count += 1
                    
                # Bullish Hidden Divergence: Higher Price, Lower RSI
                elif current_price > past_price and current_rsi < past_rsi:
                    df.at[df.index[i], f'hidden_bullish_div_lag_{lag_num}'] = True
                    hidden_bullish_count += 1
            
            df.at[df.index[i], 'total_reg_bullish_divs'] = reg_bullish_count
            df.at[df.index[i], 'total_hidden_bullish_divs'] = hidden_bullish_count
            pivot_lows_idx.append(i)

        # Fetch N past pivot tops (from newest to oldest)
        if df['is_pivot_high'].iloc[i]:
            current_price = df[price_col].iloc[i]
            current_rsi = df[rsi_col].iloc[i]
            
            reg_bearish_count = 0
            hidden_bearish_count = 0
            
            # Fetch N past pivot tops (from newest to oldest)
            recent_highs = pivot_highs_idx[-max_lookback_pivots:]
            recent_highs.reverse()
            
            for lag_index, past_idx in enumerate(recent_highs):
                lag_num = lag_index + 1
                past_price = df[price_col].iloc[past_idx]
                past_rsi = df[rsi_col].iloc[past_idx]
                
                # Typical bearish divergence: higher price, lower RSI
                if current_price > past_price and current_rsi < past_rsi:
                    df.at[df.index[i], f'reg_bearish_div_lag_{lag_num}'] = True
                    reg_bearish_count += 1
                    
                # Hidden bearish divergence: lower price, higher RSI
                elif current_price < past_price and current_rsi > past_rsi:
                    df.at[df.index[i], f'hidden_bearish_div_lag_{lag_num}'] = True
                    hidden_bearish_count += 1
            
            df.at[df.index[i], 'total_reg_bearish_divs'] = reg_bearish_count
            df.at[df.index[i], 'total_hidden_bearish_divs'] = hidden_bearish_count
            pivot_highs_idx.append(i)

    return df
