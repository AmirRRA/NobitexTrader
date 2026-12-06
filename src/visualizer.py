import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def visualize_features(df: pd.DataFrame, main_chart_cols: list = None, subplot_cols: list = None, num_subplot_rows: int = 1):
    """
    Visualizes candlestick data along with features like pivots and divergences.
    """
    if main_chart_cols is None:
        main_chart_cols = ['open', 'high', 'low', 'close']
    
    num_rows = 1 + num_subplot_rows
    row_heights = [0.7] + [0.3] * num_subplot_rows
    
    fig = make_subplots(
        rows=num_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=row_heights
    )

    # 1. Candlestick Chart
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['open'],
        high=df['high'],
        low=df['low'],
        close=df['close'],
        name='Candlestick'
    ), row=1, col=1)

    # 2. Pivots on Price Chart
    high_pivots = df[df['is_pivot_high']]
    low_pivots = df[df['is_pivot_low']]
    
    fig.add_trace(go.Scatter(
        x=high_pivots.index,
        y=high_pivots['pivot_high_val'],
        mode='markers',
        marker=dict(symbol='triangle-down', color='red', size=10),
        name='High Pivots'
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=low_pivots.index,
        y=low_pivots['pivot_low_val'],
        mode='markers',
        marker=dict(symbol='triangle-up', color='lime', size=10),
        name='Low Pivots'
    ), row=1, col=1)
    
    # 3. Subplots
    if subplot_cols:
        for i, col_name in enumerate(subplot_cols):
            row_num = i + 2
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df[col_name],
                mode='lines',
                name=col_name
            ), row=row_num, col=1)
            
            # Draw RSI Pivots if the subplot is for RSI
            if 'rsi' in col_name.lower():
                rsi_high_pivots = df[df['is_pivot_rsi_high']]
                rsi_low_pivots = df[df['is_pivot_rsi_low']]

                fig.add_trace(go.Scatter(
                    x=rsi_high_pivots.index,
                    y=rsi_high_pivots['pivot_rsi_high_val'] + 3,
                    mode='markers',
                    marker=dict(symbol='triangle-down', color='red', size=8),
                    name='RSI High Pivots'
                ), row=row_num, col=1)

                fig.add_trace(go.Scatter(
                    x=rsi_low_pivots.index,
                    y=rsi_low_pivots['pivot_rsi_low_val'] - 3,
                    mode='markers',
                    marker=dict(symbol='triangle-up', color='lime', size=8),
                    name='RSI Low Pivots'
                ), row=row_num, col=1)


    # 4. Divergence Lines
    divergence_map = {
        'total_reg_bullish_divs': {'color': 'lime', 'style': 'solid', 'pivots': ['pivot_low_val', 'prev_pivot_low_val'], 'idx_pivots': ['index', 'prev_pivot_low_idx'], 'rsi_pivots': ['pivot_rsi_low_val', 'prev_pivot_rsi_low_val']},
        'total_hidden_bullish_divs': {'color': 'lime', 'style': 'dash', 'pivots': ['pivot_low_val', 'prev_pivot_low_val'], 'idx_pivots': ['index', 'prev_pivot_low_idx'], 'rsi_pivots': ['pivot_rsi_low_val', 'prev_pivot_rsi_low_val']},
        'total_reg_bearish_divs': {'color': 'red', 'style': 'solid', 'pivots': ['pivot_high_val', 'prev_pivot_high_val'], 'idx_pivots': ['index', 'prev_pivot_high_idx'], 'rsi_pivots': ['pivot_rsi_high_val', 'prev_pivot_rsi_high_val']},
        'total_hidden_bearish_divs': {'color': 'red', 'style': 'dash', 'pivots': ['pivot_high_val', 'prev_pivot_high_val'], 'idx_pivots': ['index', 'prev_pivot_high_idx'], 'rsi_pivots': ['pivot_rsi_high_val', 'prev_pivot_rsi_high_val']}
    }

    for div_type, config in divergence_map.items():
        div_points = df[df[div_type] > 0]
        for idx, row in div_points.iterrows():
            
            x_start = row[config['idx_pivots'][1]] 
            x_end = idx                            
            
            if pd.isna(x_start):
                continue
                
            # Price chart line
            fig.add_shape(type="line",
                x0=x_start, y0=row[config['pivots'][1]],
                x1=x_end, y1=row[config['pivots'][0]],
                line=dict(color=config['color'], width=2, dash=config['style']),
                row=1, col=1
            )
            # RSI chart line
            fig.add_shape(type="line",
                x0=x_start, y0=row[config['rsi_pivots'][1]],
                x1=x_end, y1=row[config['rsi_pivots'][0]],
                line=dict(color=config['color'], width=2, dash=config['style']),
                row=2, col=1
            )

    fig.update_layout(
        title_text='Price and RSI with Divergences',
        height=900, 
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        legend_title_text='Legend'
    )

    fig.show()

def draw_on_chart(df, subplot_cols, num_subplot_rows):
    visualize_features(df, subplot_cols=subplot_cols, num_subplot_rows=num_subplot_rows)
