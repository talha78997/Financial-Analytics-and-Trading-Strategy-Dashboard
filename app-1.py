import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import date, timedelta

st.set_page_config(page_title='Trading Strategy Lab', layout='wide')
st.title('Financial Analytics & Trading Strategy Lab')
st.caption('Yahoo Finance | Moving average crossover | Educational simulation')

@st.cache_data(ttl=900)
def fetch(ticker, start, end):
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=['Open','High','Low','Close']).sort_index()

def backtest(raw, start, end, short, long, capital, fee):
    d = raw.copy()
    d['Fast'] = d.Close.rolling(short).mean()
    d['Slow'] = d.Close.rolling(long).mean()
    diff = d.Fast-d.Slow
    d['Buy'] = (diff > 0) & (diff.shift(1) <= 0)
    d['Sell'] = (diff < 0) & (diff.shift(1) >= 0)
    d = d.loc[str(start):str(end)].copy()
    cash, qty, pending, entry = capital, 0., None, None
    equity, trades, fills = [], [], []
    for t,r in d.iterrows():
        p = float(r.Open)
        if pending == 'Buy' and qty == 0 and p > 0:
            qty = cash/(p*(1+fee)); entry=(t,p,cash); cash=0.
            fills.append((t,'Buy',p))
        elif pending == 'Sell' and qty > 0:
            cash = qty*p*(1-fee)
            trades.append({'Buy date':entry[0], 'Buy price':entry[1], 'Sell date':t,'Sell price':p,'Quantity':qty,'Net P/L':cash-entry[2],'Return (%)':100*(cash/entry[2]-1)})
            fills.append((t,'Sell',p)); qty=0.
        equity.append(cash+qty*float(r.Close))
        pending = 'Buy' if r.Buy and qty==0 else 'Sell' if r.Sell and qty>0 else None
    d['Portfolio']=equity
    d['Benchmark']=capital*d.Close/(float(d.Open.iloc[0])*(1+fee))
    d['Drawdown']=100*(d.Portfolio/np.maximum(d.Portfolio.cummax(),capital)-1)
    d['Daily return']=d.Portfolio.pct_change(); d.iloc[0,d.columns.get_loc('Daily return')]=d.Portfolio.iloc[0]/capital-1
    return d,pd.DataFrame(trades,columns=['Buy date','Buy price','Sell date','Sell price','Quantity','Net P/L','Return (%)']),fills

def metrics(d,tr,capital,annual):
    r=d['Daily return']; sd=r.std()
    return {'Return (%)':100*(d.Portfolio.iloc[-1]/capital-1),'Max drawdown (%)':d.Drawdown.min(),'Win rate (%)':100*(tr['Net P/L']>0).mean() if len(tr) else np.nan,'Sharpe':np.sqrt(annual)*r.mean()/sd if pd.notna(sd) and sd>0 else np.nan}

with st.sidebar:
    ticker=st.selectbox('Asset',['AAPL','MSFT','TSLA','NVDA','AMZN','GOOGL','BTC-USD','GC=F','^GSPC','Custom'])
    if ticker=='Custom': ticker=st.text_input('Yahoo ticker','AAPL').strip().upper()
    start=st.date_input('Start date',date.today()-timedelta(days=730))
    end=st.date_input('End date',date.today())
    capital=st.number_input('Initial capital (USD)',min_value=100.,value=10000.,step=100.)
    short=st.number_input('Fast SMA',2,199,20)
    long=st.number_input('Slow SMA',3,250,50)
    fee=st.number_input('Transaction cost per side (%)',0.,5.,0.1,0.05)/100
    annual=st.selectbox('Trading periods per year',[252,365],index=1 if ticker=='BTC-USD' else 0)
    if st.button('Refresh data'): fetch.clear()
if start>=end or short>=long or not ticker:
    st.error('Choose valid dates, ticker and fast SMA smaller than slow SMA.'); st.stop()
try:
    raw=fetch(ticker,start-timedelta(days=550),end+timedelta(days=1))
except Exception as e:
    st.error(f'Yahoo Finance request failed: {e}'); st.stop()
if raw.empty or raw.loc[str(start):str(end)].empty:
    st.warning('No data for the selected asset and dates.'); st.stop()
d,tr,fills=backtest(raw,start,end,short,long,capital,fee)
if len(d)<2: st.warning('Select a longer period.'); st.stop()
m=metrics(d,tr,capital,annual)
last=d.iloc[-1]; signal='Buy' if last.Buy else 'Sell' if last.Sell else 'Hold / wait'
trend='Unavailable' if pd.isna(last.Slow) else 'Bullish' if last.Fast>last.Slow else 'Bearish' if last.Fast<last.Slow else 'Neutral'
for c,(label,value) in zip(st.columns(7), [('Latest close',f'{last.Close:,.2f}'),('Daily change',f'{100*(last.Close/d.Close.iloc[-2]-1):.2f}%'),('High',f'{d.High.max():,.2f}'),('Low',f'{d.Low.min():,.2f}'),('Volume',f'{last.Volume:,.0f}'),('Signal',signal),('Trend',trend)]): c.metric(label,value)
market,performance,history,opt=st.tabs(['Market overview','Strategy performance','Trade history','Optimization'])
with market:
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.78,.22],vertical_spacing=.04)
    fig.add_trace(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,name='OHLC',increasing_line_color='green',decreasing_line_color='red'),row=1,col=1)
    for col,name in [('Fast',f'SMA {short}'),('Slow',f'SMA {long}')]: fig.add_trace(go.Scatter(x=d.index,y=d[col],name=name),row=1,col=1)
    for side,color,symbol in [('Buy','green','triangle-up'),('Sell','red','triangle-down')]:
        points=d[d[side]]; fig.add_trace(go.Scatter(x=points.index,y=points.Close,mode='markers',name=side+' signal',marker=dict(color=color,symbol=symbol,size=12)),row=1,col=1)
    fig.add_trace(go.Bar(x=d.index,y=d.Volume,name='Volume'),row=2,col=1)
    fig.update_layout(height=650,xaxis_rangeslider_visible=False)
    st.plotly_chart(fig,use_container_width=True)
    st.info('Buy when fast SMA crosses above slow SMA; sell when it crosses below. Signals use the close; simulated orders execute at the next open. No short selling.')
with performance:
    vals=[('Initial capital',f'${capital:,.2f}'),('Final value',f'${last.Portfolio:,.2f}'),('Net P/L',f'${last.Portfolio-capital:,.2f}'),('Return',f'{m["Return (%)"]:.2f}%'),('Buy & hold',f'{100*(last.Benchmark/capital-1):.2f}%')]
    for c,(k,v) in zip(st.columns(5),vals): c.metric(k,v)
    wins=int((tr['Net P/L']>0).sum()); losses=int((tr['Net P/L']<0).sum())
    for c,(k,v) in zip(st.columns(5),[('Completed trades',len(tr)),('Wins / losses',f'{wins} / {losses}'),('Win rate',f'{m["Win rate (%)"]:.2f}%'),('Max drawdown',f'{m["Max drawdown (%)"]:.2f}%'),('Sharpe',f'{m["Sharpe"]:.2f}')]): c.metric(k,v)
    st.plotly_chart(px.line(d,y=['Portfolio','Benchmark'],title='Strategy vs buy and hold'),use_container_width=True)
    st.plotly_chart(px.area(d,y='Drawdown',title='Portfolio drawdown (%)'),use_container_width=True)
    monthly=(1+d['Daily return']).resample('ME').prod()-1
    heat=pd.DataFrame({'Year':monthly.index.year,'Month':monthly.index.month,'Return':monthly.values*100}).pivot(index='Year',columns='Month',values='Return').reindex(columns=range(1,13))
    st.plotly_chart(px.imshow(heat,aspect='auto',color_continuous_scale='RdYlGn',color_continuous_midpoint=0,title='Monthly returns (%)'),use_container_width=True)
    st.plotly_chart(px.histogram(d,x='Daily return',title='Daily return distribution'),use_container_width=True)
    if len(tr):
        st.plotly_chart(px.bar(tr,x='Sell date',y='Net P/L',title='Completed trade profit/loss'),use_container_width=True)
        st.plotly_chart(px.pie(names=['Winning','Losing','Breakeven'],values=[wins,losses,len(tr)-wins-losses],hole=.5,title='Trade outcomes'),use_container_width=True)
with history:
    st.dataframe(tr,use_container_width=True)
    st.download_button('Download trade history',tr.to_csv(index=False),'trades.csv','text/csv')
    st.dataframe(pd.DataFrame(fills,columns=['Execution date','Side','Price']),use_container_width=True)
with opt:
    st.caption('Chronological 70/30 split. Rank candidates on training data only; evaluate the winner on unseen test dates, starting in cash.')
    if len(d)>=20:
        split=int(len(d)*.7); train_end=d.index[split-1].date(); test_start=d.index[split].date()
        rows=[]
        for a,b in [(5,20),(10,30),(20,50),(50,100),(50,200)]:
            x,y,_=backtest(raw,start,train_end,a,b,capital,fee)
            rows.append({'Fast':a,'Slow':b,**metrics(x,y,capital,annual)})
        table=pd.DataFrame(rows).sort_values('Return (%)',ascending=False)
        st.dataframe(table,use_container_width=True)
        best=table.iloc[0]; x,y,_=backtest(raw,test_start,end,int(best.Fast),int(best.Slow),capital,fee)
        st.subheader(f'Out-of-sample result: SMA {int(best.Fast)}/{int(best.Slow)}')
        st.dataframe(pd.DataFrame([metrics(x,y,capital,annual)]),use_container_width=True)
        st.plotly_chart(px.line(x,y=['Portfolio','Benchmark'],title='Unseen test period'),use_container_width=True)
    else: st.warning('Select at least 20 observations for optimization.')
st.caption('Assumptions: adjusted OHLC prices, fractional units, zero interest on cash, zero risk-free rate, no slippage beyond stated fees. Open positions are marked to market; benchmark includes entry fee but no hypothetical exit fee. Index and futures are illustrative price proxies, not executable contracts. Historical results do not guarantee future returns.')
