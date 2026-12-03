import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
st.set_page_config(page_title='MarketPredict',page_icon='📈',layout='wide')
st.title('MarketPredict')
st.caption('Historical analogs • block bootstrap • scenario analysis | Personal research')
@st.cache_data(ttl=3600)
def load(ticker):
    d=yf.download(ticker,period='max',auto_adjust=True,progress=False)
    if d.empty: raise ValueError('No data returned')
    return d['Close'].squeeze().dropna()
def simulate(p, days, n, block, analog, shock, seed=42):
    r=np.diff(np.log(np.asarray(p))); rng=np.random.default_rng(seed)
    starts=np.arange(60,len(r)-block+1)
    if len(starts)<30: raise ValueError('Insufficient history')
    def features(x): return np.array([x[-20:].sum(),x[-60:].sum(),x[-20:].std(),x[-60:].std()])
    f=np.array([features(r[i-60:i]) for i in starts]); scale=f.std(axis=0)+1e-9
    dist=np.mean(((f-features(r))/scale)**2,axis=1)
    w=np.exp(-np.minimum(dist,100)/2); w=w/w.sum(); w=analog*w+(1-analog)/len(w)
    paths=np.empty((n,days+1)); paths[:,0]=float(p.iloc[-1]); pos=0
    while pos<days:
        k=min(block,days-pos); ix=rng.choice(starts,n,p=w if pos==0 else None)
        increments=r[ix[:,None]+np.arange(k)]
        if pos==0: increments[:,0]+=np.log1p(shock)
        paths[:,pos+1:pos+k+1]=paths[:,pos,None]*np.exp(np.cumsum(increments,axis=1)); pos+=k
    return paths,starts,dist
with st.sidebar:
    ticker=st.text_input('Ticker','NVDA').strip().upper()
    days=st.selectbox('Trading-day horizon',[5,21,63,126,252,504,1260],index=4)
    n=st.select_slider('Simulation paths',[1000,5000,10000,25000],value=5000)
    block=st.slider('Historical block length',5,60,20)
    analog=st.slider('Initial historical similarity weight',0.,1.,0.7)
    shock=st.slider('Hypothetical immediate price shock (%)',-80,80,0)/100
    seed=st.number_input('Random seed',value=42,min_value=0)
    upload=st.file_uploader('Optional CSV (Date, Close)',type='csv')
try:
    if upload:
        d=pd.read_csv(upload); p=pd.Series(pd.to_numeric(d.Close).values,index=pd.to_datetime(d.Date)).sort_index().dropna(); p=p[~p.index.duplicated(keep='last')]
    else: p=load(ticker)
    if len(p)<150 or (p<=0).any(): raise ValueError('Need at least 150 positive daily closing prices')
    paths,starts,dist=simulate(p,days,n,block,analog,shock,int(seed)); q=np.percentile(paths,[5,25,50,75,95],axis=0); end=paths[:,-1]; last=float(p.iloc[-1]); target=st.number_input('Target price',min_value=0.,value=round(last*1.2,2))
    cols=st.columns(4)
    for c,label,value in zip(cols,['Latest adjusted close','Median terminal price','Probability of gain','Probability of touching target'],[f'${last:,.2f}',f'${q[2,-1]:,.2f}',f'{np.mean(end>last):.1%}',f'{np.mean(paths.max(axis=1)>=target):.1%}']): c.metric(label,value)
    fig=go.Figure(); x=np.arange(days+1)
    for lo,hi,color in [(0,4,'rgba(56,189,248,.12)'),(1,3,'rgba(56,189,248,.24)')]:
        fig.add_scatter(x=x,y=q[lo],line=dict(width=0),showlegend=False); fig.add_scatter(x=x,y=q[hi],fill='tonexty',fillcolor=color,line=dict(width=0),name='90% range' if lo==0 else '50% range')
    fig.add_scatter(x=x,y=q[2],name='Median',line=dict(color='#38bdf8',width=3)); fig.update_layout(template='plotly_dark',xaxis_title='Future trading days',yaxis_title='Adjusted price'); st.plotly_chart(fig,use_container_width=True)
    st.write(f'5th percentile: ${q[0,-1]:,.2f} | 95th percentile: ${q[4,-1]:,.2f} | Probability of terminal loss >20%: {np.mean(end<last*.8):.1%}')
    st.subheader('Historical price'); st.line_chart(p)
    st.subheader('Closest historical market patterns'); ids=np.argsort(dist)[:10]; st.dataframe(pd.DataFrame({'Analog date':[p.index[starts[i]].date() for i in ids],'Similarity distance':dist[ids],'Following block return':[float(p.iloc[starts[i]+block]/p.iloc[starts[i]]-1) for i in ids]}),hide_index=True)
    st.subheader('Walk-forward validation'); st.caption('Up to 20 non-overlapping historical forecasts; no future prices used for training. Scenario shock excluded.')
    if st.button('Run backtest'):
        h=min(days,252); rows=[]
        for cut in range(max(150,len(p)-20*h),len(p)-h,h):
            a,_,_=simulate(p.iloc[:cut],h,1000,block,analog,0,int(seed)); l,m,u=np.percentile(a[:,-1],[5,50,95]); actual=float(p.iloc[cut+h-1]); rows.append([p.index[cut-1],m,actual,l<=actual<=u,abs(m/actual-1)])
        if rows:
            b=pd.DataFrame(rows,columns=['Forecast date','Median','Actual','Inside 90% range','Absolute percentage error']); st.dataframe(b); st.write(f'Coverage: {b.iloc[:,3].mean():.1%} | Mean absolute percentage error: {b.iloc[:,4].mean():.1%}')
        else: st.warning('Not enough history for validation.')
    st.download_button('Export forecast percentiles',pd.DataFrame(q.T,columns=['P05','P25','P50','P75','P95']).to_csv(index_label='Trading day'),'forecast.csv')
    st.caption(f'Data through {p.index[-1].date()}. Adjusted historical prices may include dividend adjustments. Model assumes historical returns remain relevant; probabilities are conditional model estimates, not guarantees. No automatic earnings or macroeconomic event feed.')
except Exception as e: st.error(str(e)); st.info('Try another ticker or upload a daily price CSV.')
