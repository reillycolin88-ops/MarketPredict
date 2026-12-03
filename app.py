import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
st.set_page_config(page_title='MarketPredict',page_icon='📈',layout='wide')
st.title('MarketPredict 2.1')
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
def projection_chart(q, title, ylabel, history=None, cost=None):
    fig=go.Figure()
    x=np.arange(q.shape[1])
    if history is not None:
        hx=np.arange(1-len(history),1)
        fig.add_scatter(x=hx,y=np.asarray(history),name='Historical adjusted close',line=dict(color='#a3a3a3',width=2),customdata=[str(d.date()) for d in history.index],hovertemplate='%{customdata}: $%{y:,.2f}<extra></extra>')
    for lo,hi,color,label in [(0,4,'rgba(56,189,248,.12)','90% range'),(1,3,'rgba(56,189,248,.24)','50% range')]:
        fig.add_scatter(x=x,y=q[lo],line=dict(width=0),showlegend=False,hoverinfo='skip')
        fig.add_scatter(x=x,y=q[hi],fill='tonexty',fillcolor=color,line=dict(width=0),name=label,hoverinfo='skip')
    for i,label,color in [(0,'5th percentile','#f87171'),(2,'Median','#38bdf8'),(4,'95th percentile','#4ade80')]:
        fig.add_scatter(x=x,y=q[i],name=label,line=dict(color=color,width=3 if i==2 else 1.5,dash='solid' if i==2 else 'dash'))
    fig.add_vline(x=0,line_dash='dot',line_color='white',annotation_text='Forecast begins')
    if cost is not None: fig.add_hline(y=cost,line_dash='dot',line_color='#fbbf24',annotation_text='Original investment')
    fig.update_layout(title=title,template='plotly_dark',xaxis_title='Trading days relative to latest close (0)',yaxis_title=ylabel,yaxis_tickprefix='$',hovermode='x unified',legend=dict(orientation='h',y=-.25),height=480)
    return fig
with st.sidebar:
    ticker=st.text_input('Ticker','NVDA').strip().upper()
    days=st.selectbox('Trading-day horizon',[5,21,63,126,252,504,1260],index=4)
    n=st.select_slider('Simulation paths',[1000,5000,10000,25000],value=5000)
    block=st.slider('Historical block length',5,60,20)
    analog=st.slider('Initial historical similarity weight',0.,1.,0.7)
    shock=st.slider('Hypothetical immediate price shock (%)',-80,80,0)/100
    seed=st.number_input('Random seed',value=42,min_value=0)
    upload=st.file_uploader('Optional CSV (Date, Close)',type='csv')
    page=st.radio('Dashboard',['Stock forecast','My Portfolio'])
if page=='My Portfolio':
    st.header('My Portfolio')
    st.caption('Enter USD cost basis and split-adjusted average purchase price. USD-listed stocks only. Session data is not saved permanently; export before leaving.')
    fields=['Ticker','Amount invested','Average purchase price']
    if 'holdings' not in st.session_state: st.session_state.holdings=pd.DataFrame({'Ticker':pd.Series(dtype=str),'Amount invested':pd.Series(dtype=float),'Average purchase price':pd.Series(dtype=float)})
    if 'editor_version' not in st.session_state: st.session_state.editor_version=0
    incoming=st.file_uploader('Import saved portfolio',type='csv',key='portfolio_import')
    if incoming and st.button('Load portfolio CSV'):
        try:
            imported=pd.read_csv(incoming)[fields]
            for field in fields[1:]: imported[field]=pd.to_numeric(imported[field],errors='raise')
            st.session_state.holdings=imported
            st.session_state.editor_version+=1
            st.rerun()
        except Exception as e: st.error(f'Invalid portfolio CSV: {e}')
    edited=st.data_editor(st.session_state.holdings,num_rows='dynamic',hide_index=True,key=f'holdings_{st.session_state.editor_version}',column_config={'Ticker':st.column_config.TextColumn(required=True),'Amount invested':st.column_config.NumberColumn(format='$%.2f',min_value=0.01,required=True),'Average purchase price':st.column_config.NumberColumn(format='$%.2f',min_value=0.0001,required=True)},use_container_width=True)
    if st.button('Save holdings / refresh values'):
        st.session_state.holdings=edited.copy(); st.session_state.editor_version+=1; st.rerun()
    st.download_button('Export portfolio inputs',edited.to_csv(index=False),'portfolio.csv','text/csv')
    rows=[]; failures=[]; positions=[]
    for _,row in edited.iterrows():
        try:
            symbol=str(row['Ticker']).strip().upper(); cost=float(row['Amount invested']); entry=float(row['Average purchase price'])
            if not symbol or symbol=='NAN' or not np.isfinite([cost,entry]).all() or min(cost,entry)<=0: raise ValueError('Enter a ticker and positive amounts')
            p=load(symbol); price=float(p.iloc[-1]); shares=cost/entry; value=shares*price
            rows.append([symbol,cost,entry,shares,price,value,value-cost,(value/cost-1)*100,str(p.index[-1].date())]); positions.append((symbol,cost,shares,p))
        except Exception as e: failures.append(f"{row.get('Ticker','')}: {e}")
    for msg in failures: st.warning(msg)
    if rows:
        result=pd.DataFrame(rows,columns=['Ticker','Invested','Average cost','Shares','Latest close','Current value','Gain/loss','Return %','Price date'])
        cost=result.Invested.sum(); value=result['Current value'].sum()
        if failures: st.warning('Totals exclude invalid or unavailable holdings.')
        a,b,c=st.columns(3); a.metric('Total invested',f'${cost:,.2f}'); b.metric('Current value',f'${value:,.2f}'); c.metric('Profit / loss',f'${value-cost:,.2f}',f'{value/cost-1:.2%}')
        st.dataframe(result.style.format({k:'${:,.2f}' for k in ['Invested','Average cost','Latest close','Current value','Gain/loss']} | {'Shares':'{:,.4f}','Return %':'{:.2f}%'}),hide_index=True,use_container_width=True)
        st.plotly_chart(go.Figure(go.Pie(labels=result.Ticker,values=result['Current value'],hole=.55)).update_layout(template='plotly_dark',title='Current portfolio allocation'),use_container_width=True)
        st.download_button('Export portfolio performance',result.to_csv(index=False),'portfolio_performance.csv','text/csv')
        st.subheader('Projected investment values')
        st.caption('Uses sidebar simulation settings. Individual holding percentiles are not a joint portfolio forecast; cross-stock correlations are not modeled.')
        if st.button('Run portfolio forecasts'):
            projections=[]; curves=[]
            for symbol,cost,shares,p in positions:
                try:
                    if len(p)<150 or (p<=0).any(): raise ValueError('Insufficient valid history')
                    paths,_,_=simulate(p,days,n,block,analog,shock,int(seed)); terminal=paths[:,-1]*shares; low,mid,high=np.percentile(terminal,[5,50,95]); curves.append((symbol,cost,np.percentile(paths,[5,25,50,75,95],axis=0)*shares)); del paths
                    projections.append([symbol,low,mid,high,mid-cost,np.mean(terminal<cost)*100])
                except Exception as e: st.warning(f'{symbol}: {e}')
            if projections:
                forecast=pd.DataFrame(projections,columns=['Ticker','5th percentile','Median value','95th percentile','Median gain/loss vs cost','Probability below cost %'])
                st.dataframe(forecast.style.format({k:'${:,.2f}' for k in forecast.columns[1:5]} | {'Probability below cost %':'{:.1f}%'}),hide_index=True,use_container_width=True)
                for i,(symbol,original,curve) in enumerate(curves):
                    st.plotly_chart(projection_chart(curve,f'{symbol} — projected holding value','Investment value ($)',cost=original),use_container_width=True,key=f'holding_projection_{i}')
                st.download_button('Export investment forecasts',forecast.to_csv(index=False),'investment_forecasts.csv','text/csv')
    st.caption('Latest available adjusted closes, not live brokerage balances. Excludes fees, taxes and cash flows. Simulations are conditional estimates, not guarantees.')
    st.stop()
try:
    if upload:
        d=pd.read_csv(upload); p=pd.Series(pd.to_numeric(d.Close).values,index=pd.to_datetime(d.Date)).sort_index().dropna(); p=p[~p.index.duplicated(keep='last')]
    else: p=load(ticker)
    if len(p)<150 or (p<=0).any(): raise ValueError('Need at least 150 positive daily closing prices')
    paths,starts,dist=simulate(p,days,n,block,analog,shock,int(seed)); q=np.percentile(paths,[5,25,50,75,95],axis=0); end=paths[:,-1]; last=float(p.iloc[-1]); target=st.number_input('Target price',min_value=0.,value=round(last*1.2,2))
    cols=st.columns(4)
    for c,label,value in zip(cols,['Latest adjusted close','Median terminal price','Probability of gain','Probability of touching target'],[f'${last:,.2f}',f'${q[2,-1]:,.2f}',f'{np.mean(end>last):.1%}',f'{np.mean(paths.max(axis=1)>=target):.1%}']): c.metric(label,value)
    st.subheader('Projected future price')
    fig=go.Figure(); x=np.arange(days+1)
    for lo,hi,color in [(0,4,'rgba(56,189,248,.12)'),(1,3,'rgba(56,189,248,.24)')]:
        fig.add_scatter(x=x,y=q[lo],line=dict(width=0),showlegend=False); fig.add_scatter(x=x,y=q[hi],fill='tonexty',fillcolor=color,line=dict(width=0),name='90% range' if lo==0 else '50% range')
    fig.add_scatter(x=x,y=q[2],name='Median',line=dict(color='#38bdf8',width=3)); fig.update_layout(template='plotly_dark',xaxis_title='Future trading days',yaxis_title='Adjusted price'); st.plotly_chart(fig,use_container_width=True)
    st.write(f'5th percentile: ${q[0,-1]:,.2f} | 95th percentile: ${q[4,-1]:,.2f} | Probability of terminal loss >20%: {np.mean(end<last*.8):.1%}')
    st.subheader('Investment value calculator')
    amount=st.number_input('Amount originally invested ($)',min_value=0.,value=1000.,step=100.,key=f'amount_{ticker}')
    entry=st.number_input('Average purchase price ($)',min_value=0.0001,value=max(.0001,last),format='%.4f',key=f'entry_{ticker}')
    shares=amount/entry; a,b,c=st.columns(3); a.metric('Shares owned',f'{shares:,.4f}'); b.metric('Current value',f'${shares*last:,.2f}'); c.metric('Median projected value',f'${shares*q[2,-1]:,.2f}',f'${shares*q[2,-1]-amount:,.2f} vs cost')
    st.write(f'Projected 5th–95th percentile: ${shares*q[0,-1]:,.2f} – ${shares*q[4,-1]:,.2f}')
    st.plotly_chart(projection_chart(q*shares,f'{ticker} — projected investment value','Investment value ($)',cost=amount),use_container_width=True,key='single_investment_projection')
    st.subheader('Historical price'); st.line_chart(p)
    st.subheader('Historical and projected price')
    lookback=st.selectbox('Historical trading days to display',[63,126,252,504,1260],index=2)
    st.plotly_chart(projection_chart(q,f'{ticker} — historical and projected price','Adjusted price ($)',history=p.tail(lookback)),use_container_width=True,key='combined_projection')
    st.caption('Future axis counts trading sessions, not calendar dates. Shaded bands are pointwise simulated percentile ranges, not guarantees.')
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
