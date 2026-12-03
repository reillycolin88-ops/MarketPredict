MarketPredict — personal stock research website
Install Python 3.11 or 3.12 from python.org (Windows: select Add Python to PATH).
Extract the ZIP. Open a terminal in the extracted MarketPredict folder.
Run: python -m pip install -r requirements.txt
Run: python -m streamlit run app.py
Open http://localhost:8501 if your browser does not open automatically.
Internet is required for Yahoo Finance retrieval; CSV upload is an alternative.
The algorithm samples contiguous historical log-return blocks, weighting the first block by similarity of recent momentum and volatility. Subsequent blocks are sampled uniformly. Scenario shocks are user-defined, not empirically estimated event effects. Walk-forward validation uses only earlier observations. No guarantee of future returns. Personal use only; check data provider terms.
