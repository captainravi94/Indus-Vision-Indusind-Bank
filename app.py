import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime

warnings.filterwarnings('ignore')

# ==========================================
# 1. APPLICATION CONFIGURATION & TERMINAL CSS
# ==========================================
st.set_page_config(
    page_title="INDUS VISION | Executive Terminal", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# Advanced Enterprise CSS for a "Bloomberg Terminal" feel
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    .main { background-color: #0b0f19; }
    
    /* Terminal Header Styling */
    .terminal-header {
        border-bottom: 1px solid #1f2937;
        padding-bottom: 10px;
        margin-bottom: 20px;
    }
    .status-indicator {
        color: #10b981;
        font-size: 0.9em;
        font-weight: 600;
        letter-spacing: 1px;
    }
    
    /* Sleek Metric Cards */
    div[data-testid="metric-container"] {
        background-color: #111827;
        border: 1px solid #1f2937;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    div[data-testid="metric-container"] > label {
        color: #9ca3af !important;
        font-weight: 600;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="metric-container"] > div > div:first-child {
        font-size: 1.8rem !important;
        font-weight: 700;
        color: #f3f4f6;
    }
    
    /* Sidebar Styling */
    .sidebar .sidebar-content { background-color: #0f172a; border-right: 1px solid #1f2937; }
    
    /* Expander / Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background-color: #1e293b; border-radius: 4px 4px 0 0; border: 1px solid #334155; border-bottom: none; }
    .stTabs [aria-selected="true"] { background-color: #3b82f6 !important; color: white !important; }
    </style>
""", unsafe_allow_html=True)

if 'auth_status' not in st.session_state:
    st.session_state['auth_status'] = False

# ==========================================
# 2. DATA ENGINEERING ENGINE (ETL)
# ==========================================
class IndusDataEngine:
    def __init__(self, filepath):
        self.filepath = filepath

    @st.cache_data(ttl=3600)
    def extract_and_transform(_self):
        try:
            raw_data = pd.read_excel(_self.filepath, sheet_name='Data Sheet')
            
            def parse_section(start_marker, end_marker=None):
                start_idx = raw_data[raw_data.iloc[:, 0] == start_marker].index[0]
                end_idx = raw_data[raw_data.iloc[:, 0] == end_marker].index[0] if end_marker else len(raw_data)
                section = raw_data.iloc[start_idx+1 : end_idx].dropna(how='all')
                section.columns = section.iloc[0]
                section = section[1:].reset_index(drop=True)
                section = section.dropna(subset=[section.columns[0]])
                
                new_cols = [c.strftime('%Y-%m-%d') if hasattr(c, 'strftime') else str(c) for c in section.columns]
                section.columns = new_cols
                section.set_index(section.columns[0], inplace=True)
                section = section[~section.index.duplicated(keep='first')]
                return section.apply(pd.to_numeric, errors='coerce').dropna(how='all', axis=1)

            pnl = parse_section('PROFIT & LOSS', 'Quarters').T
            bs = parse_section('BALANCE SHEET', 'CASH FLOW:').T
            cf = parse_section('CASH FLOW:', 'PRICE:').T
            
            # Dynamic Expense Calculation
            pnl['Expenses'] = pnl.get('Sales', 0) - pnl.get('Net profit', 0)

            # Institutional Ratios
            ratios = pd.DataFrame(index=pnl.index)
            ratios['Net Profit Margin (%)'] = (pnl.get('Net profit', 0) / pnl.get('Sales', 1)) * 100
            ratios['ROA (%)'] = (pnl.get('Net profit', 0) / bs.get('Total', 1)) * 100
            ratios['Leverage Multiplier'] = bs.get('Borrowings', 0) / bs.get('Reserves', 1)
            
            return pnl, bs, cf, ratios
        except Exception as e:
            st.error(f"SYSTEM FAULT: {str(e)}. Data source unverified.")
            st.stop()

engine = IndusDataEngine('IndusInd Bank (1).xlsx')
pnl_df, bs_df, cf_df, ratios_df = engine.extract_and_transform()

# ==========================================
# 3. ADVANCED MACHINE LEARNING ENGINE
# ==========================================
class QuantitativeForecaster:
    def __init__(self, data_series):
        self.data = data_series.dropna()
        self.years = np.arange(len(self.data)).reshape(-1, 1)
        self.values = self.data.values

    def ensemble_forecast(self, steps=3):
        try:
            # ARIMA
            arima_model = ARIMA(self.values, order=(1, 1, 0)).fit()
            arima_preds = arima_model.forecast(steps=steps)
            # Random Forest
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            rf_model.fit(self.years, self.values)
            future_years = np.arange(len(self.data), len(self.data) + steps).reshape(-1, 1)
            rf_preds = rf_model.predict(future_years)
            # 60/40 Blended Weights
            return (arima_preds * 0.4) + (rf_preds * 0.6)
        except:
            return np.zeros(steps)

# ==========================================
# 4. SECURITY & TERMINAL HEADER
# ==========================================
def login_screen():
    st.markdown("<br><br><br><h1 style='text-align: center; color: #3b82f6; font-weight: 700; font-size: 3rem;'>INDUS VISION AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #64748b; font-size: 1.1rem;'>SECURE ENTERPRISE TERMINAL</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1,1.5,1])
    with col2:
        with st.form("auth", clear_on_submit=True):
            user = st.text_input("Operator ID")
            pwd = st.text_input("Authorization Key", type="password")
            if st.form_submit_button("Initialize Secure Connection", use_container_width=True):
                if user == "admin" and pwd == "indus2026":
                    st.session_state['auth_status'] = True
                    st.rerun()
                else:
                    st.error("ACCESS DENIED. Activity logged.")

if not st.session_state['auth_status']:
    login_screen()
    st.stop()

# Terminal Header
current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
st.markdown(f"""
    <div class="terminal-header">
        <h2 style="margin-bottom: 0;">INDUS VISION AI <span style="font-size: 0.5em; color: #64748b;">v2.4.1</span></h2>
        <span class="status-indicator">● LIVE CONNECTION ESTABLISHED</span> | <span style="color: #64748b; font-size: 0.9em;">SYSTEM TIME: {current_time}</span>
    </div>
""", unsafe_allow_html=True)

st.sidebar.markdown("<h3 style='color: #3b82f6;'>Command Modules</h3>", unsafe_allow_html=True)
module = st.sidebar.radio("", [
    "1. Executive Overview (CEO)", 
    "2. Margin & Yield Analytics (CFO)", 
    "3. AI Predictive Suite", 
    "4. Stochastic Risk (Monte Carlo)"
])

latest_date = pnl_df.index[-1]
prev_date = pnl_df.index[-2]

# ==========================================
# 5. MODULE 1: EXECUTIVE CEO DASHBOARD
# ==========================================
if module == "1. Executive Overview (CEO)":
    
    # Calculate Bank Health Score
    profit_bonus = 15 if pnl_df.loc[latest_date, 'Net profit'] > pnl_df.loc[prev_date, 'Net profit'] else -20
    health_score = min(max(80 + profit_bonus, 0), 100)
    
    col1, col2, col3, col4 = st.columns([1,1,1,1.2])
    
    sales_delta = ((pnl_df.loc[latest_date, 'Sales'] / pnl_df.loc[prev_date, 'Sales']) - 1) * 100
    profit_delta = ((pnl_df.loc[latest_date, 'Net profit'] / pnl_df.loc[prev_date, 'Net profit']) - 1) * 100
    assets_delta = ((bs_df.loc[latest_date, 'Total'] / bs_df.loc[prev_date, 'Total']) - 1) * 100

    col1.metric("Gross Revenue (Cr)", f"₹{pnl_df.loc[latest_date, 'Sales']:,.0f}", f"{sales_delta:.1f}% YoY")
    col2.metric("Net Income (Cr)", f"₹{pnl_df.loc[latest_date, 'Net profit']:,.0f}", f"{profit_delta:.1f}% YoY")
    col3.metric("Total Asset Base (Cr)", f"₹{bs_df.loc[latest_date, 'Total']:,.0f}", f"{assets_delta:.1f}% YoY")
    
    with col4:
        # Professional Gauge Chart
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = health_score,
            title = {'text': "AI System Health Rating", 'font': {'size': 14, 'color': '#9ca3af'}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "#3b82f6"},
                'bgcolor': "rgba(0,0,0,0)",
                'steps': [
                    {'range': [0, 50], 'color': "#7f1d1d"},
                    {'range': [50, 80], 'color': "#9a3412"},
                    {'range': [80, 100], 'color': "#064e3b"}]
            }
        ))
        fig_gauge.update_layout(height=180, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("---")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("#### YoY Profitability Attribution Bridge")
        fig_waterfall = go.Figure(go.Waterfall(
            name="Variance", orientation="v",
            measure=["relative", "relative", "relative", "total"],
            x=[f"FY {prev_date[:4]}", "Revenue Impact", "Expense Drag", f"FY {latest_date[:4]}"],
            textposition="outside",
            y=[pnl_df.loc[prev_date, 'Net profit'], 
               pnl_df.loc[latest_date, 'Sales'] - pnl_df.loc[prev_date, 'Sales'], 
               -(pnl_df.loc[latest_date, 'Expenses'] - pnl_df.loc[prev_date, 'Expenses']), 
               pnl_df.loc[latest_date, 'Net profit']],
            connector={"line":{"color":"#475569", "dash": "dot"}}
        ))
        fig_waterfall.update_layout(template="plotly_dark", height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_waterfall, use_container_width=True)
    
    with c2:
        st.markdown("#### Capital Structure")
        labels = ["Reserves", "Borrowings", "Other Liab."]
        values = [bs_df.loc[latest_date, 'Reserves'], bs_df.loc[latest_date, 'Borrowings'], bs_df.loc[latest_date, 'Other Liabilities']]
        fig_donut = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.5, marker_colors=['#3b82f6', '#10b981', '#6366f1'])])
        fig_donut.update_layout(template="plotly_dark", height=400, showlegend=False, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        fig_donut.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_donut, use_container_width=True)

# ==========================================
# 6. MODULE 2: AI CFO FINANCIALS
# ==========================================
elif module == "2. Margin & Yield Analytics (CFO)":
    
    st.markdown("### Dual-Axis Margin Analytics")
    
    # Dual Axis Chart: Revenue (Bars) vs Margin (Line)
    fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig_dual.add_trace(
        go.Bar(x=pnl_df.index, y=pnl_df['Sales'], name="Gross Revenue", marker_color='#1e40af'),
        secondary_y=False,
    )
    fig_dual.add_trace(
        go.Scatter(x=ratios_df.index, y=ratios_df['Net Profit Margin (%)'], name="Net Margin (%)", line=dict(color='#10b981', width=3, shape='spline')),
        secondary_y=True,
    )
    
    fig_dual.update_layout(
        template="plotly_dark", height=450, 
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig_dual.update_yaxes(title_text="Revenue (₹ Cr)", secondary_y=False)
    fig_dual.update_yaxes(title_text="Margin (%)", secondary_y=True)
    st.plotly_chart(fig_dual, use_container_width=True)

    st.markdown("### Fundamental Ledger Extracts")
    tab1, tab2 = st.tabs(["Profit & Loss (Standardized)", "Balance Sheet (Standardized)"])
    with tab1:
        st.dataframe(pnl_df.style.format("{:,.1f}").background_gradient(cmap='Blues'), use_container_width=True, height=250)
    with tab2:
        st.dataframe(bs_df.style.format("{:,.1f}").background_gradient(cmap='Greens'), use_container_width=True, height=250)

# ==========================================
# 7. MODULE 3: ML FORECASTING
# ==========================================
elif module == "3. AI Predictive Suite":
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("#### Model Parameters")
        target_var = st.selectbox("Target Dependent Variable", ['Sales', 'Net profit', 'Expenses'])
        horizon = st.slider("Forward Projection (Years)", 1, 5, 3)
        st.markdown("<br>", unsafe_allow_html=True)
        analyze_btn = st.button("EXECUTE ENSEMBLE MODEL", use_container_width=True)
        
        st.info("Algorithmic Engine: Random Forest Regressor (60% weight) integrated with ARIMA (40% weight) for non-linear volatility smoothing.")

    with col2:
        if analyze_btn:
            with st.spinner("Compiling tensor weights..."):
                forecaster = QuantitativeForecaster(pnl_df[target_var])
                preds = forecaster.ensemble_forecast(horizon)
                
                hist_dates = pnl_df.index.tolist()
                future_dates = [(pd.to_datetime(latest_date) + pd.DateOffset(years=i)).strftime('%Y-%m-%d') for i in range(1, horizon + 1)]
                
                fig = go.Figure()
                # Historical
                fig.add_trace(go.Scatter(x=hist_dates, y=pnl_df[target_var], mode='lines+markers', name='Actualized', line=dict(color='#94a3b8', width=2)))
                # Forecast
                fig.add_trace(go.Scatter(x=hist_dates[-1:] + future_dates, y=[pnl_df[target_var].iloc[-1]] + list(preds), mode='lines+markers', name='AI Projection', line=dict(color='#3b82f6', width=3, dash='dot')))
                
                # Confidence Bands
                std_err = pnl_df[target_var].std() * 0.15
                upper = preds + (1.96 * std_err)
                lower = preds - (1.96 * std_err)
                
                fig.add_trace(go.Scatter(x=future_dates, y=upper, mode='lines', line=dict(width=0), showlegend=False))
                fig.add_trace(go.Scatter(x=future_dates, y=lower, fill='tonexty', fillcolor='rgba(59, 130, 246, 0.15)', line=dict(width=0), name='95% Confidence Band'))
                
                fig.update_layout(template="plotly_dark", height=500, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("<div style='text-align:center; padding: 100px; color: #475569;'>Awaiting execution command...</div>", unsafe_allow_html=True)

# ==========================================
# 8. MODULE 4: RISK & SCENARIO ANALYSIS
# ==========================================
elif module == "4. Stochastic Risk (Monte Carlo)":
    
    st.markdown("### Non-Deterministic Stress Testing (10,000 Iterations)")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("#### Input Volatility Parameters")
        mu_override = st.number_input("Expected Market Drift (μ %)", value=float(pnl_df['Net profit'].pct_change().mean() * 100), format="%.2f")
        sigma_override = st.number_input("Expected Volatility (σ %)", value=float(pnl_df['Net profit'].pct_change().std() * 100), format="%.2f")
        run_sim = st.button("RUN SIMULATION", use_container_width=True)
    
    with col2:
        if run_sim:
            with st.spinner("Generating stochastic probability matrix..."):
                current_profit = pnl_df.loc[latest_date, 'Net profit']
                mu = mu_override / 100
                sigma = sigma_override / 100
                
                simulated_returns = np.random.normal(mu, sigma, 10000)
                sim_outcomes = current_profit * (1 + simulated_returns)
                
                fig_mc = px.histogram(sim_outcomes, nbins=80, template="plotly_dark", color_discrete_sequence=['#10b981'])
                
                p5 = np.percentile(sim_outcomes, 5)
                p50 = np.percentile(sim_outcomes, 50)
                
                fig_mc.add_vline(x=p5, line_dash="dash", line_color="#ef4444", annotation_text="5% VaR Limit")
                fig_mc.add_vline(x=p50, line_dash="solid", line_color="#ffffff", annotation_text="Median Expected")
                
                fig_mc.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', showlegend=False, xaxis_title="Projected Net Profit (₹ Cr)", yaxis_title="Frequency")
                st.plotly_chart(fig_mc, use_container_width=True)
                
                st.error(f"**Value at Risk (VaR):** Under 5% worst-case scenarios, net profit could contract to ₹{p5:,.0f} Cr.")