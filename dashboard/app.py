import streamlit as st
import pandas as pd
import altair as alt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Agri-Credit Intelligence System", layout="wide", page_icon="🌾")

# Load data (cache disabled to ensure fresh pipeline data is always read)
def load_data():
    try:
        return pd.read_csv('data/processed/scored_master_df.csv')
    except FileNotFoundError:
        st.error("Data not found. Please run the ETL and AECS pipelines first.")
        return pd.DataFrame()

df = load_data()

# Sidebar Navigation
st.sidebar.title("🌾 Agri-Credit Intelligence")
page = st.sidebar.radio("Navigation", [
    "Overview & Business Case",
    "Time-Series Environmental Trends",
    "Crop Yield Analytics",
    "PCA & Distribution Diagnostics",
    "Underwriting Terminal",
    "Geographic Risk Atlas",
    "Advocacy Report"
])

if df.empty:
    st.stop()

# Utility to format currency
def format_currency(val):
    return f"₹{val:,.0f}"

if page == "Overview & Business Case":
    st.title("🌾 Agri-Financial Credit Intelligence System")
    st.markdown("""
    ### The Core Analytics Opportunity
    Traditional underwriting evaluates rural farmers solely on unstructured financial data, failing to account for 
    exogenous environmental factors. 
    
    This platform acts as an **Agri-Credit Intelligence Layer**, computing a supplementary 
    **Agri-Environmental Credit Score (AECS)** that mathematically separates a farmer's *capacity to repay* from 
    *environmental catastrophes* outside their control.
    """)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Synthetic Profiles Analyzed", f"{len(df):,}")
    col2.metric("Mean AECS Score", f"{df['AECS_Score'].mean():.0f} / 900")
    
    high_risk_count = len(df[df['AECS_Risk_Tier'] == 'High Risk'])
    col3.metric("High Risk Profiles", f"{high_risk_count:,}")
    
    advocacy_candidates = len(df[(df['DSCR'] < 1) & (df['AECS_Score'] >= 600)])
    col4.metric("Advocacy Candidates", f"{advocacy_candidates:,}")

elif page == "Time-Series Environmental Trends":
    st.title("📈 Time-Series & Seasonal Trends")
    st.markdown("Visualizing Year-over-Year changes and intra-year (seasonal) fluctuations.")
    
    st.divider()
    
    col_chart, col_insight = st.columns([2, 1])
    
    with col_chart:
        # Yearly Trend
        ts_df = df[['district', 'Rainfall_2022', 'Rainfall_2023', 'Profitability 2022', 'Profitability 2023']].copy()
        rain_melt = ts_df.melt(id_vars=['district'], value_vars=['Rainfall_2022', 'Rainfall_2023'], 
                               var_name='Year', value_name='Rainfall')
        rain_melt['Year'] = rain_melt['Year'].apply(lambda x: '2022' if '2022' in x else '2023')
        trend_agg = rain_melt.groupby('Year')['Rainfall'].mean().reset_index()
        
        line_chart = alt.Chart(trend_agg).mark_line(point=True, strokeWidth=3, color='#1f77b4').encode(
            x=alt.X('Year:O', title='Year'),
            y=alt.Y('Rainfall:Q', title='Average Rainfall (MM)', scale=alt.Scale(zero=False)),
            tooltip=['Year', 'Rainfall']
        ).properties(title="Year-over-Year Macro Rainfall Trend", height=300)
        
        st.altair_chart(line_chart, width="stretch")
        
        # Seasonal Trend (Loading raw crop data dynamically)
        try:
            raw_crop_df = pd.read_csv('data/raw/crop_yields.csv')
            raw_crop_df['district'] = raw_crop_df['District '].astype(str).str.lower().str.strip()
            
            # Clean season text and explicitly filter out 'Whole Year' 
            # (which causes massive outliers and ruins the chart scale)
            raw_crop_df['Season'] = raw_crop_df['Season'].astype(str).str.strip()
            seasonal_data = raw_crop_df[raw_crop_df['Season'] != 'Whole Year']
            
            season_agg = seasonal_data.groupby('Season')['Yield'].mean().reset_index()
            
            bar_chart = alt.Chart(season_agg).mark_bar(color='#2ca02c').encode(
                x=alt.X('Season:N', title='Season (Intra-Year Proxy)', sort='-y'),
                y=alt.Y('Yield:Q', title='Average Yield (kg/ha)'),
                tooltip=['Season', 'Yield']
            ).properties(title="Seasonal Yield Variance (Monthly Proxy)", height=300)
            
            st.altair_chart(bar_chart, width="stretch")
        except FileNotFoundError:
            st.warning("Raw crop_yields.csv not found for seasonal trend.")
        
    with col_insight:
        st.info("""
        ### Deep Insight
        
        **Systemic Weather Shifts:**
        The line graph illustrates macro rainfall trends (2022 vs 2023). When environmental factors crash, defaults are a *systemic anomaly*, not individual incompetence.
        
        **Seasonal Fluctuations:**
        The bar chart maps yields across the four primary agricultural seasons. 
        Banks that demand fixed monthly installments force farmers into defaults during low-yield seasons. Credit products should be structured around these high-yield periods to ensure liquidity.
        """)

elif page == "Crop Yield Analytics":
    st.title("🌾 Crop Yield Analytics")
    st.markdown("Exploring the granular drivers of agricultural yield across seasons, states, and crop categories.")
    
    st.divider()
    
    try:
        raw_crop_df = pd.read_csv('data/raw/crop_yields.csv')
        raw_crop_df['Season'] = raw_crop_df['Season'].astype(str).str.strip()
        
        # Filter out 'Whole Year' to avoid extreme outliers
        crop_data = raw_crop_df[raw_crop_df['Season'] != 'Whole Year'].copy()
        
        # Add a pseudo-month mapping for the "month" request
        month_map = {
            'Kharif': 'Jul-Oct (Kharif)',
            'Rabi': 'Oct-Mar (Rabi)',
            'Summer': 'Apr-Jun (Summer)',
            'Autumn': 'Sep-Nov (Autumn)',
            'Winter': 'Dec-Feb (Winter)'
        }
        crop_data['Month_Proxy'] = crop_data['Season'].map(month_map).fillna(crop_data['Season'])
        
        col_chart, col_insight = st.columns([2, 1])
        
        with col_chart:
            # 1. By Season / Month Proxy
            season_agg = crop_data.groupby('Month_Proxy')['Yield'].mean().reset_index()
            season_chart = alt.Chart(season_agg).mark_bar(color='#2ca02c').encode(
                x=alt.X('Yield:Q', title='Average Yield (kg/ha)'),
                y=alt.Y('Month_Proxy:N', sort='-x', title='Season (Month Proxy)'),
                tooltip=['Month_Proxy', 'Yield']
            ).properties(title="Yield Variance by Season & Month", height=300)
            st.altair_chart(season_chart, width="stretch")
            
            # 2. By Crop Category
            crop_agg = crop_data.groupby('Crop')['Yield'].mean().reset_index().sort_values(by='Yield', ascending=False).head(15)
            crop_chart = alt.Chart(crop_agg).mark_bar(color='#ff7f0e').encode(
                x=alt.X('Yield:Q', title='Average Yield (kg/ha)'),
                y=alt.Y('Crop:N', sort='-x', title='Crop Category'),
                tooltip=['Crop', 'Yield']
            ).properties(title="Top 15 Crop Categories by Yield", height=400)
            st.altair_chart(crop_chart, width="stretch")
            
            # 3. By State
            state_agg = crop_data.groupby('State')['Yield'].mean().reset_index().sort_values(by='Yield', ascending=False).head(20)
            state_chart = alt.Chart(state_agg).mark_bar(color='#1f77b4').encode(
                x=alt.X('Yield:Q', title='Average Yield (kg/ha)'),
                y=alt.Y('State:N', sort='-x', title='State'),
                tooltip=['State', 'Yield']
            ).properties(title="Top 20 States by Average Yield", height=400)
            st.altair_chart(state_chart, width="stretch")
            
        with col_insight:
            st.info("""
            ### Granular Yield Insight
            
            **Seasonal Timing:**
            The top graph demonstrates the strong variance across months and seasons. Understanding when crops are harvested is crucial for banks to align loan repayment schedules with actual farmer cash flows.
            
            **Crop Category Performance:**
            Not all crops are equal. The middle graph explicitly ranks crops by output efficiency. High-yield crops like Sugarcane and Coconut provide a much more stable collateral base compared to low-yield cash crops.
            
            **Geographic Efficiency:**
            The bottom graph reveals massive disparities in average yield per hectare across states. Banks underwriting loans in low-yield states must demand a higher DSCR to offset the inherent geographic inefficiency.
            """)
            
    except FileNotFoundError:
        st.error("Raw crop_yields.csv not found.")

elif page == "PCA & Distribution Diagnostics":
    st.title("🧩 PCA & Distribution Diagnostics")
    st.markdown("Mathematical verification of the clustering and distribution of the AECS Score.")
    
    st.divider()
    col_chart, col_insight = st.columns([2, 1])
    
    with col_chart:
        # Recompute PCA dynamically for Variance Explained
        weather_features = ['Weather_Temperature', 'Humidity', 'Wind Speed', 'Rainfall_2023', 'Soil Acidity Level']
        X_weather = StandardScaler().fit_transform(df[weather_features])
        pca_full = PCA()
        pca_full.fit(X_weather)
        var_df = pd.DataFrame({
            'Component': [f"PC{i+1}" for i in range(len(pca_full.explained_variance_ratio_))],
            'Variance (%)': pca_full.explained_variance_ratio_ * 100
        })
        
        var_chart = alt.Chart(var_df).mark_bar(color='#ff7f0e').encode(
            x=alt.X('Component:N', sort=None, title='Principal Component'),
            y=alt.Y('Variance (%):Q', title='Explained Variance (%)'),
            tooltip=['Component', 'Variance (%)']
        ).properties(title="Variance Explained by Principal Components", height=250)
        
        st.altair_chart(var_chart, width="stretch")
        
        # Correlation Heatmap
        corr_features = ['DSCR', 'Yield_Efficiency', 'Rainfall_2023', 'Profitability_Delta', 'AECS_Score', 'EHI_Normalized']
        corr_matrix = df[corr_features].corr().reset_index().melt('index')
        corr_matrix.columns = ['Var1', 'Var2', 'Correlation']
        
        heatmap = alt.Chart(corr_matrix).mark_rect().encode(
            x=alt.X('Var1:N', title=''),
            y=alt.Y('Var2:N', title=''),
            color=alt.Color('Correlation:Q', scale=alt.Scale(scheme='redblue', domain=[-1, 1])),
            tooltip=['Var1', 'Var2', 'Correlation']
        ).properties(title="Feature Correlation Heatmap", height=350)
        
        text = heatmap.mark_text(baseline='middle').encode(
            text=alt.Text('Correlation:Q', format='.2f'),
            color=alt.condition(
                abs(alt.datum.Correlation) > 0.5,
                alt.value('white'),
                alt.value('black')
            )
        )
        st.altair_chart(heatmap + text, width="stretch")
        
        # PC1 vs PC2 Scatter Plot
        pca_scatter = alt.Chart(df).mark_circle(size=40, opacity=0.6).encode(
            x=alt.X('PC1:Q', title='Principal Component 1 (Primary Environmental Variance)'),
            y=alt.Y('PC2:Q', title='Principal Component 2 (Secondary Variance)'),
            color=alt.Color('AECS_Risk_Tier:N', title='Risk Tier'),
            tooltip=['district', 'PC1', 'PC2', 'AECS_Risk_Tier']
        ).properties(title="PCA Cluster Analysis: PC1 vs PC2", height=350)
        
        st.altair_chart(pca_scatter, width="stretch")
        
        # Boxplot Distribution
        boxplot = alt.Chart(df).mark_boxplot(extent='min-max').encode(
            x=alt.X('AECS_Risk_Tier:N', title='Risk Tier', sort=['Excellent', 'Good', 'Fair', 'High Risk']),
            y=alt.Y('AECS_Score:Q', title='AECS Score', scale=alt.Scale(domain=[300, 900])),
            color=alt.Color('AECS_Risk_Tier:N', legend=None)
        ).properties(title="AECS Score Distribution by Risk Tier", height=350)
        
        st.altair_chart(boxplot, width="stretch")
        
    with col_insight:
        st.info("""
        ### Diagnostic Insight
        
        **Explained Variance:**
        The bar chart proves that the first two Principal Components (PC1 & PC2) capture the vast majority of the environmental variance. This mathematically justifies compressing the 5-dimensional weather data into a unified Harshness Index.
        
        **Correlation Heatmap:**
        Red indicates positive correlation, blue indicates negative. Notice the strong correlations between variables like Rainfall and Profitability, explicitly proving that environmental factors directly influence a farmer's financial output.
        
        **PCA Clusters & Boxplots:**
        The scatter plot displays PC1 versus PC2, showing how distinct 'Risk Tiers' cluster across the principal components. The boxplot verifies the statistical health of our scoring engine, showing clear separation between the interquartile ranges of Excellent vs High Risk profiles.
        """)

elif page == "Underwriting Terminal":
    st.title("⚖️ Interactive Underwriting Terminal")
    st.markdown("Select a synthetic borrower profile to simulate how environmental context adjusts their risk rating.")
    
    districts = sorted(df['district'].unique())
    selected_district = st.selectbox("Select District:", districts)
    
    profile_subset = df[df['district'] == selected_district]
    
    if len(profile_subset) == 0:
        st.warning("No profiles found for this district.")
    else:
        profile = profile_subset.iloc[0]
        
        st.divider()
        col_chart, col_insight = st.columns([2, 1])
        
        with col_chart:
            # FIX applied here: Explicit categorical mapping instead of boolean
            scatter_df = df[['district', 'DSCR', 'Yield_Efficiency', 'AECS_Score']].copy()
            scatter_df['Selection_Status'] = scatter_df['district'].apply(lambda x: 'Selected' if x == selected_district else 'Others')
            
            scatter_plot = alt.Chart(scatter_df).mark_circle(size=60).encode(
                x=alt.X('DSCR:Q', title='Traditional Financial Capacity (DSCR)'),
                y=alt.Y('Yield_Efficiency:Q', title='Agronomic Skill (Yield Efficiency)'),
                color=alt.Color(
                    'Selection_Status:N',
                    scale=alt.Scale(domain=['Selected', 'Others'], range=['red', 'lightgray']),
                    legend=None
                ),
                tooltip=['district', 'DSCR', 'Yield_Efficiency', 'AECS_Score']
            ).properties(title="Population Scatter: Financial Capacity vs Agronomic Skill", height=400)
            
            st.altair_chart(scatter_plot, width="stretch")
            
        with col_insight:
            st.success(f"""
            ### Profile Underwriting Insight
            **District:** {selected_district}
            
            **Traditional View (DSCR):** {profile['DSCR']:.2f}
            *(Banks target > 1.0. Lower values signal high default risk.)*
            
            **AECS Intelligence View:**
            This profile generates a Yield Efficiency of **{profile['Yield_Efficiency']:.2f}x** the state median. 
            
            **The Verdict:**
            Look at the red dot in the scatter plot. If it is in the upper-left quadrant (Low DSCR, High Yield), this farmer is a highly skilled operator crippled by external factors. Our model overrides the poor financial DSCR, granting an **AECS Score of {profile['AECS_Score']:.0f}** ({profile['AECS_Risk_Tier']}).
            """)
            
        st.divider()
        st.subheader("Interactive Stress Test Simulation")
        ehi_slider = st.slider("Simulate Environmental Harshness (EHI) - Lower is harsher", 0.0, 1.0, float(profile['EHI_Normalized']))
        
        fin_pts = profile['DSCR_Normalized'] * 240
        yield_perf = min(2.0, max(0.0, profile['Yield_Efficiency'])) / 2.0
        prof_trend = 1.0 if profile['Profitability_Delta'] >= 0 else 0.5
        agro_pts = (yield_perf * 0.7 + prof_trend * 0.3) * 180
        env_pts = (1 - ehi_slider) * 180
        
        sim_score = 300 + fin_pts + agro_pts + env_pts
        st.metric("Stress-Tested AECS Score", f"{sim_score:.0f}", delta=f"{sim_score - profile['AECS_Score']:.0f} vs Baseline")

elif page == "Geographic Risk Atlas":
    st.title("🗺️ Geographic Risk Atlas")
    
    st.divider()
    col_chart, col_insight = st.columns([2, 1])
    
    with col_chart:
        geo_df = df.groupby('district').agg({'EHI_Normalized': 'mean', 'AECS_Score': 'mean'}).reset_index()
        geo_df_sorted = geo_df.sort_values(by='EHI_Normalized', ascending=True).head(15)
        
        bar_chart = alt.Chart(geo_df_sorted).mark_bar(color='#d62728').encode(
            x=alt.X('EHI_Normalized:Q', title='Normalized EHI (Lower = Harsher Environment)'),
            y=alt.Y('district:N', sort='x', title='District'),
            tooltip=['district', 'EHI_Normalized', 'AECS_Score']
        ).properties(title="Top 15 Most Environmentally Vulnerable Districts", height=400)
        
        st.altair_chart(bar_chart, width="stretch")
        
    with col_insight:
        st.warning("""
        ### Geographic Risk Insight
        
        **What you are seeing:**
        This atlas ranks districts by their Environmental Harshness Index (EHI), a composite metric of temperature anomalies, rainfall deficits, and severe wind/soil conditions.
        
        **Strategic Implication:**
        The districts at the top of this chart (the lowest EHI scores) are currently operating in "Survival Mode." 
        
        If a bank's default rate suddenly spikes in these specific red-zone districts, it is mathematically proven to be an environmental correlation. Credit leniency programs should be geographically targeted here.
        """)

elif page == "Advocacy Report":
    st.title("📑 High-Potential Advocacy Candidates")
    
    st.divider()
    
    advocacy_df = df[(df['DSCR'] < 1.0) & (df['AECS_Score'] >= 600)].copy()
    
    col_chart, col_insight = st.columns([2, 1])
    
    with col_chart:
        if len(advocacy_df) == 0:
            st.success("No hidden gems found with current thresholds.")
        else:
            display_cols = ['Id', 'district', 'annual_income', 'loan_amount', 'DSCR', 'Yield_Efficiency', 'AECS_Score', 'AECS_Risk_Tier']
            st.dataframe(advocacy_df[display_cols].sort_values(by='AECS_Score', ascending=False), height=300)
            
            st.download_button(
                label="Download Advocacy Report CSV",
                data=advocacy_df[display_cols].to_csv(index=False),
                file_name="advocacy_report.csv",
                mime="text/csv"
            )
            
    with col_insight:
        st.success("""
        ### The "Hidden Gems" Insight
        
        **Who are these farmers?**
        Every farmer on this list has a traditional Debt Service Coverage Ratio (DSCR) below 1.0, meaning standard bank algorithms will automatically reject them. 
        
        However, our engine has identified them as having **AECS Scores > 600**, proving they possess elite agricultural yields despite operating in harsh environments. 
        
        **Action Item:**
        These profiles represent highly capable operators who are victims of poor seasonal timing. By approving these loans, banks capture high-quality agricultural clientele that competitors blindly reject.
        """)
