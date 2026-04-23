import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

def build_aecs_engine():
    print("Starting AECS Engine Formulation...")
    df = pd.read_csv('data/processed/cleaned_master_df.csv')
    
    # 1. Engineer Agronomic & Financial Features
    state_median_yield = df['Yield'].median()  # Using global median as proxy for state
    df['Yield_Efficiency'] = df['Yield'] / state_median_yield
    df['Profitability_Delta'] = df['Profitability 2023'] - df['Profitability 2022']
    
    # DSCR proxy using RCR calculated previously (cap it between -2 and 10 to prevent extreme outliers)
    df['DSCR'] = df['RCR'].clip(-2, 10)
    
    # Normalize DSCR to a 0-1 scale where higher is better capacity
    dscr_min, dscr_max = df['DSCR'].min(), df['DSCR'].max()
    df['DSCR_Normalized'] = (df['DSCR'] - dscr_min) / (dscr_max - dscr_min + 1e-9)
    
    # 2. PCA for Environmental Harshness Index (EHI)
    weather_features = ['Rainfall_2023', 'Weather_Temperature', 'Humidity', 'Soil Acidity Level', 'Wind Speed']
    # Impute remaining missing values just in case
    for col in weather_features:
        df[col].fillna(df[col].median(), inplace=True)
        
    scaler = StandardScaler()
    X_weather = scaler.fit_transform(df[weather_features])
    
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_weather)
    df['PC1'] = components[:, 0]
    df['PC2'] = components[:, 1]
    
    ehi_raw = components[:, 0]
    
    # Assume PC1 captures overall variability. Let's normalize it 0-1
    ehi_min, ehi_max = ehi_raw.min(), ehi_raw.max()
    df['EHI_Normalized'] = (ehi_raw - ehi_min) / (ehi_max - ehi_min + 1e-9)
    
    # 3. Compute the Agri-Environmental Credit Score (AECS)
    # Range 300 - 900
    # Financial Baseline (40%) => DSCR
    # Agronomic Capability (30%) => Yield Efficiency + Profitability
    # Environmental Buffer (30%) => Inverse of EHI
    
    def compute_aecs(row):
        score = 300 # Base score
        
        # 1. Financial Baseline (40% of 600 = 240 pts)
        fin_pts = row['DSCR_Normalized'] * 240
        
        # 2. Agronomic Capability (30% of 600 = 180 pts)
        # Yield efficiency usually 0.5 to 2.0. Cap at 2.0.
        yield_perf = min(2.0, max(0.0, row['Yield_Efficiency'])) / 2.0 
        prof_trend = 1.0 if row['Profitability_Delta'] >= 0 else 0.5
        agro_pts = (yield_perf * 0.7 + prof_trend * 0.3) * 180
        
        # 3. Environmental Buffer (30% of 600 = 180 pts)
        # High EHI = Harsh Environment
        env_pts = (1 - row['EHI_Normalized']) * 180
        
        total = score + fin_pts + agro_pts + env_pts
        return min(900, max(300, total))
        
    df['AECS_Score'] = df.apply(compute_aecs, axis=1)
    
    def aecs_category(score):
        if score >= 750: return 'Excellent'
        elif score >= 650: return 'Good'
        elif score >= 550: return 'Fair'
        else: return 'High Risk'
        
    df['AECS_Risk_Tier'] = df['AECS_Score'].apply(aecs_category)
    
    output_path = 'data/processed/scored_master_df.csv'
    df.to_csv(output_path, index=False)
    
    print(f"AECS Engine complete. Average Score: {df['AECS_Score'].mean():.2f}")
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    build_aecs_engine()
