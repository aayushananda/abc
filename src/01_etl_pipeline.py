import pandas as pd
import numpy as np
import os

def run_etl_pipeline():
    print("Starting ETL Pipeline...")
    
    raw_data_dir = 'data/raw'
    processed_data_dir = 'data/processed'
    
    # Load datasets
    print("Loading raw datasets...")
    crop_df = pd.read_csv(os.path.join(raw_data_dir, 'crop_yields.csv'))
    loan_df = pd.read_csv(os.path.join(raw_data_dir, 'loan_records.csv'))
    weather_df = pd.read_csv(os.path.join(raw_data_dir, 'weather_data.csv'))
    
    # Standardize column names
    print("Standardizing columns and geokeys...")
    
    # 1. Clean column names (strip whitespace)
    crop_df.columns = crop_df.columns.str.strip()
    loan_df.columns = loan_df.columns.str.strip()
    weather_df.columns = weather_df.columns.str.strip()
    
    # 2. Rename geokeys to 'district'
    crop_df.rename(columns={'District': 'district'}, inplace=True)
    loan_df.rename(columns={'city': 'district'}, inplace=True)
    weather_df.rename(columns={'City Name': 'district'}, inplace=True)
    
    # 3. Standardize 'district' text to lower case and stripped
    for df in [crop_df, loan_df, weather_df]:
        if 'district' in df.columns:
            df['district'] = df['district'].astype(str).str.lower().str.strip()
            
    # Handle missing values & prepare aggregations
    print("Handling missing values & preparing synthetic profiles...")
    
    # For weather data, group by district to get median weather stats
    # We will use '2023 IN MM' as Rainfall
    weather_grouped = weather_df.groupby('district').agg({
        'Temperature': 'median',
        'Humidity': 'median',
        'Wind Speed': 'median',
        '2023 IN MM': 'median',
        '2022 IN MM': 'median',
        'Profitability 2022': 'median',
        'Profitability 2023': 'median',
        'Soil Acidity Level': 'median'
    }).reset_index()
    
    # Rename weather columns to avoid collision with crop
    weather_grouped.rename(columns={
        'Temperature': 'Weather_Temperature',
        '2023 IN MM': 'Rainfall_2023',
        '2022 IN MM': 'Rainfall_2022'
    }, inplace=True)
    
    # Group crop data by district
    # Fill missing yields/rainfall with district medians before grouping
    crop_df['Yield'] = crop_df.groupby('district')['Yield'].transform(lambda x: x.fillna(x.median()))
    crop_df['Yield'] = crop_df['Yield'].fillna(crop_df['Yield'].median()) # Global fallback
    
    # Select most recent year or average over years for crop yields
    crop_grouped = crop_df.groupby('district').agg({
        'Yield': 'mean',
        'Area': 'mean',
        'Production': 'mean',
        'Rainfall': 'mean', # Crop rainfall
        'Temperature': 'mean' # Crop temperature
    }).reset_index()
    
    # Merge weather and crop to create a regional agricultural profile
    regional_profile = pd.merge(crop_grouped, weather_grouped, on='district', how='inner')
    
    # Filter valid loans
    loan_df = loan_df.dropna(subset=['annual_income', 'loan_amount', 'loan_installments'])
    
    # Merge loan records with regional profile to create Synthetic Borrower Profiles
    # This represents farmers in that district experiencing the regional weather/yield conditions
    print("Merging into master dataset...")
    master_df = pd.merge(loan_df, regional_profile, on='district', how='inner')
    
    # Initial Feature Engineering: Proxy variables
    # RCR = Repayment Capacity Ratio
    master_df['RCR'] = (master_df['annual_income'] - (master_df['monthly_expenses'] * 12)) / (master_df['loan_installments'] * 12)
    
    # Handle infinite/NaN RCR (if loan_installments is 0)
    master_df['RCR'].replace([np.inf, -np.inf], np.nan, inplace=True)
    master_df['RCR'].fillna(master_df['RCR'].median(), inplace=True)
    
    # Save the cleaned and merged master dataset
    output_path = os.path.join(processed_data_dir, 'cleaned_master_df.csv')
    master_df.to_csv(output_path, index=False)
    
    print(f"ETL completed successfully! Master DataFrame shape: {master_df.shape}")
    print(f"Saved to: {output_path}")
    
if __name__ == "__main__":
    run_etl_pipeline()
