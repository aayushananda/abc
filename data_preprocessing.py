import pandas as pd
import numpy as np

def process_data():
    try:
        # Load datasets
        weather_df = pd.read_csv('weather_data.csv')
        crop_yields_df = pd.read_csv('crop_yields.csv')
        loan_records_df = pd.read_csv('loan_records.csv')

        # --- THE FIX: Standardize Column Names Before Merging ---
        # 1. Fix crop dataset (remove the sneaky space and rename columns)
        crop_yields_df.rename(columns={'District ': 'District', 'Crop_Year': 'Year', 'Yield': 'Crop_Yield'}, inplace=True)
        
        # 2. Fix weather dataset (rename City Name to District)
        weather_df.rename(columns={'City Name': 'District'}, inplace=True)
        
        # 3. Fix loan dataset (rename city to District)
        loan_records_df.rename(columns={'city': 'District'}, inplace=True)
        # --------------------------------------------------------
        
        # 1. Merge datasets sequentially on 'District' only using an inner join
        print("Merging datasets...")
        merged_df = pd.merge(crop_yields_df, weather_df, on='District', how='inner')
        merged_df = pd.merge(merged_df, loan_records_df, on='District', how='inner')

        # 2. Handle missing values: Fill missing 'Rainfall' data with the district median
        print("Handling missing 'Rainfall' values...")
        # (Handling the fact that both crop and weather might have a rainfall/temp column)
        rainfall_col = 'Rainfall_x' if 'Rainfall_x' in merged_df.columns else 'Rainfall'
        if rainfall_col in merged_df.columns:
            merged_df[rainfall_col] = merged_df.groupby('District')[rainfall_col].transform(lambda x: x.fillna(x.median()))
            if rainfall_col == 'Rainfall_x':
                merged_df.rename(columns={'Rainfall_x': 'Rainfall'}, inplace=True)

        # 3. Handle outliers in 'Crop_Yield' using the Interquartile Range (IQR) method
        print("Handling outliers in 'Crop_Yield'...")
        Q1 = merged_df['Crop_Yield'].quantile(0.25)
        Q3 = merged_df['Crop_Yield'].quantile(0.75)
        IQR = Q3 - Q1

        # Define bounds for outliers
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Filter out the outliers
        final_df = merged_df[(merged_df['Crop_Yield'] >= lower_bound) & (merged_df['Crop_Yield'] <= upper_bound)].copy()
        
        # Save the final processed dataset
        final_df.to_csv('processed_data.csv', index=False)
        print(f"Data processing complete! Final shape: {final_df.shape}")
        print("Processed dataset saved to 'processed_data.csv'.")
        
        return final_df

    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure 'weather_data.csv', 'crop_yields.csv', and 'loan_records.csv' are in the current directory.")

if __name__ == "__main__":
    process_data()