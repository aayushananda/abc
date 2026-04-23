# Statistical Findings & Diagnostics

## 1. Diagnostics Profiling
- Mean Repayment Capacity Ratio (RCR): 51.50
- Median RCR: 66.67
- Mean Crop Yield (kg/ha): 16.46

- Minimum RCR: -6666.67
- Maximum RCR: 7833.33

## 2. Hypothesis Testing

### H1: Rainfall Adequacy vs Yield
- T-Statistic: 13.1770
- P-Value: 1.755425e-38
- **Conclusion**: Statistically significant difference in yields between high and low rainfall regions. (Reject Null)

### H2: Social Class vs Loan Purpose Independence
- Chi2 Statistic: 13574.5329
- P-Value: 0.000000e+00
- **Conclusion**: Loan purpose is highly dependent on social class. (Reject Null)

### H3: Rainfall 2023 vs Profitability 2023 Correlation
- Pearson Correlation Coefficient: -0.6653
- P-Value: 0.000000e+00
- **Conclusion**: Significant correlation between rainfall and farmer profitability. (Reject Null)

### H4: Correlation Matrix
- Correlation matrix saved to `reports/correlation_matrix.csv`

