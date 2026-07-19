import os
from src.preprocess import preprocess_data
from src.eda import run_eda
from src.visualization import create_visualizations
from src.model import train_and_evaluate

def main():
    """Main pipeline execution script."""
    data_path = os.path.join('data', 'superstore_sales.csv')
    
    # 1. Preprocess data
    df, encoded_df, raw_shape, dedup_shape = preprocess_data(data_path)
    
    # 2. EDA Analysis
    eda_res = run_eda(df)
    
    # 3. Visualizations
    create_visualizations(df, eda_res['corr_matrix'])
    
    # 4. Model Training & Evaluation
    metrics = train_and_evaluate(encoded_df)
    
    # 5. Generate Business Report
    os.makedirs('reports', exist_ok=True)
    report_content = f"""# Business Report: Retail Sales Analysis and Prediction

## Dataset Overview
- **Raw Dataset Shape:** {raw_shape[0]} rows, {raw_shape[1]} columns
- **Cleaned Dataset Shape:** {dedup_shape[0]} rows, {dedup_shape[1]} columns

### Category Summary
{eda_res['category_summary'].to_markdown(index=False)}

### Region Summary
{eda_res['region_summary'].to_markdown(index=False)}

## Data Cleaning & Preprocessing
1. **Duplicates:** Identified and removed {raw_shape[0] - dedup_shape[0]} duplicate records.
2. **Missing Values:** Addressed missing profit records by imputing the median profit value.
3. **Date Conversion:** Parsed dates to extract engineered temporal features: `Order Year`, `Order Month`, `Order Day`, and `Shipping Days`.
4. **Encoding:** Categorical attributes like Category, Region, and Shipping Mode were label-encoded for the modeling pipeline.

## EDA Findings
### Summary Statistics
```
{eda_res['summary_stats']}
```

### Key Insights
- **Sales Distribution:** Shows a right-skewed distribution where the majority of transactions are of low-to-moderate values, with a few high-value exceptions.
- **Top Performer:** Technology leads category sales, while office supplies generate high transaction volumes.
- **Correlation:** Strongest correlation exists between Sales and Profit, followed by Quantity. Discount values show negative or minimal direct linear relationship to profitability.

## Model Performance
A Random Forest Regressor was successfully trained to forecast sales metrics based on transactional variables.
- **Mean Absolute Error (MAE):** {metrics['mae']:.2f}
- **Root Mean Squared Error (RMSE):** {metrics['rmse']:.2f}
- **R² Score:** {metrics['r2']:.4f}

### Feature Importance Top 5
{chr(10).join([f"- **{name}:** {importance:.4f}" for name, importance in metrics['feature_importance'][:5]])}

## Business Recommendations
1. **Optimize Discount Strategies:** Since discounts exhibit lower correlation with direct profit gains, optimize high discount rates to avoid margin erosion.
2. **Inventory Planning:** Focus stock allocations on high-performing sub-categories under the Technology and Furniture lines to maximize revenue.
3. **Logistics & Delivery:** Optimize delivery speeds for regions with longer shipping durations to enhance customer satisfaction.
"""
    
    with open(os.path.join('reports', 'Business_Report.md'), 'w') as f:
        f.write(report_content)
        
    print("Project executed successfully! Model and outputs saved.")

if __name__ == '__main__':
    main()
