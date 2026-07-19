import pandas as pd

def run_eda(df):
    """Generates summary statistics and correlation analysis."""
    numeric_cols = ['Sales', 'Quantity', 'Discount', 'Profit', 'Shipping Days', 'Order Year', 'Order Month']
    
    summary_stats = df[numeric_cols].describe().to_string()
    
    corr_matrix = df[numeric_cols].corr()
    
    category_summary = df.groupby('Category')[['Sales', 'Profit']].sum().reset_index()
    region_summary = df.groupby('Region')[['Sales', 'Profit']].sum().reset_index()
    
    return {
        'summary_stats': summary_stats,
        'corr_matrix': corr_matrix,
        'category_summary': category_summary,
        'region_summary': region_summary
    }
