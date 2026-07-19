import os
import pandas as pd
import numpy as np

def generate_mock_data(filepath):
    """Generates synthetic Superstore sales dataset if not present."""
    np.random.seed(42)
    n_rows = 1000
    
    categories = ['Furniture', 'Office Supplies', 'Technology']
    sub_categories = {
        'Furniture': ['Chairs', 'Tables', 'Bookcases', 'Furnishings'],
        'Office Supplies': ['Paper', 'Binders', 'Art', 'Fasteners', 'Envelopes'],
        'Technology': ['Phones', 'Accessories', 'Copiers', 'Machines']
    }
    ship_modes = ['Second Class', 'Standard Class', 'First Class', 'Same Day']
    segments = ['Consumer', 'Corporate', 'Home Office']
    regions = ['East', 'West', 'Central', 'South']
    cities = ['New York City', 'Los Angeles', 'Chicago', 'Houston', 'Philadelphia']
    states = ['New York', 'California', 'Illinois', 'Texas', 'Pennsylvania']
    
    order_dates = pd.date_range(start='2022-01-01', end='2025-12-31', periods=n_rows)
    
    data = []
    for i in range(n_rows):
        cat = np.random.choice(categories)
        sub_cat = np.random.choice(sub_categories[cat])
        ship_mode = np.random.choice(ship_modes)
        segment = np.random.choice(segments)
        region_idx = np.random.randint(0, 4)
        region = regions[region_idx]
        city = cities[region_idx]
        state = states[region_idx]
        
        qty = np.random.randint(1, 10)
        discount = np.random.choice([0.0, 0.1, 0.2, 0.3, 0.5])
        
        base_price = {'Furniture': 150, 'Office Supplies': 20, 'Technology': 300}[cat]
        sales = round((base_price * qty) * (1 - discount) + np.random.normal(0, 10), 2)
        sales = max(5.0, sales)
        
        profit = round(sales * np.random.uniform(-0.2, 0.4), 2)
        
        order_date = order_dates[i]
        ship_days = np.random.randint(1, 7)
        ship_date = order_date + pd.Timedelta(days=ship_days)
        
        data.append({
            'Row ID': i + 1,
            'Order ID': f'CA-2024-{100000 + i}',
            'Order Date': order_date.strftime('%Y-%m-%d'),
            'Ship Date': ship_date.strftime('%Y-%m-%d'),
            'Ship Mode': ship_mode,
            'Customer ID': f'CS-{10000 + np.random.randint(0, 1000)}',
            'Segment': segment,
            'Country': 'United States',
            'City': city,
            'State': state,
            'Region': region,
            'Category': cat,
            'Sub-Category': sub_cat,
            'Sales': sales,
            'Quantity': qty,
            'Discount': discount,
            'Profit': profit
        })
        
    df = pd.DataFrame(data)
    
    # Inject some missing values and duplicates for cleaning demonstration
    df.loc[np.random.choice(df.index, 10), 'Profit'] = np.nan
    df = pd.concat([df, df.iloc[np.random.choice(df.index, 5)]], ignore_index=True)
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)

def preprocess_data(filepath):
    """Loads, cleans, and preproceses the sales dataset."""
    if not os.path.exists(filepath):
        generate_mock_data(filepath)
        
    df = pd.read_csv(filepath)
    
    # Save original shape for report
    raw_shape = df.shape
    
    # Remove duplicates
    df = df.drop_duplicates()
    dedup_shape = df.shape
    
    # Handle missing values
    df['Profit'] = df['Profit'].fillna(df['Profit'].median())
    
    # Convert date columns
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Ship Date'] = pd.to_datetime(df['Ship Date'])
    
    # Feature engineering
    df['Order Year'] = df['Order Date'].dt.year
    df['Order Month'] = df['Order Date'].dt.month
    df['Order Day'] = df['Order Date'].dt.day
    df['Shipping Days'] = (df['Ship Date'] - df['Order Date']).dt.days
    
    # Categorical encoding (Keep original categories for EDA, encode for modeling)
    encoded_df = df.copy()
    categorical_cols = ['Ship Mode', 'Segment', 'Region', 'Category', 'Sub-Category']
    
    # Store mappings for any reconstruction if needed
    for col in categorical_cols:
        encoded_df[col] = encoded_df[col].astype('category').cat.codes
        
    return df, encoded_df, raw_shape, dedup_shape
