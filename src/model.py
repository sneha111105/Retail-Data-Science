import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def train_and_evaluate(encoded_df, model_dir='models'):
    """Trains a Random Forest regressor to predict Sales and evaluates performance."""
    os.makedirs(model_dir, exist_ok=True)
    
    features = [
        'Ship Mode', 'Segment', 'Region', 'Category', 'Sub-Category', 
        'Quantity', 'Discount', 'Profit', 'Order Year', 'Order Month', 
        'Order Day', 'Shipping Days'
    ]
    
    X = encoded_df[features]
    y = encoded_df['Sales']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # Save model
    model_path = os.path.join(model_dir, 'sales_model.pkl')
    joblib.dump(model, model_path)
    
    # Get feature importances
    importances = model.feature_importances_
    feature_imp = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'feature_importance': feature_imp,
        'model_path': model_path
    }
