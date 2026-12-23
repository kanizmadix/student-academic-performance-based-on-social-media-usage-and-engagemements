import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def prepare():
    df = pd.read_csv(Path(__file__).with_name("data.csv"))
    frequency = {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Always": 4}
    df["Frequency of Procrastination"] = df["Frequency of Procrastination"].map(frequency)
    # Convert 'Time Spent' to numeric
    time_spent_map = {'Less than 1 hour': 0.5, '1-2 hours': 1.5, '3-4 hours': 3.5, '5-6 hours': 5.5, 'More than 6 hours': 7}
    df['Time Spent'] = df['Time Spent'].map(time_spent_map)

    # Convert 'Duration of Breaks' to numeric
    duration_map = {'Less than 5 minutes': 2.5, '5-10 minutes': 7.5, '10-20 minutes': 15, '20-30 minutes': 25, 'More than 30 minutes': 35}
    df['Duration of Breaks'] = df['Duration of Breaks'].map(duration_map)

    # Convert 'Affects academic performance' to numeric
    performance_map = {'Not at all': 0, 'Slightly': 1, 'Moderately': 2, 'Significantly': 3, 'Extremely': 4}
    df['Affects academic performance'] = df['Affects academic performance'].map(performance_map)

    if df[["Time Spent", "Duration of Breaks", "Frequency of Procrastination",
           "Affects academic performance"]].isna().any().any():
        raise ValueError("Missing or unknown survey category")
    return df


def strategies(df):
    return df.groupby("Strategies used")["Affects academic performance"].agg(["mean", "size"])


if __name__ == "__main__":
    df = prepare()
    # Select features for correlation analysis
    features = ['Time Spent', 'Duration of Breaks', 'Frequency of Procrastination', 'Affects academic performance']
    correlation_matrix = df[features].corr()

    # Visualization: Correlation Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, center=0)
    plt.title('Correlation Heatmap of Key Factors')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png')
    plt.close()

    # Prepare data for predictive modeling
    X = df[['Time Spent', 'Duration of Breaks', 'Frequency of Procrastination']]
    y = df['Affects academic performance']

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train a Random Forest model
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    # Make predictions
    y_pred = rf_model.predict(X_test)

    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Mean Squared Error: {mse}")
    print(f"R-squared Score: {r2}")

    # Feature importance
    feature_importance = pd.DataFrame({'feature': X.columns, 'importance': rf_model.feature_importances_})
    feature_importance = feature_importance.sort_values('importance', ascending=False)

    # Visualization: Feature Importance
    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=feature_importance)
    plt.title('Feature Importance for Predicting Academic Performance Impact')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()

    # Visualization: Scatter plot of Time Spent vs Academic Performance Impact
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Time Spent', y='Affects academic performance', data=df)
    plt.title('Time Spent on Social Media vs Academic Performance Impact')
    plt.tight_layout()
    plt.savefig('time_spent_vs_performance.png')
    plt.close()

    baseline = DummyRegressor().fit(X_train, y_train)
    print("Training mean baseline MSE", mean_squared_error(y_test, baseline.predict(X_test)))
    print("Reported impact by strategy")
    print(strategies(df))
