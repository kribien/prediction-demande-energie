# Databricks notebook source
# MAGIC %sql
# MAGIC SELECT COUNT(*) as total_records,
# MAGIC        MIN(DateTime) as start_date,
# MAGIC        MAX(DateTime) as end_date
# MAGIC FROM default.power_consumption;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   ROUND(AVG(Temperature), 2) as avg_temp,
# MAGIC   ROUND(MIN(Temperature), 2) as min_temp,
# MAGIC   ROUND(MAX(Temperature), 2) as max_temp,
# MAGIC   ROUND(AVG(`Zone 1 Power Consumption`), 2) as avg_zone1,
# MAGIC   ROUND(AVG(`Zone 2  Power Consumption`), 2) as avg_zone2,
# MAGIC   ROUND(AVG(`Zone 3  Power Consumption`), 2) as avg_zone3
# MAGIC FROM power_consumption;

# COMMAND ----------

# MAGIC %md
# MAGIC Query consumption patterns by time
# MAGIC
# MAGIC Utility companies plan demand response events around peak hours. You need to find which hours of the day see the highest consumption so your model can leverage this pattern.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   HOUR(to_timestamp(DateTime, 'M/d/yyyy H:mm')) as hour_of_day,
# MAGIC   ROUND(AVG(`Zone 1 Power Consumption`), 2) as avg_consumption
# MAGIC FROM default.power_consumption
# MAGIC GROUP BY HOUR(to_timestamp(DateTime, 'M/d/yyyy H:mm'))
# MAGIC ORDER BY hour_of_day;

# COMMAND ----------

# MAGIC %md
# MAGIC Now find the individual records with the highest consumption to see what conditions produce extreme demand.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT DateTime, Temperature, Humidity, `Wind Speed`,
# MAGIC        `Zone 1 Power Consumption` as zone1_consumption
# MAGIC FROM default.power_consumption
# MAGIC ORDER BY `Zone 1 Power Consumption` DESC
# MAGIC LIMIT 10;

# COMMAND ----------

# MAGIC %md
# MAGIC What does this query do?
# MAGIC
# MAGIC
# MAGIC
# MAGIC
# MAGIC
# MAGIC ORDER BY ... DESC sorts all 52,417 records from highest to lowest consumption.
# MAGIC
# MAGIC
# MAGIC
# MAGIC LIMIT 10 returns only the top 10. Looking at the temperature and time of these extreme records reveals what conditions trigger peak demand.

# COMMAND ----------

# MAGIC %md
# MAGIC **Analyze the temperature-demand relationship**
# MAGIC
# MAGIC Utilities use temperature thresholds to trigger demand response events. This final query groups consumption into temperature buckets so you can see exactly how much power demand changes when it gets hot.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   CASE
# MAGIC     WHEN Temperature < 15 THEN 'Cold (< 15)'
# MAGIC     WHEN Temperature BETWEEN 15 AND 25 THEN 'Mild (15-25)'
# MAGIC     ELSE 'Hot (> 25)'
# MAGIC   END as temp_range,
# MAGIC   ROUND(AVG(`Zone 1 Power Consumption`), 2) as avg_consumption,
# MAGIC   COUNT(*) as num_records
# MAGIC FROM default.power_consumption
# MAGIC GROUP BY
# MAGIC   CASE
# MAGIC     WHEN Temperature < 15 THEN 'Cold (< 15)'
# MAGIC     WHEN Temperature BETWEEN 15 AND 25 THEN 'Mild (15-25)'
# MAGIC     ELSE 'Hot (> 25)'
# MAGIC   END
# MAGIC ORDER BY avg_consumption DESC;

# COMMAND ----------

# MAGIC %md
# MAGIC What does this query do?
# MAGIC
# MAGIC
# MAGIC
# MAGIC
# MAGIC
# MAGIC CASE WHEN creates three temperature buckets: Cold (below 15 degrees), Mild (15-25), and Hot (above 25).
# MAGIC
# MAGIC
# MAGIC
# MAGIC For each bucket, you get the average power consumption and the number of data points. This reveals whether hot weather drives higher demand.
# MAGIC
# MAGIC
# MAGIC
# MAGIC num_records confirms you have enough data in each bucket for the averages to be meaningful.

# COMMAND ----------

# MAGIC %md
# MAGIC ✨ Step #3
# MAGIC Engineer Features and Prepare the Model Data
# MAGIC
# MAGIC Load the data and engineer temporal features
# MAGIC
# MAGIC Your SQL cells queried the table directly in the Databricks lakehouse. Now you need to bring that same data into pandas so you can manipulate it with Python and feed it to a machine learning model.

# COMMAND ----------

# DBTITLE 1,Install seaborn
# MAGIC %pip install seaborn

# COMMAND ----------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# Load table into pandas
df = spark.table("default.power_consumption").toPandas()
print(f"Dataset shape: {df.shape}")

# Parse DateTime and extract temporal features
df['DateTime'] = pd.to_datetime(df['DateTime'])
df['hour'] = df['DateTime'].dt.hour
df['day_of_week'] = df['DateTime'].dt.dayofweek
df['month'] = df['DateTime'].dt.month
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

print(f"\nTemporal features added. Columns: {df.columns.tolist()}")
print(f"\nDate range: {df['DateTime'].min()} to {df['DateTime'].max()}")
df[['Temperature', 'Humidity', 'Wind Speed', 'Zone 1 Power Consumption']].describe()

# COMMAND ----------

# MAGIC %md
# MAGIC **What does this code do?**
# MAGIC
# MAGIC
# MAGIC
# MAGIC
# MAGIC
# MAGIC spark.table("default.power_consumption").toPandas() loads the table you uploaded earlier into a **pandas DataFrame**. This is the standard way to pull lakehouse data into Python in Databricks.
# MAGIC
# MAGIC
# MAGIC
# MAGIC The .dt accessor extracts components from the DateTime column. Each new column (hour, day_of_week, month, is_weekend) becomes a feature the model can learn from.
# MAGIC
# MAGIC
# MAGIC
# MAGIC is_weekend is a binary flag. It equals 1 if the day is Saturday or Sunday, 0 otherwise. This lets the model distinguish weekday from weekend consumption patterns.

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC **Define the feature matrix and split the data
# MAGIC **
# MAGIC
# MAGIC With temporal features engineered, you now need to tell the model which columns to use as inputs and which column to predict. Then you split the data so you can train on one portion and test on another.

# COMMAND ----------

feature_cols = [
    'Temperature', 'Humidity', 'Wind Speed',
    'general diffuse flows', 'diffuse flows',
    'hour', 'day_of_week', 'month', 'is_weekend'
]
target_col = 'Zone 1 Power Consumption'

X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"\nFeature matrix columns: {feature_cols}")

# COMMAND ----------

# MAGIC %md
# MAGIC What does this code do?
# MAGIC
# MAGIC
# MAGIC
# MAGIC
# MAGIC
# MAGIC feature_cols lists the 9 input columns the model will learn from. These include 5 weather measurements from the original dataset plus the 4 temporal features you just created.
# MAGIC
# MAGIC
# MAGIC
# MAGIC target_col is what the model will try to predict. Zone 1 Power Consumption represents one distribution zone's demand.
# MAGIC
# MAGIC
# MAGIC
# MAGIC train_test_split from scikit-learn randomly divides the data into 80% for training and 20% for testing. The random_state=42 makes the split reproducible so you get consistent results every run.

# COMMAND ----------

# MAGIC %md
# MAGIC 💡 **Why 80/20 for the split?**
# MAGIC
# MAGIC With 52,417 rows, an 80/20 split gives the model over 41,000 training examples to learn patterns from. The remaining 10,000+ test samples are enough to reliably measure prediction accuracy.
# MAGIC
# MAGIC The test set simulates "unseen" future data. If the model performs well on test data it never trained on, you can be confident it will generalize to real forecasting scenarios.

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC **Train and Evaluate the Random Forest Model**
# MAGIC Your features are defined and your data is split into training and test sets. Now comes the core of any data science project: training a model and measuring how well it performs.
# MAGIC
# MAGIC You'll train a Random Forest regression model on your 9 weather and temporal features. Then you'll evaluate its accuracy using three standard metrics that utility data science teams report on: MAE, RMSE, and R-squared.

# COMMAND ----------

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("Model Performance:")
print(f"  MAE:  {mae:.2f}")
print(f"  RMSE: {rmse:.2f}")
print(f"  R2:   {r2:.4f}")

# COMMAND ----------

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.3, s=10, color='steelblue')
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--', lw=2, label='Perfect Prediction'
)
plt.xlabel('Actual Power Consumption')
plt.ylabel('Predicted Power Consumption')
plt.title('Actual vs Predicted: Zone 1 Power Consumption')
plt.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC **🚀 Step #5
# MAGIC Visualize Insights and Deliver Business Recommendations**
# MAGIC Your model is trained and the numbers look promising. But raw metrics like MAE and R-squared only tell part of the story.
# MAGIC
# MAGIC A utility program manager does not read Python output. They need clear visualizations showing which factors matter most and concrete recommendations for when to trigger demand response events. In this step, you will create those visualizations and translate your model's findings into actionable business guidance.

# COMMAND ----------

# Extract feature importances from the trained model
importances = rf_model.feature_importances_
feature_importance_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': importances
}).sort_values('importance', ascending=False)

# Create horizontal bar chart showing each feature's contribution
plt.figure(figsize=(10, 6))
sns.barplot(
    data=feature_importance_df,
    x='importance', y='feature',
    palette='viridis'
)
plt.title('Feature Importance for Power Consumption Prediction')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()

# Print the top 3 features numerically
print("\nTop 3 most important features:")
for i, row in feature_importance_df.head(3).iterrows():
    print(f"  {row['feature']}: {row['importance']:.4f}")

# COMMAND ----------

# Calculate average consumption for each hour across all days
hourly_avg = df.groupby('hour')[target_col].mean()

# Plot the daily demand curve
plt.figure(figsize=(10, 5))
plt.plot(hourly_avg.index, hourly_avg.values, marker='o', linewidth=2, color='darkorange')
plt.xlabel('Hour of Day')
plt.ylabel('Average Power Consumption')
plt.title('Average Hourly Power Consumption Pattern (Zone 1)')
plt.xticks(range(0, 24))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# COMMAND ----------

# Generate actionable business recommendations from model findings
print("=" * 60)
print("BUSINESS RECOMMENDATIONS FOR DEMAND RESPONSE PROGRAM")
print("=" * 60)

# 1. Identify the 5 highest-demand hours
peak_hours = hourly_avg.nlargest(5).index.tolist()
print(f"\n1. PEAK DEMAND HOURS: {sorted(peak_hours)}")
print(f"   Schedule demand response events during hours")
print(f"   {sorted(peak_hours)} when consumption is highest.")

# 2. Find the temperature threshold where consumption spikes
temp_threshold = df['Temperature'].quantile(0.9)
high_temp_mask = df['Temperature'] > temp_threshold
avg_high_temp = df.loc[high_temp_mask, target_col].mean()
avg_normal = df.loc[~high_temp_mask, target_col].mean()
pct_increase = ((avg_high_temp - avg_normal) / avg_normal) * 100

print(f"\n2. TEMPERATURE TRIGGER: {temp_threshold:.1f} degrees")
print(f"   When temperature exceeds {temp_threshold:.1f}, consumption")
print(f"   increases by {pct_increase:.1f}% on average.")
print(f"   Pre-trigger demand response when forecasted temperature")
print(f"   exceeds this threshold.")

# 3. Compare weekday vs weekend consumption
weekend_avg = df[df['is_weekend'] == 1][target_col].mean()
weekday_avg = df[df['is_weekend'] == 0][target_col].mean()
higher_period = 'weekdays' if weekday_avg > weekend_avg else 'weekends'

print(f"\n3. WEEKDAY vs WEEKEND CONSUMPTION:")
print(f"   Weekday average: {weekday_avg:,.0f}")
print(f"   Weekend average: {weekend_avg:,.0f}")
print(f"   Focus demand response resources on {higher_period}.")

# 4. Report model confidence and primary drivers
print(f"\n4. MODEL CONFIDENCE: R2 = {r2:.4f}")
print(f"   The model explains {r2*100:.1f}% of consumption variance.")
print(f"   Primary drivers: {feature_importance_df.iloc[0]['feature']}")
print(f"   and {feature_importance_df.iloc[1]['feature']}.")
print(f"\n" + "=" * 60)