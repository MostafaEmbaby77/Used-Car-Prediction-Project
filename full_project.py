# ==========================================
# 1. Required Libraries
# ==========================================
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ==========================================
# 2. Load and Explore the Dataset
# ==========================================
data_unclean = pd.read_csv("Car details v3.csv")

print("Shape:", data_unclean.shape)
print(data_unclean.head())
print(data_unclean.sample(10, random_state=42))
data_unclean.info()
print(data_unclean.describe())

# ==========================================
# 3. Clean the Dataset
# ==========================================
print("Missing values:")
print(data_unclean.isnull().sum())
print("Duplicate rows:", data_unclean.duplicated().sum())

df = data_unclean.drop_duplicates().copy()

# 23.4 kmpl -> 23.4
for col in ["mileage", "engine", "max_power"]:
    df[col] = pd.to_numeric(df[col].str.split().str[0], errors="coerce")

df["mileage"] = df["mileage"].replace(0, np.nan)  # 0 is not a real value
df = df.drop(columns="torque")  # mixed formats and units
df = df.dropna()


def iqr_limits(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def count_outliers(series):
    lower, upper = iqr_limits(series)
    return ((series < lower) | (series > upper)).sum()


# Outliers: detect (IQR) then cap
for col in ["selling_price", "km_driven"]:
    print(col, "outliers:", count_outliers(df[col]))
    df[col] = df[col].clip(*iqr_limits(df[col]))

df = df.drop_duplicates()  # capping can create identical rows
df["brand"] = df["name"].str.split().str[0]

print("Clean shape:", df.shape)
print("Remaining missing values:", df.isnull().sum().sum())

# ==========================================
# 4. Visualization (Before / After, Feature vs. Target)
# ==========================================
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for row, (label, d) in enumerate([("Raw", data_unclean), ("Cleaned", df)]):
    missing = d.isnull().sum()
    axes[row, 0].bar(missing.index, missing.values, color="tomato")
    axes[row, 0].set_ylim(0, 250)
    axes[row, 0].tick_params(axis="x", rotation=90)
    axes[row, 0].set_title(f"Missing Values ({label})")

    axes[row, 1].bar(["Duplicates"], [d.duplicated().sum()])
    axes[row, 1].set_ylim(0, 1300)
    axes[row, 1].set_title(f"Duplicates ({label}): {d.duplicated().sum()}")
    
    for i, col in [(2, "selling_price"), (3, "km_driven")]:
        axes[row, i].boxplot(d[col])
        axes[row, i].set_title(f"{col} ({label})")
        axes[row, i].set_xlabel(f"Outliers: {count_outliers(d[col])}")
plt.tight_layout()
plt.show()

sns.scatterplot(data=df, x="year", y="selling_price", alpha=0.4)
plt.title("Year vs. Selling Price")
plt.show()

# ==========================================
# 5. Correlation Heatmap
# ==========================================
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=False, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation")
plt.tight_layout()
plt.show()

# ==========================================
# 6. Choose Features and Split
# ==========================================
numeric = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
categorical = ["brand", "fuel", "seller_type", "transmission", "owner"]

X = df[numeric + categorical]
y = df["selling_price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ==========================================
# 7. Models and Training
# ==========================================
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}
folds = KFold(n_splits=5, shuffle=True, random_state=42)
pipes, cv_scores = {}, {}

for name, regressor in models.items():
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    pipes[name] = Pipeline([("preprocess", preprocess), ("regressor", regressor)])
    cv_scores[name] = cross_val_score(
        pipes[name], X_train, y_train, cv=folds, scoring="r2"
    ).mean()
    pipes[name].fit(X_train, y_train)

best = max(cv_scores, key=cv_scores.get)  # chosen without the test set

# ==========================================
# 8. Predict and Compare
# ==========================================
predictions = {name: pipe.predict(X_test) for name, pipe in pipes.items()}
y_pred = predictions[best]

comparison = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred.round()})
print(comparison.head(10))

# ==========================================
# 9. Evaluation Metrics and Discussion
# ==========================================
results = pd.DataFrame({
    name: {
        "CV R2": cv_scores[name],
        "Train R2": r2_score(y_train, pipes[name].predict(X_train)),
        "Test R2": r2_score(y_test, pred),
        "MAE": mean_absolute_error(y_test, pred),
        "MSE": mean_squared_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
    }
    for name, pred in predictions.items()
}).T
print(results.round(3).to_string())

b = results.loc[best]
print(f"\nBest model: {best}")
print(f"It explains {b['Test R2']:.1%} of the price variation on unseen data.")
print(f"Average error (MAE): {b['MAE']:,.0f}")
print(f"Train R2 - Test R2 = {b['Train R2'] - b['Test R2']:.3f} (some overfitting if large)")
print("Limitations: the price was capped, and capping was done before the split.")

# ==========================================
# 10. Actual vs. Predicted Visualization
# ==========================================
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, s=10, alpha=0.5)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(f"Actual vs. Predicted ({best})")

limits = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(limits, limits, "r--")
plt.show()
