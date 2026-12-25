# Car Price Prediction — Data Science & Machine Learning Project

An end-to-end machine learning project that cleans, analyzes, visualizes, and predicts used car selling prices using the **Car details v3.csv** dataset. It includes both a complete ML pipeline (`full_project.py`) and an interactive dark-themed desktop GUI (`gui_full.py`) built with Tkinter.

---

## Features

- **Data Exploration & Cleaning:** Removes duplicate rows, parses numeric values from text columns (`mileage`, `engine`, `max_power`), replaces invalid zero mileage values, drops inconsistent columns (`torque`), handles missing values, extracts car `brand`, and caps outliers using the IQR method.
- **Visualizations:**
  - Before vs. After cleaning comparison (missing values, duplicates, and boxplots with outlier counts for `selling_price` and `km_driven`).
  - Scatter plot of `year` vs. `selling_price`.
  - Feature correlation heatmap.
  - Actual vs. Predicted price plot for the best model.
- **Model Training & Comparison:** Trains and compares three regression models using `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and 5-fold cross-validation:
  - Linear Regression
  - Decision Tree Regressor (`max_depth=10`)
  - Random Forest Regressor (`n_estimators=200`)
- **Evaluation Metrics:** Reports CV R², Train R², Test R², MAE, MSE, and RMSE, automatically selecting the best model based on cross-validation R².
- **Interactive Desktop GUI (`gui_full.py`):** Dark blue themed Tkinter interface with dedicated tabs for Raw Data, Cleaning summary, all 4 visualizations, Evaluation tables, and a live **Predict** tab to estimate car prices from custom inputs.

---

## Project Structure

```text
├── Car details v3.csv   # Dataset file (required in the same directory)
├── full_project.py      # Data cleaning, EDA, model training, and evaluation
├── gui_full.py          # Tkinter desktop GUI integrating plots, tables, and prediction
└── README.md            # Project documentation
```

---

## Requirements

Make sure you have Python 3 installed along with the following libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

*(Tkinter is included with standard Python installations.)*

---

## How to Run

1. Place `Car details v3.csv` in the same folder as the Python scripts.
2. Run the ML pipeline directly in the terminal/console:
   ```bash
   python full_project.py
   ```
3. Or launch the interactive desktop GUI:
   ```bash
   python gui_full.py
   ```

---

## Features Used

- **Numeric:** `year`, `km_driven`, `mileage`, `engine`, `max_power`, `seats`
- **Categorical:** `brand`, `fuel`, `seller_type`, `transmission`, `owner`
- **Target:** `selling_price`

---

## Limitations

- `selling_price` and `km_driven` were capped using the IQR method.
- Outlier capping was performed **before** the train/test split, which introduces slight data leakage.

---

## Author

- **Mostafa Embaby** — Computer Science (Machine Learning), Monufia National University  
  Email: `fawzymostafa646@gmail.com`
