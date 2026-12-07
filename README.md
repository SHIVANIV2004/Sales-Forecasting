# Sales-Forecasting
A machine learning project that predicts item-level sales for retail outlets (Item_Outlet_Sales) using product and store attributes. The notebook covers the full workflow: data cleaning, exploratory analysis, feature engineering, and a comparison of seven regression models.

Dataset

BigMart-style retail sales data, loaded from Train.csv and Test.csv.

File	Rows	Columns
Train	8,523	12 (includes target Item_Outlet_Sales)
Test	5,681	11

Main features: Item_Weight, Item_Fat_Content, Item_Visibility, Item_Type, Item_MRP, Outlet_Identifier, Outlet_Establishment_Year, Outlet_Size, Outlet_Location_Type, Outlet_Type.

Workflow
Exploratory data analysis: sales distribution (skewness 1.18), scatter plots against price, weight and visibility, box plots by item type, outlet and outlet size, correlation heatmap, pairplot.
Data cleaning
Standardised inconsistent labels in Item_Fat_Content (LF, low fat, reg, etc.) into two classes using lowercasing and fuzzy matching (fuzzywuzzy).
Replaced zero Item_Visibility values (526 rows) with each product's average visibility.
Handled missing values in Item_Weight (17%) and Outlet_Size (28%) with KNNImputer, and visualised the gaps with missingno.
Feature engineering
Encoded Outlet_Size as an ordinal (Small = 0, Medium = 1, High = 2).
Created Item_Type_Combined (Food / Non-consumable / Daily) from the item identifier prefix.
One-hot encoded the remaining categorical features.
Modelling: 80/20 train-validation split, evaluated with RMSE.
Results
Rank	Model	RMSE (lower is better)
1	XGBoost	1110.07
2	Linear Regression	1141.27
3	Random Forest	1154.05
4	KNN	1224.46
5	Stacking Regressor (Ridge + LinearSVR, RF meta-model)	1260.65
6	SVM (LinearSVR)	1279.37
7	Decision Tree	1568.21

XGBoost gave the lowest validation error of the seven models.

Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, seaborn, matplotlib, Plotly Express, fuzzywuzzy, missingno.

How to Run

The notebook was written in Google Colab and reads data from Google Drive.

Download the dataset and place Train.csv and Test.csv in a folder.
Open sales (1).ipynb in Colab or Jupyter.
Install the dependencies:
bash
pip install pandas numpy scikit-learn xgboost seaborn matplotlib plotly_express fuzzywuzzy missingno chardet scipy
Update the file paths in the data-loading cell:
python
train = pd.read_csv("Train.csv")
test = pd.read_csv("Test.csv")

If you run locally, also remove the google.colab / drive.mount cell. 5. Run all cells.

Possible Improvements
Tune hyperparameters for XGBoost and Random Forest (for example with GridSearchCV), since XGBoost here uses only 10 trees.
Use cross-validation instead of a single train/test split.
Add feature importance analysis.
Fit imputers on training data only and reuse them on the test data.
Author

Shivani (@SHIVANIV2004)
