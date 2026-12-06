# Shop Smart: E-Commerce Purchase Intent Prediction

A machine learning mini-project built as part of a coursework assignment to predict whether an online shopping session will end in a purchase (`Revenue`). The model uses a **Scikit-Learn Pipeline** combining automated feature preprocessing with a balanced **Decision Tree Classifier**.

## Dataset Overview
* **Source File:** `shop_smart_ecommerce.csv`
* **Dimensions:** 12,330 user sessions across 18 features
* **Target Variable:** `Revenue` (converted from boolean to binary `0` / `1`)
* **Features:**
  * **Numerical (14 features):** `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`
  * **Categorical (2 features):** `Month`, `VisitorType`

## Methodology & Pipeline Architecture
1. **Train-Test Split:** Stratified 80/20 split (`random_state=42`) to preserve class proportions across training (`9,864` rows) and testing (`2,466` rows) sets.
2. **Preprocessing (`ColumnTransformer`):**
   * `StandardScaler` applied to numerical features.
   * `OneHotEncoder(handle_unknown="ignore")` applied to categorical features.
3. **Model (`DecisionTreeClassifier`):**
   * Configured with `max_depth=6`, `min_samples_leaf=30`, and `class_weight="balanced"` to prevent overfitting and handle class imbalance in purchase conversions.

## Model Evaluation (Test Set)
* **Overall Accuracy:** 85%
* **F1 Score (Purchase Class `1`):** 0.63
* **Recall (Purchase Class `1`):** 0.83
* **Precision (Purchase Class `1`):** 0.50

### Confusion Matrix
| | Predicted: No Purchase (`0`) | Predicted: Purchase (`1`) |
| :--- | :---: | :---: |
| **Actual: No Purchase (`0`)** | 1,771 | 313 |
| **Actual: Purchase (`1`)** | 64 | 318 |

## Tech Stack
* Python 3
* pandas
* scikit-learn
* Jupyter Notebook (`shop_smart_DT.ipynb`)

## How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/shop-smart-purchase-prediction.git
   cd shop-smart-purchase-prediction
