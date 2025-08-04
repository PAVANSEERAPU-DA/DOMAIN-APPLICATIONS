
# Uber Fare Prediction using TabNet

This project aims to predict Uber fare amounts based on trip data using a TabNet model. The entire workflow, from data cleaning and feature engineering to model training and evaluation, is contained within the `CODE.ipynb` Jupyter Notebook.

## 📝 Overview

The core task is a regression problem where the model learns to predict the `fare_amount` for an Uber trip given various features like pickup/dropoff locations, time of day, and passenger count. The project utilizes the `pytorch-tabnet` library, a deep learning model specifically designed for tabular data, to achieve high predictive accuracy.

## 📊 Dataset

The model is trained on the `uber.csv` dataset, which contains the following initial features:

  - **key**: A unique identifier for each trip.
  - **fare\_amount**: The target variable (cost of the ride).
  - **pickup\_datetime**: The timestamp of the ride's start.
  - **pickup\_longitude**: Longitude of the pickup location.
  - **pickup\_latitude**: Latitude of the pickup location.
  - **dropoff\_longitude**: Longitude of the dropoff location.
  - **dropoff\_latitude**: Latitude of the dropoff location.
  - **passenger\_count**: The number of passengers in the ride.

## 🤖 Methodology

The project follows a structured machine learning pipeline:

### 1\. Data Cleaning and Preprocessing

  - **Handling Missing Values**: Trips with missing data (e.g., `dropoff_longitude` or `dropoff_latitude`) were removed.
  - **Dropping Irrelevant Columns**: The `Unnamed: 0` and `key` columns were dropped as they provide no predictive value.
  - **Filtering Invalid Data**: The dataset was rigorously cleaned by removing illogical or outlier data points, including:
      - Trips with non-positive fare amounts.
      - Trips with coordinates outside the valid GPS range (-90 to 90 for latitude, -180 to 180 for longitude).
      - Trips with a calculated travel distance of zero or less.
      - Trips with a passenger count less than 1 or greater than 6.
      - Trips with identical pickup and dropoff coordinates.
      - Unrealistic long-distance trips (over 100 miles).

### 2\. Feature Engineering

New, more informative features were created to improve model performance:

  - **`Calculated_Distance`**: The geographical distance between the pickup and dropoff points was calculated in miles using the **Haversine formula**. This turned out to be the most important feature for prediction.
  - **Time-Based Features**: The `pickup_datetime` column was broken down to extract:
      - `pickup_year`, `pickup_month`, `pickup_day`, `pickup_hour`
  - **Categorical Time Features**: Further features were engineered to capture temporal patterns:
      - **`time_of_day`**: Categorized as morning, afternoon, evening, night, or midnight.
      - **`rush_hour`**: A binary flag for weekday morning (7-9 AM) and evening (4-7 PM) rush hours.
      - **`is_weekend`**: A binary flag to indicate if the trip occurred on a Saturday or Sunday.
  - **Label Encoding**: Categorical features (`time_of_day`, `pickup_dayofweek`) were converted to numerical format using `LabelEncoder`.

### 3\. Modeling

  - **Model Selection**: A `TabNetRegressor` was chosen for this task. TabNet is a deep learning model that uses sequential attention to choose which features to reason from at each decision step, enabling interpretability and efficient learning.
  - **Training**:
      - The data was split into an 80% training set and a 20% test set.
      - The model was trained with a `patience` of 10 for early stopping to prevent overfitting.
      - The model's performance was monitored using the root mean squared error (`rmse`) on the validation set.

## 📈 Results

The trained TabNet model performed well on the unseen test data.

  - **Root Mean Squared Error (RMSE)**: **4.18**
  - **R² Score**: **0.8042**

An R² score of 0.8042 indicates that the model can explain over 80% of the variance in the Uber fare amounts, which is a strong result.

### Feature Importance

The feature importance plot from the TabNet model highlights the key drivers of Uber fare prices.

*(Note: To generate this image yourself, run the `CODE.ipynb` notebook. You can then save the output and add it to your repository.)*

As expected, **`Calculated_Distance`** is the most influential feature, followed by the **`pickup_year`** and **`pickup_hour`**.

## 🚀 How to Run

To replicate this project on your local machine, follow these steps:

**1. Clone the Repository**

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

**2. Install Dependencies**
It is recommended to use a virtual environment.

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```

Install the required packages using the provided `requirements.txt` file.

```bash
pip install -r requirements.txt
```

**3. Place the Dataset**
Download the `uber.csv` dataset and place it in the root directory of the project.

**4. Run the Jupyter Notebook**
Launch Jupyter Notebook and open `CODE.ipynb`.

```bash
jupyter notebook CODE.ipynb
```

You can then run the cells sequentially to see the entire process and results.

## 🛠 Requirements

The project was built using Python 3. The main libraries required are listed below and can be installed from `requirements.txt`.

  - `pandas`
  - `numpy`
  - `matplotlib`
  - `scikit-learn`
  - `xgboost`
  - `pytorch-tabnet`
  - `torch`
