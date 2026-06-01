# CMLP021 – AQI Prediction

## Repository Name
`aqi-prediction-ml`

## Dataset
Kaggle Dataset: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

## Project Objective

Develop a Machine Learning model to predict Air Quality Index (AQI) values using environmental and pollution-related parameters to support environmental monitoring, public health awareness, and air quality forecasting.

---

## Milestone 1: Project Setup and Dataset Preparation

### Tasks
- Create GitHub repository structure
- Create a `data/` folder for dataset storage
- Download air quality dataset from Kaggle
- Place dataset files inside the `data/` folder
- Organize project folders and files
- Install required Python libraries
- Configure development environment
- Explore dataset structure and pollutant attributes
- Define project workflow and objectives

### Deliverable
Project environment configured and dataset prepared inside the `data/` folder.

---

## Milestone 2: Data Preprocessing and Exploratory Analysis

### Tasks
- Load dataset from the `data/` folder into Python
- Handle missing and duplicate records
- Normalize numerical feature values
- Perform feature engineering
- Conduct exploratory data analysis (EDA)
- Visualize AQI trends and pollution patterns
- Analyze pollutant relationships and environmental factors
- Split dataset into training and testing datasets

### Deliverable
Processed dataset ready for model training.

---

## Milestone 3: Model Development and Training

### Tasks
- Select prediction algorithm (Random Forest, XGBoost, Linear Regression, or LSTM)
- Configure model parameters
- Train AQI prediction model
- Monitor training performance
- Perform hyperparameter tuning
- Save trained model checkpoints
- Compare model performance iterations
- Improve prediction accuracy

### Deliverable
Trained AQI prediction model.

---

## Milestone 4: Model Evaluation and Results Analysis

### Tasks
- Evaluate model performance
- Calculate MAE (Mean Absolute Error)
- Calculate RMSE (Root Mean Square Error)
- Measure R² score
- Compare predicted vs actual AQI values
- Visualize forecasting performance
- Identify model limitations
- Document findings and observations
- Update README documentation

### Deliverable
Final AQI prediction system with performance evaluation.

---

## Expected Outcome

Develop an AI-powered AQI prediction system capable of forecasting air quality conditions and supporting environmental decision-making.

---

## Technologies Used

- Python
- Scikit-learn
- TensorFlow / PyTorch
- Pandas
- NumPy
- XGBoost
- Matplotlib
- Seaborn
- Jupyter Notebook

---

## Project Structure

```text
aqi-prediction-ml/
│
├── data/
│   └── air_quality_dataset.csv
│
├── notebooks/
├── models/
├── results/
├── src/
├── requirements.txt
├── README.md
└── main.py
```

---

## Future Improvements

- Improve AQI forecasting accuracy
- Integrate real-time environmental sensor data
- Add weather-based prediction factors
- Optimize time-series forecasting models
- Deploy as an environmental monitoring application
