# House Price Prediction System

## Project Overview
A beginner-friendly machine learning project that predicts median house value from demographic, housing, and geographic features.

## Dataset
This project uses the **California Housing regression dataset** loaded directly through `scikit-learn`. It contains 20,640 samples and 8 input features. The target is the average house value expressed in units of $100,000.

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit

## Machine Learning Workflow
1. Load the dataset.
2. Inspect the data.
3. Split the data into training and testing sets.
4. Train a Random Forest Regressor.
5. Evaluate using MAE, RMSE and R².
6. Save the trained model.
7. Optionally use the Streamlit interface for individual predictions.

## Files
- `train_model.py` — trains and evaluates the model.
- `app.py` — optional interactive prediction interface.
- `requirements.txt` — required Python packages.
- `house_price_prediction.ipynb` — report/demo notebook.

## How to Run

### Google Colab / Jupyter
Open `house_price_prediction.ipynb` and run the cells from top to bottom.

### Local Python
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Evaluation
The program calculates:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The exact values should be taken from the run output and used in the final report.

## Important
Do not invent model scores in the report. Run the notebook/script and use the actual displayed results.
