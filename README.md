# Palays & Corns — Inventory Analytics Website

A Streamlit web application based on the Palays-And-Corns project notebook.

## Features
- Dashboard and inventory summary
- CSV upload and raw CSV URL loading
- Searchable/filterable inventory table
- Descriptive analytics: yearly trends, sector distribution, monthly patterns, January-vs-July comparison
- Regression models: Linear Regression, Decision Tree, Random Forest, Gradient Boosting
- Classification models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, Naive Bayes
- Model metrics and confusion matrix
- CSV export

## Requirements
- Python 3.10 or newer
- Internet connection for first-time package installation
- The project CSV file: `Rice and Corn- Monthly Total Stocks Inventory by Sector (1).csv`

## Installation on Windows
1. Extract `Palays_And_Corns_Website.zip`.
2. Open the extracted folder.
3. Open Command Prompt in that folder.
4. Create a virtual environment (recommended):

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

5. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

6. Start the website:

   ```bash
   streamlit run app.py
   ```

7. Streamlit will open the site in your browser. If it does not, open the local URL printed in the terminal (usually `http://localhost:8501`).

## Load your dataset
In the left sidebar:
- Upload the CSV file, OR
- Expand **Dataset source** and paste a direct HTTPS raw-CSV URL.

The app expects these columns:
`Sector, Year, January, February, March, April, May, June, July, August, September, October, November, December`

The original notebook reads the CSV after skipping its first title row. The app attempts both normal and title-row CSV formats.

## Important notes
- The GitHub repository could not be fetched in the build environment. No inventory values have been fabricated or bundled as real data. Upload the original CSV from the repository.
- If your repository is public, open the CSV in GitHub, select **Raw**, and copy the raw-file URL into the app.
- If the repository is private, use the CSV file from your own downloaded project folder.
- This project is an analytics and educational prediction tool, not an official government forecasting system.

## Project structure
```text
Palays_And_Corns_Website/
├── app.py
├── requirements.txt
├── README.md
└── .streamlit/
    └── config.toml
```
