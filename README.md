# cost-sensitive-fraud-detection

A machine learning project exploring cost-sensitive learning techniques for detecting fraudulent transactions in highly imbalanced datasets.

## Run the Streamlit demo

Use Python 3.11 or newer. From the repository root, run:

~~~bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
~~~

Open the local URL printed by Streamlit. The saved XGBoost model and 16 examples come from the project's held-out synthetic transactions, so the demo can run directly from the checkout.

- **Transaction review** scores an example, compares its score with the validation cutoff, and shows the feature contributions.
- **Model performance** shows the test metrics, decision counts, and estimated cost relative to approve-all and flag-all.
- **Score a CSV** accepts the same engineered feature columns as the downloadable example CSV.

## Reproduce the model in Colab

Open [Credit_Card_Fraud_Detection_Colab.ipynb](Credit_Card_Fraud_Detection_Colab.ipynb) in Colab. Add the two [Kaggle CSVs](https://www.kaggle.com/datasets/kartik2112/fraud-detection) to **MyDrive → ML dataset**. Use a CPU runtime and select **Runtime → Run all**. The notebook fits the encoders and models on older transactions, selects the threshold on validation data, and evaluates on the later test file. Its export cell writes the model and demo inputs to app/artifacts.

Sparkov simulates the transactions. The metrics describe this dataset, and the dollar costs use the notebook's assumed false-alarm price.
