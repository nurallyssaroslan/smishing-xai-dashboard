# Explainable SMS Smishing Detection: prototype dashboard

Final year project, Nur Allyssa binti Roslan Sah (BI23110337), Faculty of Computing and Informatics, Universiti Malaysia Sabah.
Supervisor: Prof. Ts. Dr. Rayner Alfred.

The dashboard shows the prediction of the selected model (Logistic Regression) and explains it with SHAP values against an empty message.

- **Held-out test SMS**: 1,599 test messages with their true labels.
- **Type your own SMS**: any message, with the same preprocessing as the dataset. Do not enter personal information.

This is a research prototype, not a security product. It is less reliable on messages from outside the dataset.

## Run it on your own computer
    pip install -r requirements.txt
    streamlit run app.py

## Check it
`python tests/validate_dashboard.py` runs 15 checks against the saved experiment results.

## Data
The test messages come from: Munoz, M., & Islam, M. (2025). *A balanced dataset for spam and smishing detection using large language models (LLMs)* (Version 1). Mendeley Data. https://doi.org/10.17632/vmg875v4xs.1 (CC BY 4.0). The messages were split, cleaned and scored by the model for this project. Some are real or generated scam messages: do not call the numbers or open the links.
