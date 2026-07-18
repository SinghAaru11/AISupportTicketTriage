# Intelligent Customer Support Triage Engine

An AI-powered web application for automatically categorizing and prioritizing customer support tickets using Machine Learning (NLP and Support Vector Machines). Built with Python, Streamlit, and Scikit-Learn.

## Features

- **Automated Categorization**: Sorts incoming tickets into specific departments (e.g., Technical, Billing, Logistics, Feedback) based on text content.
- **Priority Assignment**: Predicts the urgency of a ticket (High, Medium, Low) by analyzing keywords (e.g., "urgent", "emergency", "minor").
- **Auto-Response Drafts**: Generates context-aware, automated response drafts based on the predicted category.
- **Interactive UI**: A clean, responsive Streamlit web interface to simulate submitting support tickets and view real-time AI predictions.
- **Synthetic Data Generation**: Includes a script to dynamically generate thousands of synthetic tickets for training the models.

## Project Structure

```
├── app.py                  # Main Streamlit web application
├── requirements.txt        # Python dependencies
├── src/
│   ├── classifier.py       # Core ML logic (training & prediction)
│   ├── config.py           # Configuration paths
│   ├── data_generator.py   # Script to generate synthetic training data
│   ├── nlp_engine.py       # Text preprocessing & vectorization
│   └── ...                 # Additional backend engines (CF, Content, Fusion)
├── data/                   # Directory for datasets (ignored by git)
└── models/                 # Directory for trained models (ignored by git)
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd <repository-name>
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application:**
   ```bash
   streamlit run app.py
   ```
   *Note: On first run, the app will automatically generate a mock dataset and train the Machine Learning models locally in the `data/` and `models/` folders.*

## Usage Examples

Paste these examples into the Streamlit app to test the engine:

- **Technical / High Priority:** "My app keeps crashing and throwing an error on the blue screen. This is a critical emergency. Please fix ASAP."
- **Billing / Medium Priority:** "I have an important issue with my refund. Please check this soon."
- **Logistics / Low Priority:** "I'm just wondering about my delivery. It's a minor delay, so no rush."
- **Feedback / Low Priority:** "I just wanted to leave a suggestion. The UI is a bit terrible, but great service overall!"
