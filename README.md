# Next Word Suggestion using LSTM

This app guesses the **next word** of a sentence. You type some words, and a trained deep learning model suggests what comes next, like your phone keyboard does.

**Example:** `what is the fee of the` → `mentorship`

## Architecture

The project has three simple parts: the **web app**, the **tokenizer** and the **LSTM model**. These 3 diagrams explain it from different angles.

### 1. End to end

How your text travels to the model and back.

```mermaid
flowchart LR
    U["User<br/>(types text)"] -->|input text| A["Streamlit app<br/>app.py"]
    A -->|padded numbers| M[("LSTM model<br/>lstm_model.keras")]
    M -->|word probabilities| A
    A -->|next word| U
```

### 2. Inside the app

The steps used to make one prediction.

```mermaid
flowchart TB
    subgraph APP["app.py - Streamlit app"]
        direction LR
        T["Tokenize<br/>words to numbers"] --> P["Pad<br/>length 56"] --> R["Predict<br/>run the model"] --> W["Decode<br/>number to word"]
    end
    K["tokenizer.pkl"] --> T
    K --> W
    L["lstm_model.keras"] --> R
```

### 3. Inside the model

The layers of the neural network.

```mermaid
flowchart LR
    I["Input<br/>56 numbers"] --> E["Embedding<br/>100 values per word"]
    E --> L1["LSTM 1<br/>150 units"]
    L1 --> L2["LSTM 2<br/>150 units"]
    L2 --> D["Dense + Softmax<br/>283 outputs"]
    D --> O["Next word"]
```

## Model Summary

| Layer | Output shape | Parameters | What it does |
|---|---|---|---|
| Embedding | (56, 100) | 28,300 | Turns each word number into a list of values |
| LSTM 1 | (56, 150) | 150,600 | Reads the words in order |
| LSTM 2 | (150) | 180,600 | Summarizes the whole sentence |
| Dense (Softmax) | (283) | 42,733 | Gives a probability for each word |
| **Total** | | **402,233** | |

The model is compiled with the `adam` optimizer and `categorical_crossentropy` loss.

## How It Was Trained

```mermaid
flowchart LR
    C["Text data"] --> T["Tokenizer"] --> S["Word sequences"] --> P["Padding"] --> TR["Train LSTM"] --> SV["Save model<br/>and tokenizer"]
```

The training text is a small set of FAQs about the CampusX Data Science Mentorship Program.

## Project Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `Nextword.ipynb` | Notebook for data preparation and training |
| `lstm_model.keras` | Trained model |
| `tokenizer.pkl` | Saved word-to-number mapping |
| `requirements.txt` | Required Python libraries |

## How to Run

**1. Clone the project**

```bash
git clone https://github.com/pawanpal481/Next_Word_Suggestion-.git
cd Next_Word_Suggestion-
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

**3. Install the libraries**

```bash
pip install -r requirements.txt
```

**4. Start the app**

```bash
streamlit run app.py
```

Open the link shown in the terminal (usually `https://nextwordsuggestion.streamlit.app/`).

## Tech Stack

Python, TensorFlow / Keras, NumPy, Streamlit, Jupyter Notebook

## Limitations

The model learned from a small amount of text, so it works best on sentences similar to that text. It is not a general-purpose language model.

## Author

**Pawan** - [GitHub](https://github.com/pawanpal481)
