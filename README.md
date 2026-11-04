# Smart Heal

Smart Heal is an AI-powered healthcare assistant that accepts free-form symptom descriptions, predicts the three most likely disease labels using a trained PyTorch Transformer classifier, and answers health-related questions through a Groq-powered conversational assistant.

> **Medical disclaimer:** Smart Heal is an educational decision-support project. Its predictions and chatbot responses are not a diagnosis, prescription, or substitute for a qualified medical professional. Seek professional care for medical concerns and emergency help for urgent symptoms.

**Primary technologies:** Python · Streamlit · PyTorch · NLTK · Groq · NumPy

## 1. Overview

Smart Heal combines two capabilities in one browser-based Streamlit interface:

1. **Disease prediction:** a user enters symptoms in natural language and receives the top three labels predicted by a locally loaded Transformer model, together with confidence scores.
2. **Health assistant chat:** a user asks a health-related question and receives a response from the Groq API using the `llama-3.1-8b-instant` model.

The application runs locally or in a Streamlit-compatible deployment. The trained model and preprocessing artifacts are loaded from files in the repository at startup.

## 2. Problem Statement

People often search for health information using incomplete or informal descriptions of symptoms. This can make it difficult to identify relevant health topics or decide what information to discuss with a professional. Smart Heal provides an accessible interface for:

- organizing an unstructured symptom description into a model prediction;
- showing multiple possible disease labels rather than only one result; and
- answering general health questions in a conversational format.

The system is intended for education and information discovery, not clinical decision-making.

## 3. Objectives

- Provide a simple, responsive interface for entering symptoms.
- Predict and display the top three disease classes from the trained model.
- Show confidence values for each prediction.
- Normalize text before inference with lowercasing, filtering, stop-word removal, lemmatization, and limited synonym expansion.
- Offer a separate health-focused conversational assistant.
- Support CPU execution and automatically use CUDA when available.
- Keep the application easy to run in a local Python environment or a VS Code dev container.

## 4. Key Features

### Disease prediction

- Free-form symptom text input.
- NLTK-based text cleaning and lemmatization.
- Tokenization using the serialized project tokenizer.
- PyTorch Transformer encoder inference.
- Top-three predictions sorted by softmax confidence.
- Clear and reset controls.
- CPU/GPU device selection through PyTorch.

### Health assistant

- Groq API integration.
- Health-only system instruction for the assistant.
- Chat history stored in Streamlit session state.
- Loading indicator while a response is generated.
- Clear-chat control.
- Local `.env` support and Streamlit Secrets support.

### User experience

- Two-column layout for prediction and chat.
- Styled prediction cards and chat display.
- Input validation for empty symptom and chat submissions.
- Visible medical disclaimer in the application footer.

## 5. Screenshots & Demo

The current repository does not include screenshot image files or a hosted demo URL. To create a local demo:

1. Start the application using the instructions in [Running the Application](#11-running-the-application).
2. Enter an example such as `fever, cough, and headache` in the prediction panel.
3. Select **Predict Disease** to view the top three predictions.
4. Ask a general health question in the assistant panel.

For a project presentation, add images under a `docs/images/` directory and reference them here, for example:

```markdown
![Smart Heal prediction screen](docs/images/prediction-screen.png)
![Smart Heal chat screen](docs/images/chat-screen.png)
```

## 6. System Architecture

```text
                         +----------------------+
                         |   Streamlit browser  |
                         +----------+-----------+
                                    |
                    +---------------+----------------+
                    |                                |
                    v                                v
          +-------------------+             +-------------------+
          | Symptom prediction|             | Health chat       |
          | workflow          |             | workflow          |
          +---------+---------+             +---------+---------+
                    |                                 |
                    v                                 v
          +-------------------+             +-------------------+
          | Text cleaning     |             | Groq API           |
          | NLTK + tokenizer  |             | llama-3.1-8b-      |
          +---------+---------+             | instant            |
                    |                       +-------------------+
                    v
          +-------------------+
          | PyTorch Transformer|
          | classifier         |
          +---------+---------+
                    |
                    v
          +-------------------+
          | Softmax + top 3    |
          | disease labels     |
          +-------------------+
```

### Prediction flow

1. Streamlit receives the symptom text.
2. `clean_text()` lowercases the input, removes unsupported characters and stop words, lemmatizes terms, and adds one synonym where available.
3. The serialized tokenizer converts the cleaned text into a fixed-length sequence of 30 token IDs.
4. `TransformerClassifier` produces class logits.
5. Softmax converts logits to probabilities.
6. The three highest-probability labels are displayed.

### Chat flow

1. Streamlit validates that the question is not empty.
2. The question is sent to Groq with a health-focused system instruction.
3. The returned assistant response is appended to the current session's chat history.
4. The conversation is rendered in the chat panel.

## 7. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| UI | Streamlit | Browser-based application interface |
| Language | Python | Application and inference logic |
| ML framework | PyTorch | Transformer classifier and inference |
| Numerical processing | NumPy | Probability sorting and array operations |
| NLP preprocessing | NLTK | Stop words, WordNet synonyms, and lemmatization |
| LLM integration | Groq API | Health-related conversational responses |
| Configuration | `python-dotenv` and Streamlit Secrets | API-key loading |
| Development environment | VS Code Dev Containers | Reproducible development setup |

Although `index.html` contains a prototype browser page that expects a FastAPI endpoint, the implemented application currently runs through Streamlit and does not include a FastAPI server.

## 8. Project Structure

```text
Smart-Heal/
├── app.py                    # Streamlit UI, preprocessing, inference, and chat logic
├── disease3_model.pt        # Serialized PyTorch model weights
├── tokenizer (1).pkl        # Serialized tokenizer used during training
├── label_encoder (1).pkl    # Serialized disease-label encoder
├── requirements.txt         # Python dependencies
├── index.html               # Legacy standalone prediction UI prototype
├── .devcontainer/
│   └── devcontainer.json    # VS Code Dev Container configuration
├── .gitignore
└── README.md
```

The model, tokenizer, and label encoder must remain compatible with one another. Replacing one artifact without retraining or exporting the matching artifacts can cause incorrect predictions or model-loading errors.

## 9. Installation & Setup

### Prerequisites

- Python 3.11 or a compatible recent Python 3 release.
- `pip`.
- A Groq API key for the chat feature.
- Sufficient disk space and memory for the PyTorch dependencies and model artifact.

### Local installation

PowerShell:

```powershell
git clone <repository-url>
Set-Location Smart-Heal

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux, activate the environment with:

```bash
source .venv/bin/activate
```

If PowerShell prevents script activation, either enable local script execution for your user or invoke the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 10. Environment Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Do not commit `.env` or expose the API key in source control. For Streamlit Cloud, add `GROQ_API_KEY` to the application's Secrets configuration:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

The application checks Streamlit Secrets first and falls back to the environment variable loaded from `.env`. Startup stops with an error if no key is available because the current implementation initializes the Groq client at startup.

NLTK resources are downloaded by `app.py` when it starts:

- `stopwords`
- `wordnet`

The first launch may therefore require network access. If your environment blocks automatic downloads, install these resources manually through an NLTK-enabled Python session.

## 11. Running the Application

From the project root, with the virtual environment active:

```powershell
streamlit run app.py
```

Open the URL printed by Streamlit, normally:

```text
http://localhost:8501
```

### Example interaction

1. In **Disease Prediction**, enter:

   ```text
   I have had a high fever, dry cough, tiredness, and a headache for two days.
   ```
2. Select **Predict Disease** and review the three ranked labels.
3. Ask the assistant a separate question, such as:

   ```text
   What are some general ways to stay hydrated when feeling unwell?
   ```

Avoid entering names, addresses, phone numbers, medical-record identifiers, or other sensitive personal information. Chat requests are sent to the configured external Groq service.

### VS Code Dev Container

Open the repository in a Dev Container. The configuration installs `requirements.txt`, forwards port `8501`, and starts Streamlit with:

```text
streamlit run app.py --server.enableCORS false --server.enableXsrfProtection false
```

The relaxed CORS/XSRF flags are intended for the configured development container workflow. Review them before using an equivalent configuration in production.

### Optional command-line configuration

```powershell
streamlit run app.py --server.port 8501 --server.headless true
```

For remote development, bind to all interfaces only when appropriate authentication and network controls are in place:

```powershell
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

## 12. API Documentation

### Active application interface

The active application is a Streamlit UI and does not currently expose a documented REST API. Its main user operations are:

| Operation | Input | Output |
|---|---|---|
| Predict disease | Symptom description | Three disease labels with confidence percentages |
| Ask assistant | Health-related question | Groq-generated health response |

### Legacy `index.html` prototype

`index.html` contains an older JavaScript client that sends:

```http
POST http://127.0.0.1:8000/predict/
Content-Type: application/json
```

Request body:

```json
{
  "symptoms": "fever, cough, headache"
}
```

Expected response shape:

```json
{
  "top_3_diseases": [
    { "disease": "Example disease", "confidence": "72.1%" },
    { "disease": "Another disease", "confidence": "15.4%" },
    { "disease": "A third disease", "confidence": "8.9%" }
  ]
}
```

No FastAPI implementation for this endpoint is currently present in the repository. The HTML prototype will not work unless a compatible backend is added.

### Streamlit session behavior

Streamlit reruns the script when a widget changes or a button is pressed. The application uses `st.session_state` to preserve the current symptom text, chat history, and chat input during the active browser session. This state is temporary: restarting the process or opening a new session removes the conversation. Predictions and chat messages are not currently saved to a database.

## 13. Dataset & Data Sources

The training dataset and its provenance are not included in this repository. The checked-in artifacts indicate that the model was trained for a multi-class disease-label task:

- `disease3_model.pt` contains the trained classifier weights.
- `tokenizer (1).pkl` contains the training vocabulary and token-to-index mapping.
- `label_encoder (1).pkl` contains the disease classes.

Before using the model for research or publication, document the dataset name, source URL, license, class distribution, preprocessing steps, train/validation/test split, and any deduplication or class-balancing procedure. Dataset licenses and patient-data permissions must be verified independently.

### Recommended dataset documentation

If training data is added to a future training pipeline, include a data card containing:

| Item | Description |
|---|---|
| Dataset name and version | Exact release used for training |
| Source and license | Original URL, license, and redistribution terms |
| Population | Geographic, demographic, and clinical scope |
| Labels | Definition of every disease class |
| Sample counts | Total records and count per class |
| Splits | Deterministic train, validation, and test partitions |
| Preprocessing | Cleaning, augmentation, and filtering rules |
| Privacy review | Confirmation that identifying information is removed |
| Known bias | Missing populations, imbalance, or label-quality concerns |

## 14. Methodology & Implementation

### Text preprocessing

Input text is:

1. converted to lowercase;
2. filtered to letters, whitespace, and commas;
3. split into words;
4. filtered against English stop words;
5. lemmatized with WordNet;
6. augmented with at most one synonym for each retained term; and
7. encoded and padded/truncated to 30 tokens.

Because inference preprocessing must match training preprocessing, changes to this pipeline should be evaluated against the original model and tokenizer.

### Model

The application reconstructs a `TransformerClassifier` with:

- learned token embeddings;
- learned positional embeddings;
- embedding dimension: 64;
- four attention heads;
- feed-forward dimension: 128;
- two Transformer encoder layers;
- mean pooling over the sequence; and
- a linear output layer with one class per label encoder class.

Inference runs in evaluation mode with gradients disabled. CUDA is selected when available; otherwise the CPU is used.

### Chat assistant

The Groq client uses the `llama-3.1-8b-instant` model and receives a system instruction restricting responses to medical or health-related questions. The application stores chat history in Streamlit session state, so history is scoped to the active browser session and is not persisted as a database record.

### Model-artifact compatibility contract

The following values must remain aligned between training and inference:

| Artifact or setting | Inference requirement |
|---|---|
| Vocabulary | `tokenizer (1).pkl` must contain the expected `word2idx` mapping |
| Padding token | `<PAD>` must map to the sequence-padding ID used by training |
| Unknown token | `<UNK>` must map to the unknown-word ID used by training |
| Sequence length | The model uses a maximum length of 30 |
| Embedding size | The reconstructed model uses 64 dimensions |
| Attention heads | The reconstructed model uses 4 heads |
| Feed-forward size | The reconstructed model uses 128 units |
| Encoder depth | The reconstructed model uses 2 encoder layers |
| Class mapping | `label_encoder (1).pkl` must match the model output order |

If any assumption changes, export the matching model and preprocessing artifacts together and validate them with a representative inference test.

### Inference safety considerations

The current model returns a ranked result even when the input is vague or outside the training distribution. A production version should consider minimum input validation, out-of-distribution detection, an abstain result, calibrated confidence thresholds, urgent-symptom escalation guidance, and human review for high-impact use.

## 15. Results & Evaluation

The application displays model confidence values, but this repository does not contain a formal evaluation report or test dataset. Confidence is the model's softmax output and should not be interpreted as calibrated clinical probability.

For a meaningful evaluation, record at minimum:

- accuracy, macro-F1, weighted-F1, and per-class recall;
- confusion matrix;
- top-3 accuracy;
- class distribution and test-set size;
- performance on misspellings and unseen symptom wording;
- confidence calibration;
- inference latency on CPU and GPU; and
- chatbot response safety and refusal behavior.

Do not report clinical effectiveness without a suitable, ethically collected, representative, and independently reviewed dataset.

### Suggested evaluation table

| Metric | Validation set | Test set | Notes |
|---|---:|---:|---|
| Accuracy | Not reported | Not reported | Exact-label accuracy |
| Macro-F1 | Not reported | Not reported | Gives each class equal weight |
| Weighted-F1 | Not reported | Not reported | Reflects class frequencies |
| Top-3 accuracy | Not reported | Not reported | Whether the correct label is in the top three |
| Expected calibration error | Not reported | Not reported | Confidence reliability |
| Median latency | Not reported | Not reported | Include hardware and batch size |

Do not fill this table with individual softmax confidence values. Those are predictions for individual inputs, not aggregate evaluation metrics.

## 16. Limitations

- The model can produce incorrect or incomplete predictions.
- A disease label does not establish a diagnosis.
- The training data and model evaluation metrics are not included.
- The model may perform poorly on symptoms, populations, or wording not represented during training.
- Synonym expansion uses WordNet and may introduce medically inappropriate substitutions.
- Inputs are truncated to 30 tokens, which can discard relevant details.
- The Groq assistant requires an external API key and network access.
- Chat responses depend on an external model and may contain errors.
- Chat history is session-local and is not durable.
- NLTK downloads at startup can fail in restricted environments.
- The serialized pickle files should only be loaded from trusted sources.
- The legacy HTML page references a backend that is not included.

## 16.1 Privacy and Security

- Keep `GROQ_API_KEY` in environment variables or Streamlit Secrets; never hard-code it.
- Do not commit `.env`, API keys, model-provider tokens, or private datasets.
- Treat symptom descriptions and chat messages as potentially sensitive health information.
- Do not send real patient information to a third-party API unless consent, contractual protections, and organizational policies are in place.
- Avoid logging raw user prompts and model responses in production.
- Restrict deployed Streamlit access with authentication and network controls.
- Use HTTPS for any non-local deployment.
- Pin and regularly review dependencies before production deployment.
- Load pickle artifacts only from trusted sources because pickle deserialization can execute arbitrary code.
- Do not treat the application as an emergency triage service.

## 16.2 Troubleshooting

### `GROQ_API_KEY is missing`

Create a `.env` file in the repository root or configure the key in Streamlit Secrets, then restart Streamlit. The variable name must be exactly `GROQ_API_KEY`.

### NLTK resource errors

The application downloads `stopwords` and `wordnet` at startup. Confirm that the environment has network access, or download them manually:

```powershell
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

### Model or pickle file not found

Run Streamlit from the repository root and verify these files exist beside `app.py`:

```text
disease3_model.pt
tokenizer (1).pkl
label_encoder (1).pkl
```

The tokenizer, label encoder, and model must come from the same training/export version.

### Model loading or tensor-shape error

This usually indicates incompatible model parameters or mismatched artifacts. Confirm the architecture settings in [Methodology & Implementation](#14-methodology--implementation) and restore the matching artifact set.

### The legacy HTML page cannot fetch predictions

`index.html` calls `http://127.0.0.1:8000/predict/`, but the repository currently provides no FastAPI server. Use `streamlit run app.py`, or implement and document the missing backend before using the HTML page.

### The application is slow on first launch

The first launch may spend time importing PyTorch, downloading NLTK resources, loading model artifacts, or initializing Groq. Later runs may be faster when dependencies and NLTK data are cached.

## 17. Future Scope

- Add a documented and validated FastAPI backend if a REST API is required.
- Replace hard-coded artifact paths and model parameters with configuration.
- Add automated unit and integration tests for preprocessing and inference.
- Add model versioning, dataset metadata, and reproducible training scripts.
- Measure and improve calibration, fairness, and out-of-distribution behavior.
- Add structured symptom extraction and clarification questions.
- Add secure request logging with sensitive health information minimized or excluded.
- Add rate limiting, retry handling, and clearer provider-error messages for Groq.
- Use a safer model serialization format where practical.
- Add accessibility testing, responsive layouts, and deployment documentation.
- Provide citations and trusted health resources in chatbot responses.
- Add a health-content review and incident-reporting process.
- Add automated dependency and secret scanning to CI.
- Provide a reproducible container image with a non-root runtime user.
- Publish a model card describing intended use, prohibited use, training data, and evaluation.

## 18. Contributing

1. Fork the repository and create a focused feature branch.
2. Set up the environment using the instructions above.
3. Keep model artifacts, preprocessing, and label mappings synchronized.
4. Test the Streamlit application locally before opening a pull request.
5. Document behavior changes, dependency changes, and evaluation impact.
6. Never commit API keys, personal health information, or unlicensed datasets.

Suggested checks before submitting changes:

```powershell
python -m compileall app.py
streamlit run app.py
```

For changes to preprocessing or model loading, also verify:

- a known symptom example produces a valid list of three results;
- all confidence values are between 0 and 1;
- the clear buttons reset the relevant session state;
- missing API configuration fails visibly rather than silently;
- the application starts when CUDA is unavailable; and
- the model artifacts are loaded from the intended repository location.

Keep pull requests focused and explain changes affecting prediction ranking, confidence display, external API usage, or user-safety messaging.

## 19. License

No `LICENSE` file is currently included in this repository. Add an explicit license before distributing the source code, model artifacts, or documentation. Until then, reuse and redistribution rights should be treated as unspecified.

Third-party packages remain subject to their own licenses. Dataset and model rights must be verified separately.

## 20. Authors & Acknowledgements

### Authors

The repository does not currently define an author or maintainer list. Add contributor names, roles, and profile links here when they are confirmed.

### Acknowledgements

Smart Heal uses and builds upon:

- Streamlit for the interactive application interface;
- PyTorch for Transformer inference;
- NLTK and WordNet for text preprocessing;
- NumPy for numerical operations;
- Groq for hosted language-model responses; and
- the open-source Python ecosystem.
