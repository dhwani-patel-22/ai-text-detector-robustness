
# Running the Project
## Run the Streamlit Application

Install Streamlit if required:

```bash
pip install streamlit
```

Launch the application:

```bash
streamlit run app.py --server.address 0.0.0.0
```

## 1. Clone the Repository

```bash
git clone https://github.com/dhwani-patel-22/ai-text-detector-robustness.git
cd ai-text-detector-robustness
```

## 2. Set Up the Environment

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 3. Generate Detector Predictions

Run the following commands from the project root directory.

### RADAR Predictions

```bash
python src/radar_inference.py
```

### Fast-DetectGPT Predictions

```bash
python src/fastdetect_inference.py
```

## 4. Generate Detector Comparison Results

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the relevant comparison notebook in the `notebooks/` directory and run all cells to generate the combined detector evaluation results.

## 5. Reliability Evaluation

The reliability analysis includes:

- Detector score calibration
- Failure prediction
- Warning threshold selection
- Warning effectiveness evaluation
- Paraphrase discrimination
- Detection transition analysis
- Induced failure analysis
- Feature-failure associations

Run the corresponding evaluation notebook or script in the project repository to reproduce these results.

## 6. Run the Streamlit Application

Install Streamlit if required:

```bash
pip install streamlit
```

Launch the application:

```bash
streamlit run app.py --server.address 0.0.0.0
```

### Access the Application in GitHub Codespaces

1. Open the **Ports** tab in Codespaces.
2. Locate port `8501`.
3. Click **Open in Browser**.

The application contains three sections:

- **Passage Assessment:** Enter RADAR and Fast-DetectGPT scores to calculate disagreement and receive a reliability warning.
- **Research Evaluation:** Explore held-out failure-prediction performance, warning effectiveness, and confidence intervals.
- **Research Findings:** Examine detector transitions, paraphrasing-induced failures, and feature associations.

## 7. Run Locally

```bash
streamlit run app.py
```

Open the application at:

```text
http://localhost:8501
```

## 8. Stop the Application

Press `Ctrl + C` in the terminal.

## Important Notes

- Execute commands from the repository root directory.
- Ensure the required datasets and processed result CSV files are available before running the evaluation application.
- The Streamlit application uses previously generated detector predictions and research results.
- The current prototype accepts detector scores as inputs. It does not directly execute RADAR or Fast-DetectGPT inference on pasted text.
- The reliability warning indicates that a prediction may require human review; it does not determine whether a passage is AI-generated.

## Use of AI tools
AI tools, including ChatGPT, were used as development assistants during the implementation of some Python scripts. Their assistance included:

- Supporting the development and refinement of Python code.
- Helping identify and debug coding errors.
- Suggesting improvements to code readability and organization.

All AI-assisted code was reviewed, adapted, and tested by the project team. AI tools were not used as a substitute for validating experimental results.
