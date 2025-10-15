# Text Summarization Project

This project implements a text summarization dashboard using both extractive and abstractive summarization techniques. The application is built with Streamlit and utilizes NLTK for text processing and Hugging Face's Transformers library for the BART model.

## Project Structure

```
text-summarization
├── src
│   ├── summarization_dashboard.py  # Main application code for the dashboard
│   ├── extractive.py               # Functions for extractive summarization methods
│   ├── abstractive.py               # Functions for abstractive summarization methods
│   ├── evaluation.py                # Functions for evaluating summary quality
│   └── utils.py                     # Utility functions for text processing
├── notebooks
│   └── exploration.ipynb            # Jupyter notebook for exploratory data analysis
├── tests
│   └── test_extractive.py           # Unit tests for extractive summarization methods
├── requirements.txt                 # Python dependencies for the project
├── pyproject.toml                   # Project metadata and dependencies
├── .gitignore                       # Files and directories to ignore by Git
└── README.md                        # Documentation for the project
```

## Installation

To set up the project, clone the repository and install the required dependencies:

```bash
git clone <repository-url>
cd text-summarization
pip install -r requirements.txt
```

## Usage

To run the text summarization dashboard, execute the following command:

```bash
streamlit run src/summarization_dashboard.py
```

This will start a local server and open the dashboard in your web browser.

## Features

- **Extractive Summarization**: Utilizes frequency-based methods to extract key sentences from the text.
- **Abstractive Summarization**: Leverages the BART model to generate coherent summaries.
- **Evaluation Metrics**: Implements ROUGE scores to evaluate the quality of generated summaries.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any enhancements or bug fixes.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.