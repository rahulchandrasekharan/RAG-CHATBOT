# College AI Chatbot and RAG Chatbot Practical

A simple Streamlit demonstration of:
- A normal Gemini chatbot
- A PDF-based Retrieval-Augmented Generation (RAG) chatbot
- Embeddings and FAISS similarity search

## Project structure

```text
College_RAG_Chatbot/
├── .env
├── .gitignore
├── app.py
├── pdf/
│   └── sample_college_handbook.pdf
├── requirements.txt
└── README.md
```

## 1. Add your Gemini API key

Open `.env` and replace the placeholder:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

Create a key at https://aistudio.google.com/app/apikey

Do not share the key or commit `.env` to GitHub. The `.gitignore` file excludes it.

## 2. Create and activate a virtual environment (Windows)

Python 3.11 is recommended if you encounter compatibility problems installing FAISS.

```powershell
py -3.11 -m venv venv
venv\Scripts\activate
```

If Python 3.11 is not installed, create the environment with your available supported Python version.

## 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first run may download the `all-MiniLM-L6-v2` embedding model. This can take a few minutes.

## 4. Run the application

Run this command from the project root:

```powershell
streamlit run app.py
```

## 5. Demonstrate it

### Normal Chatbot
Open the Normal Chatbot tab and ask a general question. The app sends the question directly to Gemini.

### RAG Chatbot
1. Open the RAG Chatbot tab.
2. Upload a text-based PDF (you can use the sample PDF in the `pdf` folder).
3. Click Process PDF.
4. Ask a question that can be answered from the document.
5. Expand View retrieved source passages to see the chunks and page numbers used.

## Troubleshooting

- **API key not found:** Ensure the file is named `.env` (not `.env.txt`) and is in the same folder as `app.py`. Restart Streamlit after editing it.
- **Invalid API key / permission error:** Check that the key is correct and that the Gemini API is available for your Google project.
- **FAISS installation fails:** Try a fresh Python 3.11 virtual environment.
- **No text found in PDF:** This demo extracts selectable text only. Scanned image PDFs need OCR, which is not included.
- **Model download takes time:** The embedding model is downloaded the first time and cached for later runs.

## Privacy and limitations

- Use a public or fictional PDF for a classroom demonstration.
- The question and retrieved text are sent to Gemini to generate the answer.
- The API key is read from `.env` and is not displayed in the app.
- The FAISS index and chat history are held in Streamlit session memory; they are not a persistent database.
- This is a learning prototype, not a production deployment.
