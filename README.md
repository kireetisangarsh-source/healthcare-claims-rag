\# Healthcare Claims Policy RAG Assistant



Healthcare Claims Policy RAG Assistant is a local RAG-style application that answers healthcare claims, denial, reimbursement, and billing policy questions using structured claims data and unstructured policy documents.



\## Project Overview



This project simulates a healthcare claims business analyst workflow. Users can ask natural language questions about claims policies, denial rules, and reimbursement logic. The application retrieves the most relevant policy document using TF-IDF vectorization and cosine similarity, then displays the answer with source information and confidence score.



\## Features



\- Healthcare claims policy question answering

\- Local document retrieval without paid API keys

\- TF-IDF vector search using scikit-learn

\- Cosine similarity based document matching

\- Streamlit chatbot interface

\- Claim ID lookup

\- KPI dashboard

\- Source document display

\- Confidence score

\- Synthetic healthcare claims dataset



\## Tech Stack



Python, Streamlit, Pandas, Scikit-learn, TF-IDF, Cosine Similarity



\## Project Structure



healthcare-claims-rag/

├── data/

│   ├── claims\_data.csv

│   ├── claims\_policy.txt

│   ├── denial\_rules.txt

│   └── reimbursement\_policy.txt

├── src/

│   ├── rag\_pipeline.py

│   └── claims\_analysis.py

├── app.py

├── requirements.txt

├── README.md

└── .gitignore



\## Sample Questions



\- What are common claim denial reasons?

\- How is reimbursement variance calculated?

\- Can a claim be denied for missing prior authorization?

\- What information is required for claim submission?

\- Why was claim CLM1002 denied?



\## How to Run



1\. Create virtual environment



python -m venv .venv



2\. Activate virtual environment



.venv\\Scripts\\Activate.ps1



3\. Install dependencies



pip install -r requirements.txt



4\. Run the app



streamlit run app.py



\## Resume Summary



Built a local RAG-style healthcare claims assistant using Python, Streamlit, Pandas, and Scikit-learn to retrieve relevant policy context, answer claims-related questions, perform claim lookup, and display operational KPIs.

