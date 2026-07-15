# 🤖 HORECA AI Analytics Chatbot

An AI-powered analytics chatbot that converts natural language questions into SQL queries and retrieves business insights from HORECA sales data using a Local LLM.

---

## 📌 Project Overview

The HORECA AI Analytics Chatbot is an end-to-end AI application built using **Python, Flask, LangChain, Ollama, SQLite, and a Local LLM (Mistral)**.

Instead of writing SQL queries manually, users can ask questions in plain English. The chatbot understands the question, generates SQL automatically, executes it on the HORECA database, explains the generated SQL, and returns the results. It can also generate chart-ready data for visualization.

---

## 🚀 Features

- 🤖 Natural Language to SQL conversion
- 🧠 Local LLM using Ollama (Mistral)
- 🗄 SQLite Database
- 📊 Automatic chart generation
- 💡 SQL explanation in simple business language
- 🔍 Smart keyword detection
- 📈 Business analytics for HORECA data
- 🔒 SQL validation to prevent unsafe queries
- ⚡ Fast local execution (No OpenAI API required)

---

## 🛠 Tech Stack

- Python
- Flask
- LangChain
- LangChain Ollama
- Ollama
- Mistral LLM
- SQLite
- Pandas
- HTML
- CSS
- JavaScript

---

## 📂 Project Structure

```
horeca-ai-analytics-chatbot
│
├── app.py
├── data.csv
├── few_shots.json
├── requirements.txt
├── README.md
├── .gitignore
│
├── templates
│   └── index2.html
│
├── screenshots
│   └── chatbot_preview.png
```

---

## ⚙️ How It Works

User Question

↓

LangChain Prompt

↓

Local LLM (Mistral via Ollama)

↓

SQL Generation

↓

SQL Validation

↓

SQLite Execution

↓

Results + SQL Explanation + Charts

---

## 💬 Example Questions

- Show total sales by state
- Show Mumbai hotel sales
- Top 10 outlets by sales
- Total volume by region
- Show all segments
- Compare sales between Goa and Maharashtra
- Show growth percentage by outlet
- Which city has the highest sales?
- Total new additions this year
- Show attrition by region

---

## 📸 Application Preview

> Add your chatbot screenshot here.

```
screenshots/chatbot_preview.png
```

---

## ▶️ Installation

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/horeca-ai-analytics-chatbot.git
```

### Go to Project

```bash
cd horeca-ai-analytics-chatbot
```

### Create Virtual Environment

```bash
python -m venv venv
```

Windows

```bash
venv\Scripts\activate
```

### Install Requirements

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Ollama

Make sure Ollama is installed.

Run

```bash
ollama serve
```

Pull Mistral model

```bash
ollama pull mistral
```

---

## ▶️ Start Application

```bash
python app.py
```

Open

```
http://127.0.0.1:5001
```

---

## 📊 Business Use Cases

This chatbot can help businesses answer questions like:

- Monthly sales analysis
- Outlet performance
- State-wise sales
- City-wise sales
- Region analysis
- Growth analysis
- Attrition tracking
- New outlet analysis
- Segment comparison
- Footprint analysis

---

## 🔒 Security Features

- Only SELECT queries are allowed.
- SQL Injection protection.
- SQL validation before execution.
- Automatic query sanitization.
- Local execution (No cloud dependency).

---

## 📈 Future Improvements

- Power BI Integration
- Export to Excel/PDF
- Voice Assistant
- User Authentication
- Multi-database support
- RAG with PDF documents
- Dashboard Analytics
- Conversation Memory

---

## 👨‍💻 Author

**Arpan Das**

PGDM Business Analytics

Python | SQL | Power BI | AI | Machine Learning | Generative AI

---

## ⭐ If you like this project

Please consider giving it a ⭐ on GitHub.