# 📝 Text Summarization & Question Answering App

An intelligent web application that provides two powerful NLP capabilities: automatic text summarization and context-based question answering using state-of-the-art transformer models.

## 📋 Project Overview

This application offers two main functionalities:
- **Text Summarization**: Automatically generate concise summaries from long texts
- **Question Answering**: Get precise answers to questions based on provided context

## 🤖 AI Models Used

- **Summarization**: `facebook/bart-large-cnn` - BART model fine-tuned for summarization
- **Question Answering**: `deepset/roberta-base-squad2` - RoBERTa model trained on SQuAD 2.0

## 🏗️ Architecture

### Text Summarization Pipeline:
1. **Text Chunking**: Split large texts into manageable chunks (500 words max)
2. **BART Processing**: Each chunk is processed by BART model
3. **Summary Merging**: Individual summaries are combined into final output
4. **Length Control**: User-defined min/max word limits

### Question Answering Pipeline:
1. **Context Processing**: User-provided text serves as knowledge base
2. **Question Analysis**: RoBERTa analyzes the question
3. **Answer Extraction**: Model finds relevant answer spans in context
4. **Confidence Scoring**: Returns answer with confidence metrics

## 🛠️ Technical Stack

- **Web**: Streamlit
- **NLP Models**: Hugging Face Transformers
