# 🤖 Research Paper Analyzer Agent

A LangGraph-based AI agent that analyzes research documents, generates comprehensive reports, and answers questions about the content using local LLMs (Ollama).

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 🎯 Project Overview

This project demonstrates building a production-ready AI agent using **LangGraph** for orchestration and **Ollama** for local LLM inference. The agent processes multiple documents, generates summaries, creates a comprehensive research report, and provides an interactive Q&A interface.

**Portfolio Highlights:**
- ✅ Multi-node agentic workflow with LangGraph
- ✅ State management across processing pipeline
- ✅ RAG-style question answering with context retrieval
- ✅ Local LLM integration (no API costs)
- ✅ Production-ready error handling
- ✅ Markdown report generation

---

## 🏗️ Architecture

### Agent Flow
```
START
  ↓
┌─────────────────────┐
│  Load Documents     │  Reads .txt/.md files from sample_docs/
└─────────────────────┘
  ↓
┌─────────────────────┐
│  Summarize Docs     │  AI generates 3-4 sentence summaries
└─────────────────────┘
  ↓
┌─────────────────────┐
│  Generate Report    │  Creates executive overview + full report
└─────────────────────┘
  ↓
┌─────────────────────┐
│  Q&A Interface      │  Interactive question answering
└─────────────────────┘  (loops until user exits)
  ↓
END
```

### State Schema

The agent uses a shared state (TypedDict) that flows through all nodes:
```python
{
    "documents": List[dict],      # Loaded documents with content
    "summaries": List[str],       # AI-generated summaries
    "report": str,                # Final markdown report
    "user_question": str,         # Current question
    "answer": str,                # AI answer
    "current_step": str           # Progress tracking
}
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- [Ollama](https://ollama.ai/) installed locally
- 8GB+ RAM recommended

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/research-agent.git
cd research-agent
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Pull the Ollama model**
```bash
ollama pull llama3.2:3b
```

4. **Add sample documents**
Place your `.txt` or `.md` files in the `sample_docs/` folder. The repo includes 3 sample AI research papers.

---

## 📖 Usage

### Run the Agent
```bash
python main.py
```

### Expected Output
```
============================================================
RESEARCH PAPER ANALYZER AGENT
============================================================

 Starting document analysis pipeline...

 Node 1 -> Loading documents from sample_docs folder...
  Loaded paper1_transformers.txt
  Loaded paper2_rag.txt
  Loaded paper3_llm_agents.txt
  Total documents loaded: 3

 Node 2 -> Summarizing documents...
  Summarizing paper1_transformers.txt (1/3)...
  Summary Generated
  ...

 Node 3 -> Generating comprehensive research report...
  Generating executive overview...
  Executive overview generated.
  Report saved to outputs/research_report.md

============================================================
ANALYSIS COMPLETE!
============================================================

 Documents analyzed: 3
 Report saved to: outputs/research_report.md

============================================================
Q&A MODE - Ask questions about the documents
============================================================
Type your question (or 'quit' to exit)

Your question: 
```

### Example Questions
```
❓ What is the Transformer architecture?
❓ How does RAG reduce hallucination?
❓ What are common themes across all papers?
❓ Which paper discusses tool use?
```

### Exit

Type `quit`, `exit`, `q`, or `done` to end the session.

---

## 📂 Project Structure
```
research-agent/
├── main.py                 # Main agent code with all nodes
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── .gitignore             # Git ignore rules
│
├── sample_docs/           # Input documents
│   ├── paper1_transformers.txt
│   ├── paper2_rag.txt
│   └── paper3_llm_agents.txt
│
└── outputs/               # Generated reports
    └── research_report.md
```

---

## 🧠 How It Works (Technical Deep Dive)

### 1. Document Loading (Node 1)
- Scans `sample_docs/` for `.txt` and `.md` files
- Reads content with UTF-8 encoding
- Stores in state as `List[dict]` with filename and content

### 2. Summarization (Node 2)
- Processes each document with Ollama (llama3.2:3b)
- Limits content to 2000 chars to stay within context window
- Generates 3-4 sentence summaries focusing on main ideas
- Temperature: 0.7 for natural language output

### 3. Report Generation (Node 3)
- **Executive Overview**: AI synthesizes common themes across documents
- **Document Summaries**: Numbered sections with individual summaries
- Saves to `outputs/research_report.md` in markdown format

### 4. Q&A Interface (Node 4)
- **RAG Pattern**: Retrieves relevant context (summaries + report)
- Constructs prompt with context + user question
- AI generates answer grounded in provided documents
- **Hallucination Prevention**: Instructed to refuse if info not in context

### Performance
- Initial pipeline: ~40 seconds (3 documents, local 3B model)
- Each Q&A: ~5-8 seconds
- No API costs (100% local)

---

## 🎨 Key Design Decisions

### Why LangGraph?
- **Explicit state management**: Clean data flow between nodes
- **Modularity**: Easy to add/remove/test individual nodes
- **Production-ready**: Built for real applications, not just demos
- **Conditional routing**: Could extend with tool use, branches, etc.

### Why Local LLM (Ollama)?
- **No API costs**: Free inference for portfolio projects
- **Privacy**: Documents never leave your machine
- **Learning**: Understand model behavior without rate limits

### Why Python Loop for Q&A?
- **Performance**: 8x faster than re-running entire graph
- **Standard pattern**: Matches production systems (web APIs, chat apps)
- **Simplicity**: Clear separation of data processing vs. user interaction

---

## 📊 Sample Output

### Generated Report Structure
```markdown
# Research Analysis Report

**Total Documents Analyzed:** 3

## Executive Overview
[AI-generated synthesis identifying common themes, key insights,
and connections across all documents]

## Document Summaries

### 1. paper1_transformers.txt
[Summary focusing on attention mechanisms, architecture...]

### 2. paper2_rag.txt
[Summary covering retrieval-augmented generation...]

### 3. paper3_llm_agents.txt
[Summary discussing agent capabilities, tool use...]

## Conclusion
[Next steps and recommendations]
```

---

## 🔮 Future Improvements (v2 Ideas)

### 1. **Memory & Persistence**
- Save analysis results to SQLite
- Resume previous sessions
- Track conversation history

### 2. **Advanced RAG**
- Vector database integration (ChromaDB/Pinecone)
- Semantic search for more relevant context
- Multi-document citation tracking

### 3. **Tool Use**
- Web search for real-time information
- Code execution for data analysis
- File export (PDF, DOCX formats)

### 4. **Evaluation & Testing**
- Unit tests for each node
- Benchmark answer quality
- Compare different LLM models

### 5. **UI Improvements**
- Streamlit/Gradio web interface
- Progress bars for long operations
- Streaming responses

### 6. **Document Support**
- PDF parsing
- DOCX/PPTX support
- OCR for scanned documents

---

## 🧪 Testing

### Recommended Test Cases

**1. Basic Retrieval**
```
Q: What is the Transformer architecture?
Expected: Mentions attention mechanisms, encoder-decoder
```

**2. Cross-Document Synthesis**
```
Q: What are common themes across all papers?
Expected: Identifies patterns across multiple documents
```

**3. Negative Test (Hallucination Check)**
```
Q: What is quantum computing?
Expected: "I don't have enough information..."
```

---

## 🛠️ Troubleshooting

### Issue: "Module not found"
```bash
pip install -r requirements.txt
```

### Issue: "Ollama connection error"
Make sure Ollama is running:
```bash
ollama serve
```

### Issue: Slow performance
- Normal: 8-10 sec per summary (CPU inference)
- Optimize: Use smaller model `ollama pull llama3.2:1b`
- Or: Use GPU-enabled system

### Issue: "No documents found"
- Verify files exist in `sample_docs/`
- Check file extensions (`.txt` or `.md` only)
- Ensure UTF-8 encoding

---

## 📚 Technologies Used

- **LangGraph** - Agent orchestration framework
- **LangChain** - LLM application framework
- **Ollama** - Local LLM runtime
- **Python 3.10+** - Core language
- **Pydantic** - Data validation

---

## 📄 License

MIT License - feel free to use this project as a portfolio piece or learning resource.

---


## 🙏 Acknowledgments

- Sample documents based on research in AI/ML (Transformers, RAG, LLM Agents)
- Built as a learning project to understand LangGraph and agentic workflows
- Inspired by production RAG systems and research automation tools

---




**⭐ If you found this helpful, please star the repo!**
