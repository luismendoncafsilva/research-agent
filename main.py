from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM
from pathlib import Path
import operator
import os

# ====================
# Define the first Step
# ====================

class AgentState(TypedDict):
    documents: List[dict] # List of documents {filename, content}
    summaries: List[str]  # List of summaries of the documents, one per document
    report: str        # Final markdown report
    #Q&A 
    user_question: str # User's question
    answer: str        #  AI's answer to the user's question
    current_step: str # Which node we're in. Helps to track progress.

# ===================
# Initialize the LLM
# ==================


llm = OllamaLLM(
    model = "llama3.2:3b",
    temperature = 0.7
)

def load_documents(state : AgentState) -> AgentState:
    """ Reads all .txt and .md files from the sample_docs folder.
    Puts them into the state's 'documents' list."""

    print(" Node 1 -> Loading documents from sample_docs folder...")

    # Folder containing sample documents
    docs_folder = Path("sample_docs")

    #Check if folder exists
    if not docs_folder.exists():
        print(f"The folder {docs_folder} does not exist.")
        docs_folder.mkdir()
        state["documents"] = []
        state["current_step"] = "load_documents"
        return state
    
    documents = []

    # Read all .txt and .md files
    for file_path in docs_folder.glob("*"):
        if file_path.suffix in [".txt", ".md"]:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                documents.append({
                    "filename": file_path.name,
                    "content": content
                })
                print(f" Loaded {file_path.name}")
            except Exception as e:
                print(f" Failed to read {file_path.name}: {e}")

    state["documents"] = documents
    state["current_step"] = "load_documents"

    print(f" Total documents loaded: {len(documents)}")
    return state

def summarize_documents(state : AgentState) -> AgentState:
    """ Takes each document and asks Ollama to create a summary.
    Stores summaries in state['summaries']. """
    print(" Node 2 -> Summarizing documents...")


    documents = state["documents"]
    summaries = []

    # if no documents, skip
    if not documents:
        print(" No documents to summarize.")
        state["summaries"] = summaries
        state["current_step"] = "summarize_documents"
        return state
    
    # summarize each document
    for i, doc in enumerate(documents, 1):
        print(f" Summarizing {doc['filename']} ({i}/{len(documents)})...")

        prompt = f"""You are a research assistant. Summarize the following document in 3-4 sentences.Focus on the main ideas and key takeaways.
        
        Document: {doc['filename']}

        Content: {doc['content'][:2000]}
        
        Summary:"""

        try:
            summary = llm.invoke(prompt)
            summaries.append({
                "filename" : doc['filename'],
                "summary" : summary.strip()
            })
            print(f" Summary Generated")

        except Exception as e:
            print(f" Failed to summarize {doc['filename']}: {e}")
            summaries.append({
                "filename" : doc['filename'],
                "summary" : "Failed to generate summary."
            })

    state["summaries"] = summaries
    state["current_step"] = "summarize_documents"

    print(" Total summaries generated: ", len(summaries))

    return state

def generate_report(state : AgentState) -> AgentState:
    """  Generate a comprehensive markdown research report from document summaries.
    
     This node performs two key tasks:
    1. Uses AI to synthesize an executive overview identifying common themes 
       and key insights across all documents
    2. Formats individual summaries into a professional markdown report 
    
     Args:
        state (AgentState): Must contain 'summaries' list with document summaries

    Returns:
        AgentState: Updated state with:
            - 'report': Complete markdown report string
            - 'current_step': Set to 'generate_report'
    Side Effects:
        - Creates 'outputs/' directory if it doesn't exist
        - Saves report to 'outputs/research_report.md'
        - Prints progress messages to console
     Report Structure:
        - Title and metadata (document count, generation timestamp)
        - Executive Overview (AI-generated synthesis)
        - Individual Document Summaries (numbered sections)
        - Conclusion with next steps
    Example Output File:
        outputs/research_report.md containing:
        # Research Analysis Report
        ## Executive Overview
        [AI synthesis of common themes]
        ## Document Summaries
        ### 1. paper1.txt
        [Individual summary]

      """
    
    print(" Node 3 -> Generating comprehensive research report...")

    summaries = state["summaries"]

    # if no summaries, skip
    if not summaries:
        print(" No summaries available to generate report.")
        state["report"] = "No report generated due to lack of summaries."
        state["current_step"] = "generate_report"
        return state
    
    # building the summary content for the report
    summaries_text = "" 
    for i, summary_data in enumerate(summaries, 1):
        summaries_text += f"### {i}. {summary_data['filename']}\n\n"
        summaries_text += f" {summary_data['summary']}\n\n"
        summaries_text += "---\n\n"

    # Prompt to generate executive overview
    prompt = f"""You are an expert research analyst. Based on the following document summaries, create an executive overview that identifies common themes, key insights, and significant findings across all documents.

    Document Summaries:
    {summaries_text}
    
    Write a professional overview highlighting the main points and suggesting potential next steps for further research
    """ 

    try:
        print(" Generating executive overview...")
        executive_overview = llm.invoke(prompt)
        executive_overview = executive_overview.strip()
        print(" Executive overview generated.")

    except Exception as e:
        print(f" Failed to generate executive overview: {e}")
        executive_overview = "Failed to generate executive overview."

    # Constructing the full markdown report
    report = f"""# Research Analysis Report\n\n

    **Generated:** {state.get('current_step', 'Unknown')}  
    **Total Documents Analyzed:** {len(summaries)}

    ---
    
    ## Executive Overview
    
    {executive_overview}
    
    ---
    
    ## Document Summaries
     
    {summaries_text}
    
    ---
    
    ## Conclusion


    This analysis covered {len(summaries)} document(s). Use the Q&A feature to ask specific questions about the content.
    """


    # save report to files
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    report_path = output_dir / "research_report.md"

    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f" Report saved to {report_path}")
    except Exception as e:
        print(f" Failed to save report: {e}")
    

    state["report"] = report
    state["current_step"] = "generate_report"
    return state

def answer_question(state : AgentState) -> AgentState:
    """ Answer user questions based on analyzed documents.
    Uses all available context (documents, summaries, report). """

    print(" Node 4 -> Answering user question...")

    user_question = state.get("user_question", "").strip()

    if not user_question:
        print(" No user question provided.")
        state["answer"] = ""
        state["current_step"] = "answer_question"
        return state
    
    # Gather all documents content for context
    documents = state.get("documents", [])
    summaries = state.get("summaries", [])
    report = state.get("report", "")

    # building context for AI
    context = "# Available Information\n\n"

    # Add report if available
    if report:
        context += "## Research Report\n\n"
        context += report[:1500] 
        context += "\n\n"

    # Add summaries
    if summaries:
        context += "## Document Summaries\n\n"
        for summary_data in summaries:
            context += f"** {summary_data['filename']}:**{summary_data['summary']}\n\n"

    # create Q&A prompt
    prompt = f"""You are an expert research assistant. Using the following context from analyzed documents, provide a clear and concise answer to the user's question.
    If the answer is not in the context, say "I don't have enough information to answer that based on the analyzed documents.

    Context:
    {context}

    User Question: {user_question}
    Answer:"""

    try:
        print(f" Question: {user_question}")
        answer = llm.invoke(prompt)
        answer = answer.strip()
        print(" Answer generated.")
    except Exception as e:
        print(f" Failed to generate answer: {e}")
        answer = "Sorry, I encountered an error while processing your question."

    state["answer"] = answer
    state["current_step"] = "answer_question"
    return state

def should_continue(state: AgentState) -> str:
    """ Routing function: decides if we continue Q&A or end.
    
    Returns:
        "continue": Loop back to Q&A for another question
        "end": Finish the graph """
    
    # check if there's a new user question
    user_question = state.get("user_question", "").strip()
    # if user question is empty, end
    if not user_question:
        return "end"
    # else, continue
    return "continue"

def create_research_agent():
    """ Creates and compiles the LangGraph research agent with Q&A loop.
    
    Graph Flow:
        START → load_documents → summarize_documents → 
        generate_report → answer_question → [should_continue?] 
        → continue → answer_question
        → end → END
    """

    graph = StateGraph(AgentState)

    graph.add_node("load_documents", load_documents)
    graph.add_node("summarize_documents", summarize_documents)
    graph.add_node("generate_report", generate_report)
    graph.add_node("answer_question", answer_question)

    graph.set_entry_point("load_documents")

    graph.add_edge("load_documents", "summarize_documents")
    graph.add_edge("summarize_documents", "generate_report")
    graph.add_edge("generate_report", "answer_question")

    graph.add_conditional_edges(
        "answer_question",
        should_continue,
        {
            "continue": "answer_question",
            "end": END
        }
    )

    app = graph.compile()
    return app

# ============================================
# Main Execution Function
# ============================================

def run_agent():
    """
    Main function to run the research agent pipeline with interactive Q&A.
    """
    print("=" * 60)
    print("RESEARCH PAPER ANALYZER AGENT")
    print("=" * 60)
    
    # Create the agent
    agent = create_research_agent()
    
    # Initialize state
    state = {
        "documents": [],
        "summaries": [],
        "report": "",
        "user_question": "",
        "answer": "",
        "current_step": ""
    }
    
    # Run the pipeline (Nodes 1-3: Load → Summarize → Report)
    print("\n Starting document analysis pipeline...\n")
    state = agent.invoke(state)
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print("=" * 60)
    print(f"\n Documents analyzed: {len(state['documents'])}")
    print(f"Report saved to: outputs/research_report.md")
    
    # Interactive Q&A loop (now handled by the graph!)
    print("\n" + "=" * 60)
    print("Q&A MODE - Ask questions about the documents")
    print("=" * 60)
    print("Type your question (or 'quit' to exit)\n")
    
    while True:
        question = input("Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q', 'done']:
            print("\n Goodbye!")
            break
        
        if not question:
            print("Please enter a question.\n")
            continue
        
        # Update state with new question
        state["user_question"] = question
        
        # The graph handles the loop internally now!
        state = answer_question(state)
        
        # Display answer
        print(f"\n Answer: {state['answer']}\n")
        print("-" * 60 + "\n")

if __name__ == "__main__": 
    run_agent()