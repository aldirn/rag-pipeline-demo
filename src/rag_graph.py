from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import AIMessage, HumanMessage
from src.prompts import GENERATE_PROMPT, GRADE_PROMPT, REWRITE_PROMPT
from src.grade_schema import GradeDocuments
from typing import Literal

class RAGGraph():
    """Construct and run the LangGraph RAG workflow."""

    def __init__(self, retriever_tool, chat_model):
        self.retriever_tool = retriever_tool
        self.model = chat_model
        self.graph = None
        self._build_graph()

    # --- Node Functions ---

    def generate_query_or_respond(self, state):
        """Decide whether to generate a retrieval query or respond directly."""
        response = (
        self.model.bind_tools([self.retriever_tool]).invoke(state["messages"])
        )
        return {"messages": [response]}
    

    def grade_documents(self, state):
        """Grade retrieved documents and decide next step."""
        question = state["messages"][0].content
        context = state["messages"][-1].content
        prompt = GRADE_PROMPT.format(question=question, context=context)
        try:
            response = (
                self.model
                .with_structured_output(GradeDocuments)
                .invoke([{"role": "user", "content": prompt}])
            )
            score = response.binary_score
        except Exception:
            # fallback: raw call and simple heuristics
            raw = self.model.invoke([{"role":"user","content":prompt}])
            txt = getattr(raw, "content", str(raw)).lower()
            score = "yes" if "yes" in txt else "no"
        
        if score == "yes":
            return "generate_answer"
        else:
            return "rewrite_question"


    def rewrite_question(self, state):
        """Rewrite the user's question if necessary."""
        messages = state["messages"]
        question = messages[0].content
        prompt = REWRITE_PROMPT.format(question=question)
        response = self.model.invoke([{"role": "user", "content": prompt}])
        return {"messages": [{"role": "user", "content": response.content}]}
    
    
    def generate_answer(self, state):
        """Generate final answer using the retrieved context."""
        question = state["messages"][0].content
        context = state["messages"][-1].content
        prompt = GENERATE_PROMPT.format(question=question, context=context)
        response = self.model.invoke([{"role": "user", "content": prompt}])
        return {"messages": [response]}
    
    # --- Graph Construction ---

    def _build_graph(self):
        """Assemble the graph workflow."""
        workflow = StateGraph(MessagesState)

        # Add nodes
        workflow.add_node("generate_query_or_respond", self.generate_query_or_respond)
        workflow.add_node("retrieve", ToolNode([self.retriever_tool]))
        workflow.add_node("rewrite_question", self.rewrite_question)
        workflow.add_node("generate_answer", self.generate_answer)

        # Define edges
        workflow.add_edge(START, "generate_query_or_respond")
        workflow.add_conditional_edges(
            "generate_query_or_respond",
            tools_condition,
            {"tools": "retrieve", END: END},
        )
        workflow.add_conditional_edges("retrieve", self.grade_documents)
        workflow.add_edge("generate_answer", END)
        workflow.add_edge("rewrite_question", "generate_query_or_respond")

        # Compile
        self.graph = workflow.compile()

    def run(self, question: str):
        """Run the RAG graph given a user question."""
        input_data = {"messages": [HumanMessage(content=question)]}
        print(f"Running RAG Graph for question: '{question}'\n")

        for chunk in self.graph.stream(input_data):
            for node, update in chunk.items():
                print(f"Update from node: {node}")
                for msg in update["messages"]:
                    print(f"  → {msg.content}\n")

        print("✅ RAG process completed.\n")
