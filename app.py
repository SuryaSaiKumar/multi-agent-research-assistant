import gradio as gr
from multi_agent import run
from single_agent import answer as single_answer
import json

def ask(question: str, mode: str = "multi-agent"):
    """Route to multi-agent or single-agent pipeline."""
    if mode == "multi-agent":
        result = run(question)
        return (
            f"**Answer:**\n{result['answer']}\n\n"
            f"**Sub-questions:** {result['sub_questions']}\n"
            f"**Sources:** {result['sources']}\n"
            f"**Latency:** {result['latency_ms']}ms | **Agent calls:** {result['agent_calls']}"
        )
    else:
        result = single_answer(question)
        return (
            f"**Answer:**\n{result['answer']}\n\n"
            f"**Sources:** {result['sources']}\n"
            f"**Latency:** {result['latency_ms']}ms"
        )

# --- Gradio UI ---
demo = gr.Interface(
    fn=ask,
    inputs=[
        gr.Textbox(label="Question", placeholder="Ask a question..."),
        gr.Radio(["multi-agent", "single-agent"], label="Mode", value="multi-agent")
    ],
    outputs=gr.Markdown(label="Response"),
    title="Multi-Agent Research Assistant",
    description="Compare single-agent vs multi-agent RAG pipelines",
    examples=[
        ["What is Law 1 of the 48 Laws of Power?"],
        ["Compare Law 1 and Law 7. How do they relate?"],
        ["What is RAG and how does it relate to vector databases?"],
    ]
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)   