import streamlit as st
import utils

st.set_page_config(page_title="RAG", page_icon="🧠", layout="wide")
st.title("RAG 多轮对话")
st.divider()

with st.expander("DashScope Key 状态", expanded=False):
    st.json(utils.dashscope_key_status())

if "url_messages" not in st.session_state:
    st.session_state["url_messages"] = []
if "pdf_messages" not in st.session_state:
    st.session_state["pdf_messages"] = []


def _render_messages(messages, show_sources: bool):
    for m in messages:
        role = m.get("role", "assistant")
        content = m.get("content", "")
        with st.chat_message(role):
            st.markdown(content)
            docs = m.get("docs")
            if show_sources and docs:
                with st.expander("检索到的文档片段", expanded=False):
                    for doc in docs:
                        st.caption(doc.page_content)
                        st.markdown(f"Source: {doc.metadata}")
                        st.divider()


tab_url, tab_pdf = st.tabs(["URL 对话", "PDF 对话"])

with tab_url:
    left, right = st.columns([4, 2])
    with left:
        target_url = st.text_input(
            "URL",
            placeholder="https://en.wikipedia.org/wiki/Large_language_model",
            key="url_target_url",
        )
    with right:
        url_mode = st.radio("回答模式", ["RAG", "普通"], horizontal=True, key="url_mode")
        url_show_sources = st.checkbox("展示检索片段", value=False, key="url_show_sources")
        if st.button("清空记忆", key="url_clear"):
            st.session_state["url_messages"] = []

    _render_messages(st.session_state["url_messages"], url_show_sources)

    url_prompt = st.text_input("输入你的问题", key="url_prompt_input")
    url_send = st.button("发送", key="url_send")
    if url_send and url_prompt.strip():
        st.session_state["url_messages"].append({"role": "user", "content": url_prompt})
        history_context = st.session_state["url_messages"][:-1]
        with st.spinner("处理中..."):
            try:
                if url_mode == "RAG":
                    answer = utils.rag_with_url(target_url, url_prompt, chat_history=history_context)
                    st.session_state["url_messages"].append(
                        {"role": "assistant", "content": answer, "mode": "rag"}
                    )
                else:
                    answer = utils.ask_gemini(url_prompt, chat_history=history_context)
                    st.session_state["url_messages"].append(
                        {"role": "assistant", "content": answer, "mode": "normal"}
                    )
            except Exception as e:
                st.session_state["url_messages"].append(
                    {"role": "assistant", "content": str(e), "mode": "error"}
                )
        st.rerun()

with tab_pdf:
    left, right = st.columns([4, 2])
    with left:
        selected_file = st.file_uploader("PDF 文件", type=["pdf"], key="pdf_file")
    with right:
        pdf_mode = st.radio("回答模式", ["RAG", "普通"], horizontal=True, key="pdf_mode")
        pdf_show_sources = st.checkbox("展示检索片段", value=False, key="pdf_show_sources")
        if st.button("清空记忆", key="pdf_clear"):
            st.session_state["pdf_messages"] = []

    _render_messages(st.session_state["pdf_messages"], pdf_show_sources)

    pdf_prompt = st.text_input("输入你的问题", key="pdf_prompt_input")
    pdf_send = st.button("发送", key="pdf_send")
    if pdf_send and pdf_prompt.strip():
        st.session_state["pdf_messages"].append({"role": "user", "content": pdf_prompt})
        history_context = st.session_state["pdf_messages"][:-1]
        with st.spinner("处理中..."):
            try:
                if pdf_mode == "RAG":
                    if selected_file is None:
                        raise ValueError("请先上传 PDF 文件")
                    file_path = f"./data/{selected_file.name}"
                    answer, docs = utils.rag_with_pdf(
                        file_path=file_path, prompt=pdf_prompt, chat_history=history_context
                    )
                    st.session_state["pdf_messages"].append(
                        {"role": "assistant", "content": answer, "docs": docs, "mode": "rag"}
                    )
                else:
                    answer = utils.ask_gemini(pdf_prompt, chat_history=history_context)
                    st.session_state["pdf_messages"].append(
                        {"role": "assistant", "content": answer, "mode": "normal"}
                    )
            except Exception as e:
                st.session_state["pdf_messages"].append(
                    {"role": "assistant", "content": str(e), "mode": "error"}
                )
        st.rerun()
