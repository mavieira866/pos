import streamlit as st

from core.gemini_client import create_client
from strategies.tree_of_thoughts import run_tree_of_thoughts

MODEL = "gemini-3.1-flash-lite"

st.set_page_config(page_title="Reasoning Chat — ToT v3", page_icon="🧠", layout="wide")
st.title("Reasoning Chat")
st.caption("Tree of Thoughts — geração, avaliação e seleção de caminhos")

with st.sidebar:
    st.subheader("Configurações")
    st.code(MODEL)
    if st.button("Nova conversa", use_container_width=True):
        st.session_state.pop("messages", None)
        st.session_state.pop("client", None)
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

try:
    if "client" not in st.session_state:
        st.session_state.client = create_client()
except Exception as exc:
    st.error(f"Falha ao inicializar Gemini: {exc}")
    st.stop()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("tot_result"):
            with st.expander("Inspecionar árvore ToT", expanded=False):
                result = message["tot_result"]
                st.markdown(f"**Problema:** {result['problem_summary']}")
                for branch in result["branches"]:
                    selected = branch["id"] == result["selected_branch_id"]
                    status = "SELECIONADO" if selected else "AVALIADO"
                    with st.container(border=True):
                        st.markdown(f"**{branch['id']} — {branch['title']}** · `{status}`")
                        st.write(f"Abordagem: {branch['approach']}")
                        st.write(f"Raciocínio: {branch['reasoning']}")
                        evaluation = branch["evaluation"]
                        st.write(f"Avaliação: {evaluation['score']}/5")
                        st.write(f"Justificativa: {evaluation['rationale']}")
                        st.write(f"Pontos fortes: {evaluation['strengths']}")
                        st.write(f"Limitações: {evaluation['limitations']}")
                st.markdown(f"**Justificativa da seleção:** {result['selection_rationale']}")

prompt = st.chat_input("Descreva um problema ou faça uma pergunta...")
if prompt:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Gerando, avaliando e selecionando os caminhos..."):
                result = run_tree_of_thoughts(
                    client=st.session_state.client,
                    model_name=MODEL,
                    user_prompt=prompt,
                    conversation_context=history,
                )
                st.markdown(result.answer)
                with st.expander("Inspecionar árvore ToT", expanded=True):
                    st.markdown(f"**Problema:** {result.problem_summary}")
                    for branch in result.branches:
                        selected = branch["id"] == result.selected_branch_id
                        status = "SELECIONADO" if selected else "AVALIADO"
                        with st.container(border=True):
                            st.markdown(f"**{branch['id']} — {branch['title']}** · `{status}`")
                            st.write(f"Abordagem: {branch['approach']}")
                            st.write(f"Raciocínio: {branch['reasoning']}")
                            evaluation = branch["evaluation"]
                            st.write(f"Avaliação: {evaluation['score']}/5")
                            st.write(f"Justificativa: {evaluation['rationale']}")
                            st.write(f"Pontos fortes: {evaluation['strengths']}")
                            st.write(f"Limitações: {evaluation['limitations']}")
                    st.markdown(f"**Justificativa da seleção:** {result.selection_rationale}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": result.answer,
                "tot_result": result.to_dict(),
            })
        except Exception as exc:
            error_message = f"Falha no processamento ToT: {exc}"
            st.error(error_message)
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
            })
