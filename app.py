# interface do projeto. pra rodar: streamlit run app.py
import os
import streamlit as st
from langchain_chroma.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from criar_db import pegar_embeddings, CAMINHO_DB

load_dotenv()

PROVEDOR_CHAT = os.getenv("PROVEDOR_CHAT", "openai")

# nota mínima pra considerar um trecho relevante (de 0 a 1).
# se usar modelo local e ele nunca acha nada, tente abaixar
NOTA_MINIMA = 0.1

prompt_template = """
Responda a pergunta do usuário:
{pergunta}

com base nessas informações abaixo:

{base_conhecimento}"""


def pegar_modelo():
    if PROVEDOR_CHAT == "lmstudio":
        return ChatOpenAI(
            model=os.getenv("LMSTUDIO_MODELO_CHAT"),
            base_url=os.getenv("LMSTUDIO_URL"),
            api_key="lm-studio",
        )
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODELO_CHAT"),
        base_url=os.getenv("URL_BASE"),
        api_key=os.getenv("OPENAI_API_KEY")
    )


def perguntar(pergunta):
    # carregar o banco de dados
    db = Chroma(persist_directory=CAMINHO_DB, embedding_function=pegar_embeddings())

    # comparar a pergunta do usuario transformada em embeddings com o banco de dados, daí ele compara em cada chunk o que tem mais relação com a pergunta
    resultados = db.similarity_search_with_relevance_scores(pergunta, k=4)# pegar os 4 resultados mais relevantes, quanto maior mais completa e quanto menor mais rápida.
    if len(resultados) == 0 or resultados[0][1] < NOTA_MINIMA:
        return "Não conseguiu encontrar alguma informação relevante na base"

    textos_resultado = []
    for resultado in resultados:
        texto = resultado[0].page_content
        textos_resultado.append(texto)

    base_conhecimento = "\n\n----\n\n".join(textos_resultado)
    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt = prompt.invoke({"pergunta": pergunta, "base_conhecimento": base_conhecimento})

    modelo = pegar_modelo()
    return modelo.invoke(prompt).content



# ---------- tela com o chat ----------
st.set_page_config(page_title="Consulta das apostilas", page_icon="📚")
st.title("Consulta das apostilas")


if "mensagens" not in st.session_state:
    st.session_state.mensagens = []

for mensagem in st.session_state.mensagens:
    with st.chat_message(mensagem["papel"]):
        st.markdown(mensagem["conteudo"])

pergunta = st.chat_input("Escreva sua pergunta:")

if pergunta:
    # faz um registro da pergunta e da resposta na sessão, pra poder mostrar o histórico
    st.session_state.mensagens.append({"papel": "user", "conteudo": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"):
        with st.spinner("Consultando a base e o modelo local..."):
            resposta = perguntar(pergunta)
        st.markdown(resposta)
    st.session_state.mensagens.append(
        {"papel": "assistant", "conteudo": resposta}
    )



