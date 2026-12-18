import os
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

PASTA_BASE = "base"
PROVEDOR = os.getenv("PROVEDOR_EMBEDDING", "openai")
CAMINHO_DB = "db_" + PROVEDOR


def limpar_texto(texto: str) -> str:
    # tira caracteres que não são utf-8, pra evitar problemas de encoding
    return texto.encode("utf-8", errors="ignore").decode("utf-8")


def pegar_embeddings(): # pega o modelo de embeddings de acordo com o provedor
    if PROVEDOR == "lmstudio":
        return OpenAIEmbeddings(
            model=os.getenv("LMSTUDIO_MODELO_EMBEDDING"),
            base_url=os.getenv("LMSTUDIO_URL"),
            api_key="lm-studio",
            check_embedding_ctx_length=False,
            chunk_size=50, # quantidade de tokens que o modelo de embedding vai processar por vez, quanto menor mais rápido, mas menos preciso
        )
    return OpenAIEmbeddings(
        model=os.getenv("OPENAI_MODELO_EMBEDDING"),
        base_url=os.getenv("URL_BASE"),
        api_key=os.getenv("OPENAI_API_KEY"),
        check_embedding_ctx_length=False,
        chunk_size=100,
    )


def criar_db():
    documentos = carregar_documentos()
    chunks = dividir_chunks(documentos)
    vetorizar_chunks(chunks)


def carregar_documentos():
    documentos = []
    for arquivo_pdf in Path(PASTA_BASE).glob("*.pdf"):
        leitor = PdfReader(arquivo_pdf)
        for num_pagina, pagina in enumerate(leitor.pages):
            texto_bruto = pagina.extract_text() or ""
            texto = limpar_texto(texto_bruto)
            if texto.strip():
                documentos.append(
                    Document(
                        page_content=texto,
                        metadata={"source": str(arquivo_pdf), "page": num_pagina}
                    )
                )
    return documentos


def dividir_chunks(documentos):
    separador_documentos = RecursiveCharacterTextSplitter(
        chunk_size=1000,# aqui ele vai dividir o texto em pedaços de 1000 caracteres, diferente do chunk_size do modelo de embedding, que é a quantidade de tokens que o modelo vai processar por vez aqui é só pra dividir o texto em pedaços menores.
        chunk_overlap=200,# faz uma sobreposição de 200 caracteres entre os pedaços, pra não perder contexto
        length_function=len,# usa a função len pra contar o tamanho do texto tipo um len(texto) mesmo, mas poderia ser uma função que contasse tokens, por exemplo
        add_start_index=True # só pra saber o índice de onde cada chunck começa e termina
    )
    chunks = separador_documentos.split_documents(documentos)
    chunks_validos = [c for c in chunks if c.page_content and c.page_content.strip()]
    print(f"Total de chunks válidos: {len(chunks_validos)}")
    return chunks_validos


def vetorizar_chunks(chunks):
    Chroma.from_documents(chunks, pegar_embeddings(), persist_directory=CAMINHO_DB)
    print("Banco de Dados criado com sucesso!")

# só executa a criação do banco de dados se rodar diretamente o criar_db.py, não quando importar ele em outro arquivo
if __name__ == "__main__":
    criar_db()
