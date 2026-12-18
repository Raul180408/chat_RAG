para rodar:

1. baixe as bibliotecas do requirements.txt é só criar um venv e depois rodar 'pip install -r requirements.txt'
2. como o rag com os pdfs já está criado (a pasta db_lmstudio) é só iniciar o streamlit, rode 'streamlit run app.py' e abre no navegador localhost porta 8501
mas se for usar outro provedor sem ser o lmstudio ai tem que configurar no .env e rodar criar_db com o outro proveor e modelo de embedding.
Se for um api_key do chatgpt por exemplo, tem que mudar o provedor, colocar a api_key e o modelo a ser utilizado no .env.

nesse caso a base que está utilizando para consultar são PDFs de apostilas para estudar para o enem.