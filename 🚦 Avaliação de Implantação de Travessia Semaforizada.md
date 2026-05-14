# 🚦 Avaliação de Implantação de Travessia Semaforizada

Este aplicativo foi desenvolvido em **Streamlit** para auxiliar engenheiros de tráfego na avaliação da necessidade de implantação de semáforos para pedestres, baseando-se no volume crítico e nos tempos de espera observados.

## 🚀 Funcionalidades

- **Cálculo do Indicador PVer**: Produto do volume de pedestres pelo tempo médio de espera.
- **Análise Estatística**: Cálculo de Intervalos de Confiança (IC) para o Tempo Médio de Espera (TME) e para o PVer.
- **Entrada de Dados Flexível**:
  - Entrada manual de tempos de espera.
  - Importação de dados via arquivo **Excel (.xlsx, .xls)**.
- **Decisão Automatizada**: Classificação entre "Justifica", "Não Justifica" ou "Inconclusivo" com base no critério técnico de PVer Crítico = 4750.

## 🛠️ Como rodar localmente

1. Certifique-se de ter o Python instalado.
2. Instale as dependências:
   ```bash
   pip install streamlit pandas openpyxl
   ```
3. Execute o aplicativo:
   ```bash
   streamlit run app.py
   ```

## 🌐 Hospedagem no Streamlit Cloud

Para hospedar este projeto:
1. Crie um repositório no GitHub e suba os arquivos `app.py`, `requirements.txt` e este `README.md`.
2. Acesse [share.streamlit.io](https://share.streamlit.io/).
3. Conecte sua conta do GitHub e selecione o repositório criado.
4. Clique em **Deploy**!

---
Desenvolvido para análise de engenharia de tráfego.
