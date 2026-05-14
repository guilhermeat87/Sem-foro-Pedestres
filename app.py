import streamlit as st
import pandas as pd
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

# --- Lógica de Cálculo ---

CRITICO_PVER = 4750.0

T_TABELA = {
    0.05: {
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
        13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
        19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
        25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
        "inf": 1.960,
    },
    0.10: {
        7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812, 11: 1.796, 12: 1.782,
        13: 1.771, 14: 1.761, 15: 1.753, 16: 1.746, 17: 1.740, 18: 1.734,
        19: 1.729, 20: 1.725, 21: 1.721, 22: 1.717, 23: 1.714, 24: 1.711,
        25: 1.708, 26: 1.706, 27: 1.703, 28: 1.701, 29: 1.699, 30: 1.697,
        "inf": 1.645,
    }
}

def t_critico(gl: int, alpha: float = 0.05) -> float:
    tab = T_TABELA.get(alpha, T_TABELA[0.05])
    if gl >= 30:
        return tab["inf"]
    if gl <= 7:
        return tab[7]
    return tab.get(gl, tab["inf"])

@dataclass
class ResultadoSemaforoPedestres:
    periodo_critico: str
    N: int
    n_amostra: int
    tme: float
    desvio_padrao: float
    erro_e0: float
    tme_ic: Tuple[float, float]
    pver: float
    pver_ic: Tuple[float, float]
    decisao: str

def calcular_tme_S_e0(
    tempos_espera_s: List[float],
    N_populacao: int,
    alpha: float = 0.05,
) -> Tuple[float, float, float, Tuple[float, float]]:
    n = len(tempos_espera_s)
    tme = sum(tempos_espera_s) / n
    soma2 = sum((x - tme) ** 2 for x in tempos_espera_s)
    S = math.sqrt(soma2 / (n - 1))
    gl = n - 1
    tcrit = t_critico(gl, alpha=alpha)
    n_eff = min(n, N_populacao)
    fpc = 1.0 if N_populacao <= 1 else math.sqrt((N_populacao - n_eff) / (N_populacao - 1))
    SE = (S / math.sqrt(n)) * fpc
    e0 = tcrit * SE
    ic = (tme - e0, tme + e0)
    return tme, S, e0, ic

def avaliar_semaforo_pedestres(
    periodo: str,
    N: int,
    tempos_espera_s: List[float],
    alpha: float = 0.05,
) -> ResultadoSemaforoPedestres:
    tme, S, e0, tme_ic = calcular_tme_S_e0(tempos_espera_s, N_populacao=N, alpha=alpha)
    pver = tme * N
    LI = pver - (e0 * N)
    LS = pver + (e0 * N)

    if LI > CRITICO_PVER:
        decisao = f"JUSTIFICA implantar semáforo de pedestres (LI > {CRITICO_PVER:.0f})"
    elif LS < CRITICO_PVER:
        decisao = f"NÃO justifica implantar semáforo (LS < {CRITICO_PVER:.0f})"
    else:
        decisao = f"INCONCLUSIVO (LI ≤ {CRITICO_PVER:.0f} ≤ LS) — requer análises complementares"

    return ResultadoSemaforoPedestres(
        periodo_critico=periodo,
        N=N,
        n_amostra=len(tempos_espera_s),
        tme=tme,
        desvio_padrao=S,
        erro_e0=e0,
        tme_ic=tme_ic,
        pver=pver,
        pver_ic=(LI, LS),
        decisao=decisao,
    )

# --- Interface Streamlit ---

st.set_page_config(page_title="Avaliação de Semáforo para Pedestres", layout="wide")

st.title("🚦 Avaliação de Implantação de Travessia Semaforizada")
st.markdown("""
Este aplicativo avalia a necessidade de implantação de semáforos para pedestres com base no volume crítico e tempos de espera.
""")

st.sidebar.header("Configurações")
alpha_opcoes = {0.05: "5% (Padrão)", 0.10: "10%"}
alpha_selecionado = st.sidebar.selectbox("Nível de Significância (α):", options=list(alpha_opcoes.keys()), format_func=lambda x: alpha_opcoes[x])
st.sidebar.markdown(f"**PVer Crítico:** {CRITICO_PVER:.0f} (Fixo)")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Volume Crítico de Pedestres")
    periodo_input = st.text_input("Horário Crítico (ex: 07:00-08:00):", value="07:00-08:00")
    volume_input = st.number_input("Volume Crítico (ped/h):", min_value=1, value=119, step=1)

with col2:
    st.header("2. Tempos de Espera (s)")
    tab_manual, tab_upload = st.tabs(["Entrada Manual", "Importar Excel"])
    
    tempos_lista = []
    
    with tab_manual:
        default_tempos = "23, 8, 81, 18, 12, 97, 68, 9, 34, 18, 31, 77, 85, 64, 17, 44, 13, 31, 27, 55, 23, 64, 76"
        tempos_text = st.text_area("Insira os tempos separados por vírgula ou linha:", value=default_tempos, height=150)
        if tempos_text:
            try:
                tempos_lista = [float(x.strip()) for x in tempos_text.replace('\n', ',').split(',') if x.strip()]
            except ValueError:
                st.error("Erro: Insira apenas números válidos na entrada manual.")

    with tab_upload:
        uploaded_file = st.file_uploader("Selecione o arquivo Excel (.xlsx ou .xls)", type=["xlsx", "xls"])
        if uploaded_file:
            try:
                df_excel = pd.read_excel(uploaded_file)
                st.write("Prévia dos dados importados:")
                st.dataframe(df_excel.head(), use_container_width=True)
                
                coluna_selecionada = st.selectbox("Selecione a coluna com os tempos de espera:", options=df_excel.columns)
                tempos_lista = df_excel[coluna_selecionada].dropna().astype(float).tolist()
                st.success(f"{len(tempos_lista)} tempos carregados do Excel.")
            except Exception as e:
                st.error(f"Erro ao ler o arquivo Excel: {e}")

if st.button("Calcular Resultado", type="primary"):
    if not periodo_input:
        st.warning("Informe o horário crítico.")
    elif len(tempos_lista) < 2:
        st.warning("Adicione pelo menos 2 tempos de espera.")
    else:
        try:
            resultado = avaliar_semaforo_pedestres(periodo_input, volume_input, tempos_lista, alpha=alpha_selecionado)
            
            st.divider()
            st.header("📊 Resultado da Análise")
            
            res_col1, res_col2, res_col3 = st.columns(3)
            res_col1.metric("Período Crítico", resultado.periodo_critico)
            res_col2.metric("Volume (N)", f"{resultado.N} ped/h")
            res_col3.metric("Amostra (n)", f"{resultado.n_amostra} obs")

            st.subheader("Tempos de Espera")
            tme_col1, tme_col2, tme_col3 = st.columns(3)
            tme_col1.metric("TME Médio", f"{resultado.tme:.2f} s")
            tme_col2.metric("Intervalo de Confiança TME", f"[{resultado.tme_ic[0]:.2f}, {resultado.tme_ic[1]:.2f}] s")
            tme_col3.metric("Erro (e0)", f"{resultado.erro_e0:.2f} s")
            
            st.info(f"**Desvio Padrão (S):** {resultado.desvio_padrao:.2f} s")

            st.subheader("Indicador PVer (Produto Volume x Espera)")
            pver_col1, pver_col2 = st.columns(2)
            pver_col1.metric("PVer Calculado", f"{resultado.pver:.0f}")
            pver_col2.metric("Intervalo de Confiança PVer", f"[{resultado.pver_ic[0]:.0f}, {resultado.pver_ic[1]:.0f}]")

            st.markdown(f"### Decisão Final")
            st.info(f"**{resultado.decisao}**")
            
            if "JUSTIFICA" in resultado.decisao:
                st.success("A implantação do semáforo é recomendada.")
            elif "NÃO justifica" in resultado.decisao:
                st.error("A implantação do semáforo não é recomendada.")
            else:
                st.warning("Os dados são inconclusivos. Recomenda-se coletar mais amostras.")

        except Exception as e:
            st.error(f"Erro ao processar os cálculos: {e}")

st.sidebar.markdown("---")
st.sidebar.markdown("Desenvolvido para análise de engenharia de tráfego.")
