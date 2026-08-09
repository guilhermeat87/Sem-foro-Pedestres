import io
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd
import streamlit as st

# ============================================================
# CONFIGURAÇÕES GERAIS
# ============================================================

CRITICO_PVER = 4750.0

T_TABELA = {
    0.05: {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
           8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
           15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
           22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
           29: 2.045, 30: 2.042, "inf": 1.960},
    0.10: {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895,
           8: 1.860, 9: 1.833, 10: 1.812, 11: 1.796, 12: 1.782, 13: 1.771, 14: 1.761,
           15: 1.753, 16: 1.746, 17: 1.740, 18: 1.734, 19: 1.729, 20: 1.725, 21: 1.721,
           22: 1.717, 23: 1.714, 24: 1.711, 25: 1.708, 26: 1.706, 27: 1.703, 28: 1.701,
           29: 1.699, 30: 1.697, "inf": 1.645},
}


@dataclass
class ResultadoSemaforoPedestres:
    tipo_travessia: str
    periodo_critico: str
    demanda_horaria: int
    n_amostra: int
    tme: float
    desvio_padrao: float
    erro_e0: float
    tme_ic: Tuple[float, float]
    pver: float
    pver_ic: Tuple[float, float]
    status: str
    decisao: str


# ============================================================
# FUNÇÕES ESTATÍSTICAS
# ============================================================

def t_critico(graus_liberdade: int, alpha: float = 0.05) -> float:
    """Retorna o valor crítico bilateral da distribuição t de Student."""
    if graus_liberdade <= 0:
        raise ValueError("Os graus de liberdade devem ser maiores que zero.")
    tabela = T_TABELA.get(alpha, T_TABELA[0.05])
    return tabela["inf"] if graus_liberdade > 30 else tabela[graus_liberdade]


def calcular_estatisticas_amostra(
    tempos_espera: List[float], alpha: float = 0.05
) -> Tuple[float, float, float, Tuple[float, float]]:
    """Calcula TME, desvio-padrão, margem de erro e IC a partir da amostra de tempos."""
    n = len(tempos_espera)
    if n < 2:
        raise ValueError("São necessárias pelo menos duas observações de tempo.")
    if any(pd.isna(t) for t in tempos_espera):
        raise ValueError("A amostra contém valores vazios.")
    if any(t < 0 for t in tempos_espera):
        raise ValueError("Os tempos de espera não podem ser negativos.")

    tme = sum(tempos_espera) / n
    desvio_padrao = math.sqrt(sum((t - tme) ** 2 for t in tempos_espera) / (n - 1))
    erro_e0 = t_critico(n - 1, alpha) * desvio_padrao / math.sqrt(n)

    return tme, desvio_padrao, erro_e0, (max(0.0, tme - erro_e0), tme + erro_e0)


def avaliar_grupo(
    tipo_travessia: str, periodo: str, demanda_horaria: int,
    tempos_amostra: List[float], alpha: float,
) -> ResultadoSemaforoPedestres:
    """Avalia um grupo de tempos usando a única demanda horária informada."""
    if demanda_horaria <= 0:
        raise ValueError("A demanda horária deve ser maior que zero.")

    tme, desvio_padrao, erro_e0, tme_ic = calcular_estatisticas_amostra(tempos_amostra, alpha)
    pver = demanda_horaria * tme
    pver_inf = demanda_horaria * tme_ic[0]
    pver_sup = demanda_horaria * tme_ic[1]

    if pver_inf > CRITICO_PVER:
        status = "justifica"
        decisao = (
            "JUSTIFICA implantar semáforo para pedestres, pois o produto entre a "
            f"demanda horária e o limite inferior do IC do TME é {pver_inf:.0f}, "
            f"superior ao valor crítico de {CRITICO_PVER:.0f}."
        )
    elif pver_sup < CRITICO_PVER:
        status = "nao_justifica"
        decisao = (
            "NÃO justifica implantar semáforo para pedestres, pois o produto entre a "
            f"demanda horária e o limite superior do IC do TME é {pver_sup:.0f}, "
            f"inferior ao valor crítico de {CRITICO_PVER:.0f}."
        )
    else:
        status = "inconclusivo"
        decisao = (
            f"INCONCLUSIVO, pois o valor crítico de {CRITICO_PVER:.0f} está dentro "
            "do intervalo de confiança do PVer."
        )

    return ResultadoSemaforoPedestres(
        tipo_travessia, periodo, demanda_horaria, len(tempos_amostra),
        tme, desvio_padrao, erro_e0, tme_ic, pver, (pver_inf, pver_sup), status, decisao,
    )


# ============================================================
# PROCESSAMENTO DO EXCEL
# ============================================================

def processar_excel_travessias(
    df: pd.DataFrame, coluna_id: str, coluna_crescente: str, coluna_decrescente: str,
) -> Tuple[pd.DataFrame, List[float], List[float], List[float]]:
    """Classifica os pedestres conforme os tempos preenchidos e soma travessias completas."""
    cols = [coluna_id, coluna_crescente, coluna_decrescente]
    if len(set(cols)) < 3:
        raise ValueError(
            "Selecione três colunas diferentes: identificação, sentido crescente e "
            "sentido decrescente."
        )

    dados = df[cols].copy()
    dados.columns = ["pedestre", "tempo_crescente", "tempo_decrescente"]

    orig_c, orig_d = dados["tempo_crescente"].copy(), dados["tempo_decrescente"].copy()
    dados["tempo_crescente"] = pd.to_numeric(dados["tempo_crescente"], errors="coerce")
    dados["tempo_decrescente"] = pd.to_numeric(dados["tempo_decrescente"], errors="coerce")

    invalidos = (orig_c.notna() & dados["tempo_crescente"].isna()) | (
        orig_d.notna() & dados["tempo_decrescente"].isna()
    )
    if invalidos.any():
        linhas = [str(i + 2) for i in dados.index[invalidos]]
        raise ValueError("Foram encontrados valores não numéricos nas linhas " + ", ".join(linhas) + ".")

    negativos = (dados["tempo_crescente"] < 0).fillna(False) | (dados["tempo_decrescente"] < 0).fillna(False)
    if negativos.any():
        linhas = [str(i + 2) for i in dados.index[negativos]]
        raise ValueError("Foram encontrados tempos negativos nas linhas " + ", ".join(linhas) + ".")

    c_ok = dados["tempo_crescente"].notna()
    d_ok = dados["tempo_decrescente"].notna()
    completa, meia_c, meia_d = c_ok & d_ok, c_ok & ~d_ok, ~c_ok & d_ok

    dados["tipo_travessia"] = "Sem tempo medido"
    dados.loc[completa, "tipo_travessia"] = "Travessia completa"
    dados.loc[meia_c, "tipo_travessia"] = "Meia travessia — crescente"
    dados.loc[meia_d, "tipo_travessia"] = "Meia travessia — decrescente"

    dados["tempo_total_analise"] = float("nan")
    dados.loc[completa, "tempo_total_analise"] = (
        dados.loc[completa, "tempo_crescente"] + dados.loc[completa, "tempo_decrescente"]
    )
    dados.loc[meia_c, "tempo_total_analise"] = dados.loc[meia_c, "tempo_crescente"]
    dados.loc[meia_d, "tempo_total_analise"] = dados.loc[meia_d, "tempo_decrescente"]

    extrair = lambda cond: dados.loc[cond, "tempo_total_analise"].astype(float).tolist()
    return dados, extrair(completa), extrair(meia_c), extrair(meia_d)


# ============================================================
# FUNÇÕES DE INTERFACE
# ============================================================

def selecionar_resultado_principal(
    resultados: List[ResultadoSemaforoPedestres], criterio: str
) -> Optional[ResultadoSemaforoPedestres]:
    """Seleciona o resultado que será destacado."""
    if not resultados:
        return None
    chave = {
        "Maior tempo médio de espera": lambda r: r.tme,
        "Maior PVer médio": lambda r: r.pver,
    }.get(criterio, lambda r: r.pver_ic[0])
    return max(resultados, key=chave)


def exibir_resultado(resultado: ResultadoSemaforoPedestres, principal: bool = False) -> None:
    """Exibe os resultados estatísticos de um grupo."""
    titulo = resultado.tipo_travessia + (" — grupo crítico" if principal else "")

    with st.container(border=True):
        st.subheader(titulo)

        linhas_metricas = [
            [("Demanda horária utilizada", f"{resultado.demanda_horaria} ped/h",
              "Único valor de demanda informado pelo usuário."),
             ("Amostra do grupo", f"{resultado.n_amostra} observações", None),
             ("Tempo médio de espera", f"{resultado.tme:.2f} s", None)],
            [("Desvio-padrão", f"{resultado.desvio_padrao:.2f} s", None),
             ("Margem de erro", f"{resultado.erro_e0:.2f} s", None),
             ("IC do tempo médio", f"[{resultado.tme_ic[0]:.2f}; {resultado.tme_ic[1]:.2f}] s", None)],
            [("PVer médio", f"{resultado.pver:.0f}", "Demanda horária × tempo médio do grupo."),
             ("PVer pelo limite inferior", f"{resultado.pver_ic[0]:.0f}",
              "Demanda horária × limite inferior do IC do TME."),
             ("PVer pelo limite superior", f"{resultado.pver_ic[1]:.0f}", None)],
        ]
        for linha in linhas_metricas:
            for col, (label, valor, ajuda) in zip(st.columns(3), linha):
                col.metric(label, valor, help=ajuda)

        st.caption(f"Intervalo do PVer: [{resultado.pver_ic[0]:.0f}; {resultado.pver_ic[1]:.0f}]")
        {"justifica": st.success, "nao_justifica": st.error}.get(resultado.status, st.warning)(resultado.decisao)


def gerar_excel_resultados(
    dados_classificados: pd.DataFrame, resultados: List[ResultadoSemaforoPedestres]
) -> bytes:
    """Gera um Excel com os dados classificados e os resultados."""
    resumo = pd.DataFrame([{
        "tipo_travessia": r.tipo_travessia, "periodo_critico": r.periodo_critico,
        "demanda_horaria_utilizada_ped_h": r.demanda_horaria, "tamanho_amostra_n": r.n_amostra,
        "tempo_medio_espera_s": r.tme, "desvio_padrao_s": r.desvio_padrao, "margem_erro_s": r.erro_e0,
        "tme_limite_inferior_s": r.tme_ic[0], "tme_limite_superior_s": r.tme_ic[1],
        "pver_medio": r.pver, "pver_limite_inferior": r.pver_ic[0], "pver_limite_superior": r.pver_ic[1],
        "status": r.status, "decisao": r.decisao,
    } for r in resultados])

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        dados_classificados.to_excel(writer, sheet_name="Amostra de tempos", index=False)
        resumo.to_excel(writer, sheet_name="Resultados", index=False)
    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# CONFIGURAÇÃO DA PÁGINA
# ============================================================

st.set_page_config(page_title="Avaliação de Semáforo para Pedestres", page_icon="🚦", layout="wide")
st.title("🚦 Avaliação de Implantação de Travessia Semaforizada")
st.markdown(
    """
    O aplicativo utiliza:

    - **uma única demanda horária de pedestres**, informada manualmente;
    - **uma amostra de tempos de espera**, importada do Excel.

    A demanda horária informada será utilizada para calcular o PVer
    de cada tipo de travessia identificado na amostra.
    """
)

# ============================================================
# BARRA LATERAL
# ============================================================

st.sidebar.header("Configurações estatísticas")

opcoes_alpha = {0.05: "5% — intervalo de confiança de 95%", 0.10: "10% — intervalo de confiança de 90%"}
alpha_selecionado = st.sidebar.selectbox(
    "Nível de significância:", options=list(opcoes_alpha), format_func=lambda v: opcoes_alpha[v]
)
st.sidebar.markdown(f"**PVer crítico:** {CRITICO_PVER:.0f}")
st.sidebar.divider()
st.sidebar.markdown(
    "**Critério positivo**\n\nDemanda horária informada × limite inferior do intervalo "
    "de confiança do TME deve ser superior a 4.750."
)

# ============================================================
# 1. IDENTIFICAÇÃO E DEMANDA
# ============================================================

st.header("1. Identificação e demanda horária")

coluna_periodo, coluna_demanda = st.columns(2)
with coluna_periodo:
    periodo_input = st.text_input("Hora crítica:", value="00:00–00:00")
with coluna_demanda:
    demanda_horaria = st.number_input(
        "Demanda horária de pedestres:", min_value=1, value=1, step=1,
        help="Total de pedestres observados no período crítico. Este único valor será utilizado no cálculo do PVer.",
    )

st.info(
    f"A demanda utilizada nos cálculos será de **{demanda_horaria} pedestres por hora**.\n\n"
    "A quantidade de tempos registrados no Excel será utilizada somente como tamanho da amostra."
)

# ============================================================
# 2. AMOSTRA DOS TEMPOS
# ============================================================

st.header("2. Amostra dos tempos de espera")
st.markdown(
    """
    Estrutura sugerida do arquivo:

    | pedestre | sentido_crescente | sentido_decrescente |
    |---|---:|---:|
    | 1 | 20 | 30 |
    | 2 | 18 | |
    | 3 | | 25 |
    | 4 | 22 | 28 |

    Classificação:

    - dois sentidos preenchidos: travessia completa;
    - somente crescente: meia travessia crescente;
    - somente decrescente: meia travessia decrescente;
    - dois sentidos vazios: registro sem tempo medido.
    """
)

arquivo_excel = st.file_uploader("Selecione o arquivo Excel com os tempos:", type=["xlsx", "xls"])

dados_classificados = None
tempos_completos: List[float] = []
tempos_meia_crescente: List[float] = []
tempos_meia_decrescente: List[float] = []

if arquivo_excel is not None:
    try:
        df_excel = pd.read_excel(arquivo_excel)

        if df_excel.empty:
            st.warning("O arquivo importado não possui registros.")
        elif len(df_excel.columns) < 3:
            st.error("O arquivo deve possuir pelo menos três colunas.")
        else:
            st.subheader("Prévia do arquivo importado")
            st.dataframe(df_excel.head(30), use_container_width=True, hide_index=True)

            cols_disp = df_excel.columns.tolist()
            c1, c2, c3 = st.columns(3)
            with c1:
                coluna_id = st.selectbox("Coluna de identificação do pedestre:", cols_disp, index=0)
            with c2:
                coluna_crescente = st.selectbox(
                    "Coluna do sentido crescente:", cols_disp, index=1 if len(cols_disp) > 1 else 0
                )
            with c3:
                coluna_decrescente = st.selectbox(
                    "Coluna do sentido decrescente:", cols_disp, index=2 if len(cols_disp) > 2 else 0
                )

            dados_classificados, tempos_completos, tempos_meia_crescente, tempos_meia_decrescente = (
                processar_excel_travessias(df_excel, coluna_id, coluna_crescente, coluna_decrescente)
            )

            st.subheader("Classificação da amostra")
            st.dataframe(dados_classificados, use_container_width=True, hide_index=True)

            qtd_completas = len(tempos_completos)
            qtd_mc = len(tempos_meia_crescente)
            qtd_md = len(tempos_meia_decrescente)
            qtd_sem_tempo = int(dados_classificados["tipo_travessia"].eq("Sem tempo medido").sum())

            for col, (label, valor) in zip(st.columns(4), [
                ("Travessias completas", qtd_completas), ("Meias — crescente", qtd_mc),
                ("Meias — decrescente", qtd_md), ("Registros sem tempo", qtd_sem_tempo),
            ]):
                col.metric(label, valor)

            st.subheader("Demanda e amostras utilizadas")
            st.dataframe(
                pd.DataFrame({
                    "Grupo": ["Travessia completa", "Meia travessia — crescente", "Meia travessia — decrescente"],
                    "Demanda horária utilizada": [demanda_horaria] * 3,
                    "Tempos medidos na amostra": [qtd_completas, qtd_mc, qtd_md],
                }),
                use_container_width=True, hide_index=True,
            )

    except Exception as erro:
        st.error(f"Erro ao processar o arquivo Excel: {erro}")

# ============================================================
# 3. CÁLCULO
# ============================================================

# Grupo crítico destacado pelo maior limite inferior do PVer
# (critério mais conservador, coerente com a decisão positiva).
CRITERIO_FINAL = "Maior limite inferior do PVer"

if dados_classificados is not None:
    st.header("3. Cálculo dos resultados")

    if st.button("Calcular resultados", type="primary", use_container_width=True):
        resultados: List[ResultadoSemaforoPedestres] = []
        avisos: List[str] = []

        grupos = [
            ("Travessia completa", tempos_completos),
            ("Meia travessia — crescente", tempos_meia_crescente),
            ("Meia travessia — decrescente", tempos_meia_decrescente),
        ]

        for nome, tempos in grupos:
            if len(tempos) < 2:
                avisos.append(f"{nome}: existem {len(tempos)} tempos medidos. São necessárias pelo menos duas observações.")
                continue
            try:
                resultados.append(avaliar_grupo(nome, periodo_input, demanda_horaria, tempos, alpha_selecionado))
            except ValueError as erro:
                avisos.append(f"{nome}: {erro}")

        if avisos:
            with st.expander("Avisos sobre grupos não calculados", expanded=True):
                for aviso in avisos:
                    st.warning(aviso)

        if not resultados:
            st.error("Nenhum grupo possui pelo menos duas observações válidas de tempo.")
        else:
            resultado_principal = selecionar_resultado_principal(resultados, CRITERIO_FINAL)

            st.divider()
            st.header("📊 Resultados da análise")
            for resultado in resultados:
                exibir_resultado(resultado, principal=(resultado is resultado_principal))

            st.divider()
            st.header("Conclusão principal")
            st.write(
                "O grupo crítico foi selecionado pelo maior produto entre a demanda "
                "horária e o limite inferior do IC do tempo médio."
            )

            if resultado_principal is not None:
                st.markdown(f"**Grupo crítico:** {resultado_principal.tipo_travessia}")
                st.markdown(f"**Demanda horária utilizada:** {demanda_horaria} ped/h")
                {"justifica": st.success, "nao_justifica": st.error}.get(
                    resultado_principal.status, st.warning
                )(resultado_principal.decisao)

            arquivo_resultado = gerar_excel_resultados(dados_classificados, resultados)
            st.download_button(
                label="Baixar resultados em Excel", data=arquivo_resultado,
                file_name="resultado_travessias_pedestres.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

st.sidebar.divider()
st.sidebar.markdown("Aplicativo para análise de engenharia de tráfego.")
