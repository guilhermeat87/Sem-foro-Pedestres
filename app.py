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
    0.05: {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        11: 2.201,
        12: 2.179,
        13: 2.160,
        14: 2.145,
        15: 2.131,
        16: 2.120,
        17: 2.110,
        18: 2.101,
        19: 2.093,
        20: 2.086,
        21: 2.080,
        22: 2.074,
        23: 2.069,
        24: 2.064,
        25: 2.060,
        26: 2.056,
        27: 2.052,
        28: 2.048,
        29: 2.045,
        30: 2.042,
        "inf": 1.960,
    },
    0.10: {
        1: 6.314,
        2: 2.920,
        3: 2.353,
        4: 2.132,
        5: 2.015,
        6: 1.943,
        7: 1.895,
        8: 1.860,
        9: 1.833,
        10: 1.812,
        11: 1.796,
        12: 1.782,
        13: 1.771,
        14: 1.761,
        15: 1.753,
        16: 1.746,
        17: 1.740,
        18: 1.734,
        19: 1.729,
        20: 1.725,
        21: 1.721,
        22: 1.717,
        23: 1.714,
        24: 1.711,
        25: 1.708,
        26: 1.706,
        27: 1.703,
        28: 1.701,
        29: 1.699,
        30: 1.697,
        "inf": 1.645,
    },
}


# ============================================================
# ESTRUTURA DOS RESULTADOS
# ============================================================

@dataclass
class ResultadoSemaforoPedestres:
    tipo_travessia: str
    periodo_critico: str

    # Valor informado manualmente.
    demanda_horaria: int

    # Quantidade de tempos medidos no Excel.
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

def t_critico(
    graus_liberdade: int,
    alpha: float = 0.05,
) -> float:
    """
    Retorna o valor crítico bilateral da distribuição t de Student.

    Para graus de liberdade maiores que 30, utiliza aproximação normal.
    """

    tabela = T_TABELA.get(alpha, T_TABELA[0.05])

    if graus_liberdade <= 0:
        raise ValueError(
            "Os graus de liberdade devem ser maiores que zero."
        )

    if graus_liberdade > 30:
        return tabela["inf"]

    return tabela[graus_liberdade]


def calcular_estatisticas_amostra(
    tempos_espera: List[float],
    alpha: float = 0.05,
) -> Tuple[float, float, float, Tuple[float, float]]:
    """
    Calcula as estatísticas utilizando somente a amostra de tempos.

    A demanda horária não participa do cálculo da média,
    do desvio-padrão ou do intervalo de confiança do TME.

    Retorna:
    - tempo médio de espera;
    - desvio-padrão amostral;
    - margem de erro;
    - intervalo de confiança do tempo médio.
    """

    n = len(tempos_espera)

    if n < 2:
        raise ValueError(
            "São necessárias pelo menos duas observações de tempo "
            "para calcular o intervalo de confiança."
        )

    if any(pd.isna(tempo) for tempo in tempos_espera):
        raise ValueError(
            "A amostra contém valores vazios."
        )

    if any(tempo < 0 for tempo in tempos_espera):
        raise ValueError(
            "Os tempos de espera não podem ser negativos."
        )

    tme = sum(tempos_espera) / n

    soma_quadrados = sum(
        (tempo - tme) ** 2
        for tempo in tempos_espera
    )

    desvio_padrao = math.sqrt(
        soma_quadrados / (n - 1)
    )

    graus_liberdade = n - 1

    valor_t = t_critico(
        graus_liberdade=graus_liberdade,
        alpha=alpha,
    )

    erro_padrao = desvio_padrao / math.sqrt(n)

    erro_e0 = valor_t * erro_padrao

    limite_inferior = max(0.0, tme - erro_e0)
    limite_superior = tme + erro_e0

    return (
        tme,
        desvio_padrao,
        erro_e0,
        (
            limite_inferior,
            limite_superior,
        ),
    )


def avaliar_grupo(
    tipo_travessia: str,
    periodo: str,
    demanda_horaria: int,
    tempos_amostra: List[float],
    alpha: float,
) -> ResultadoSemaforoPedestres:
    """
    Avalia um grupo de travessias.

    A demanda horária é informada pelo usuário e utilizada no PVer.

    A amostra de tempos é utilizada somente para calcular:
    - TME;
    - desvio-padrão;
    - margem de erro;
    - intervalo de confiança do TME.
    """

    if demanda_horaria <= 0:
        raise ValueError(
            "A demanda horária deve ser maior que zero."
        )

    tme, desvio, erro, tme_ic = calcular_estatisticas_amostra(
        tempos_espera=tempos_amostra,
        alpha=alpha,
    )

    # O valor da demanda horária é aplicado somente nesta etapa.
    pver = demanda_horaria * tme

    pver_limite_inferior = (
        demanda_horaria * tme_ic[0]
    )

    pver_limite_superior = (
        demanda_horaria * tme_ic[1]
    )

    if pver_limite_inferior > CRITICO_PVER:
        status = "justifica"

        decisao = (
            "JUSTIFICA implantar semáforo para pedestres, pois o "
            "produto entre a demanda horária e o limite inferior "
            f"do IC do TME é {pver_limite_inferior:.0f}, superior "
            f"ao valor crítico de {CRITICO_PVER:.0f}."
        )

    elif pver_limite_superior < CRITICO_PVER:
        status = "nao_justifica"

        decisao = (
            "NÃO justifica implantar semáforo para pedestres, pois "
            "o produto entre a demanda horária e o limite superior "
            f"do IC do TME é {pver_limite_superior:.0f}, inferior "
            f"ao valor crítico de {CRITICO_PVER:.0f}."
        )

    else:
        status = "inconclusivo"

        decisao = (
            "INCONCLUSIVO, pois o valor crítico de "
            f"{CRITICO_PVER:.0f} está dentro do intervalo "
            "de confiança do PVer."
        )

    return ResultadoSemaforoPedestres(
        tipo_travessia=tipo_travessia,
        periodo_critico=periodo,
        demanda_horaria=demanda_horaria,
        n_amostra=len(tempos_amostra),
        tme=tme,
        desvio_padrao=desvio,
        erro_e0=erro,
        tme_ic=tme_ic,
        pver=pver,
        pver_ic=(
            pver_limite_inferior,
            pver_limite_superior,
        ),
        status=status,
        decisao=decisao,
    )


# ============================================================
# PROCESSAMENTO DO EXCEL
# ============================================================

def processar_excel_travessias(
    df: pd.DataFrame,
    coluna_id: str,
    coluna_crescente: str,
    coluna_decrescente: str,
) -> Tuple[
    pd.DataFrame,
    List[float],
    List[float],
    List[float],
]:
    """
    Classifica os registros do Excel.

    Regras:
    - crescente e decrescente preenchidos:
      travessia completa;
    - somente crescente preenchido:
      meia travessia crescente;
    - somente decrescente preenchido:
      meia travessia decrescente;
    - ambos vazios:
      sem tempo medido.

    Para a travessia completa, o tempo de análise é a soma:
    tempo crescente + tempo decrescente.
    """

    colunas_escolhidas = [
        coluna_id,
        coluna_crescente,
        coluna_decrescente,
    ]

    if len(set(colunas_escolhidas)) < 3:
        raise ValueError(
            "Selecione três colunas diferentes: identificação, "
            "sentido crescente e sentido decrescente."
        )

    dados = df[colunas_escolhidas].copy()

    dados = dados.rename(
        columns={
            coluna_id: "pedestre",
            coluna_crescente: "tempo_crescente",
            coluna_decrescente: "tempo_decrescente",
        }
    )

    # Mantém os valores originais para identificar entradas inválidas.
    original_crescente = dados["tempo_crescente"].copy()
    original_decrescente = dados["tempo_decrescente"].copy()

    dados["tempo_crescente"] = pd.to_numeric(
        dados["tempo_crescente"],
        errors="coerce",
    )

    dados["tempo_decrescente"] = pd.to_numeric(
        dados["tempo_decrescente"],
        errors="coerce",
    )

    invalido_crescente = (
        original_crescente.notna()
        & dados["tempo_crescente"].isna()
    )

    invalido_decrescente = (
        original_decrescente.notna()
        & dados["tempo_decrescente"].isna()
    )

    registros_invalidos = (
        invalido_crescente
        | invalido_decrescente
    )

    if registros_invalidos.any():
        linhas = [
            str(indice + 2)
            for indice in dados.index[registros_invalidos]
        ]

        raise ValueError(
            "Foram encontrados valores não numéricos nas linhas "
            + ", ".join(linhas)
            + "."
        )

    registros_negativos = (
        (dados["tempo_crescente"] < 0).fillna(False)
        |
        (dados["tempo_decrescente"] < 0).fillna(False)
    )

    if registros_negativos.any():
        linhas = [
            str(indice + 2)
            for indice in dados.index[registros_negativos]
        ]

        raise ValueError(
            "Foram encontrados tempos negativos nas linhas "
            + ", ".join(linhas)
            + "."
        )

    crescente_preenchido = (
        dados["tempo_crescente"].notna()
    )

    decrescente_preenchido = (
        dados["tempo_decrescente"].notna()
    )

    condicao_completa = (
        crescente_preenchido
        & decrescente_preenchido
    )

    condicao_meia_crescente = (
        crescente_preenchido
        & ~decrescente_preenchido
    )

    condicao_meia_decrescente = (
        ~crescente_preenchido
        & decrescente_preenchido
    )

    condicao_sem_tempo = (
        ~crescente_preenchido
        & ~decrescente_preenchido
    )

    dados["tipo_travessia"] = "Sem tempo medido"

    dados.loc[
        condicao_completa,
        "tipo_travessia",
    ] = "Travessia completa"

    dados.loc[
        condicao_meia_crescente,
        "tipo_travessia",
    ] = "Meia travessia — crescente"

    dados.loc[
        condicao_meia_decrescente,
        "tipo_travessia",
    ] = "Meia travessia — decrescente"

    dados["tempo_total_analise"] = float("nan")

    # Travessia completa: soma das duas esperas.
    dados.loc[
        condicao_completa,
        "tempo_total_analise",
    ] = (
        dados.loc[
            condicao_completa,
            "tempo_crescente",
        ]
        +
        dados.loc[
            condicao_completa,
            "tempo_decrescente",
        ]
    )

    # Meia travessia crescente.
    dados.loc[
        condicao_meia_crescente,
        "tempo_total_analise",
    ] = dados.loc[
        condicao_meia_crescente,
        "tempo_crescente",
    ]

    # Meia travessia decrescente.
    dados.loc[
        condicao_meia_decrescente,
        "tempo_total_analise",
    ] = dados.loc[
        condicao_meia_decrescente,
        "tempo_decrescente",
    ]

    dados.loc[
        condicao_sem_tempo,
        "tempo_total_analise",
    ] = float("nan")

    tempos_completos = (
        dados.loc[
            condicao_completa,
            "tempo_total_analise",
        ]
        .astype(float)
        .tolist()
    )

    tempos_meia_crescente = (
        dados.loc[
            condicao_meia_crescente,
            "tempo_total_analise",
        ]
        .astype(float)
        .tolist()
    )

    tempos_meia_decrescente = (
        dados.loc[
            condicao_meia_decrescente,
            "tempo_total_analise",
        ]
        .astype(float)
        .tolist()
    )

    return (
        dados,
        tempos_completos,
        tempos_meia_crescente,
        tempos_meia_decrescente,
    )


# ============================================================
# FUNÇÕES DE INTERFACE
# ============================================================

def selecionar_resultado_principal(
    resultados: List[ResultadoSemaforoPedestres],
    criterio: str,
) -> Optional[ResultadoSemaforoPedestres]:
    """
    Seleciona o grupo principal sem misturar os grupos.
    """

    if not resultados:
        return None

    if criterio == "Maior demanda horária":
        return max(
            resultados,
            key=lambda resultado: resultado.demanda_horaria,
        )

    if criterio == "Maior PVer médio":
        return max(
            resultados,
            key=lambda resultado: resultado.pver,
        )

    return max(
        resultados,
        key=lambda resultado: resultado.pver_ic[0],
    )


def exibir_resultado(
    resultado: ResultadoSemaforoPedestres,
    principal: bool = False,
) -> None:
    """
    Exibe o resultado de um grupo.
    """

    titulo = resultado.tipo_travessia

    if principal:
        titulo += " — resultado principal"

    with st.container(border=True):
        st.subheader(titulo)

        coluna1, coluna2, coluna3 = st.columns(3)

        coluna1.metric(
            "Demanda horária informada",
            f"{resultado.demanda_horaria} ped/h",
            help=(
                "Valor informado pelo usuário. Essa é a demanda "
                "utilizada no cálculo do PVer."
            ),
        )

        coluna2.metric(
            "Amostra de tempos",
            f"{resultado.n_amostra} observações",
            help=(
                "Quantidade de pedestres com tempo de espera "
                "medido no arquivo Excel."
            ),
        )

        coluna3.metric(
            "Tempo médio de espera",
            f"{resultado.tme:.2f} s",
        )

        coluna4, coluna5, coluna6 = st.columns(3)

        coluna4.metric(
            "Desvio-padrão amostral",
            f"{resultado.desvio_padrao:.2f} s",
        )

        coluna5.metric(
            "Margem de erro",
            f"{resultado.erro_e0:.2f} s",
        )

        coluna6.metric(
            "IC do tempo médio",
            (
                f"[{resultado.tme_ic[0]:.2f}; "
                f"{resultado.tme_ic[1]:.2f}] s"
            ),
        )

        coluna7, coluna8, coluna9 = st.columns(3)

        coluna7.metric(
            "PVer médio",
            f"{resultado.pver:.0f}",
            help=(
                "Demanda horária informada × tempo médio "
                "de espera da amostra."
            ),
        )

        coluna8.metric(
            "PVer pelo limite inferior",
            f"{resultado.pver_ic[0]:.0f}",
            help=(
                "Demanda horária informada × limite inferior "
                "do intervalo de confiança do TME."
            ),
        )

        coluna9.metric(
            "PVer pelo limite superior",
            f"{resultado.pver_ic[1]:.0f}",
        )

        st.caption(
            "Intervalo de confiança do PVer: "
            f"[{resultado.pver_ic[0]:.0f}; "
            f"{resultado.pver_ic[1]:.0f}]"
        )

        if resultado.status == "justifica":
            st.success(resultado.decisao)

        elif resultado.status == "nao_justifica":
            st.error(resultado.decisao)

        else:
            st.warning(resultado.decisao)


def gerar_excel_resultados(
    dados_classificados: pd.DataFrame,
    resultados: List[ResultadoSemaforoPedestres],
) -> bytes:
    """
    Gera arquivo Excel com:
    - dados classificados;
    - resultados estatísticos;
    - separação entre demanda horária e amostra.
    """

    resumo = pd.DataFrame(
        [
            {
                "tipo_travessia": resultado.tipo_travessia,
                "periodo_critico": resultado.periodo_critico,
                "demanda_horaria_informada_ped_h": (
                    resultado.demanda_horaria
                ),
                "tamanho_amostra_tempos_n": resultado.n_amostra,
                "tempo_medio_espera_s": resultado.tme,
                "desvio_padrao_amostral_s": (
                    resultado.desvio_padrao
                ),
                "margem_erro_s": resultado.erro_e0,
                "tme_limite_inferior_s": resultado.tme_ic[0],
                "tme_limite_superior_s": resultado.tme_ic[1],
                "pver_medio": resultado.pver,
                "pver_limite_inferior": resultado.pver_ic[0],
                "pver_limite_superior": resultado.pver_ic[1],
                "status": resultado.status,
                "decisao": resultado.decisao,
            }
            for resultado in resultados
        ]
    )

    buffer = io.BytesIO()

    with pd.ExcelWriter(
        buffer,
        engine="openpyxl",
    ) as writer:
        dados_classificados.to_excel(
            writer,
            sheet_name="Amostra de tempos",
            index=False,
        )

        resumo.to_excel(
            writer,
            sheet_name="Resultados",
            index=False,
        )

    buffer.seek(0)

    return buffer.getvalue()


# ============================================================
# CONFIGURAÇÃO DA PÁGINA
# ============================================================

st.set_page_config(
    page_title="Avaliação de Semáforo para Pedestres",
    page_icon="🚦",
    layout="wide",
)

st.title(
    "🚦 Avaliação de Implantação de Travessia Semaforizada"
)

st.markdown(
    """
    O aplicativo trata separadamente:

    - **demanda horária:** valor total informado manualmente e utilizado
      no cálculo do critério;
    - **amostra de tempos:** registros do Excel utilizados para calcular
      o tempo médio e seu intervalo de confiança.

    A quantidade de tempos medidos **não é utilizada automaticamente como
    demanda horária**.
    """
)


# ============================================================
# BARRA LATERAL
# ============================================================

st.sidebar.header("Configurações estatísticas")

opcoes_alpha = {
    0.05: "5% — intervalo de confiança de 95%",
    0.10: "10% — intervalo de confiança de 90%",
}

alpha_selecionado = st.sidebar.selectbox(
    "Nível de significância:",
    options=list(opcoes_alpha.keys()),
    format_func=lambda valor: opcoes_alpha[valor],
)

st.sidebar.markdown(
    f"**PVer crítico:** {CRITICO_PVER:.0f}"
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Critério positivo**

    Demanda horária informada × limite inferior do IC do TME
    deve ser superior a 4.750.
    """
)


# ============================================================
# 1. IDENTIFICAÇÃO
# ============================================================

st.header("1. Identificação da análise")

periodo_input = st.text_input(
    "Período crítico:",
    value="07:00–08:00",
)


# ============================================================
# 2. DEMANDA HORÁRIA
# ============================================================

st.header("2. Demanda horária de pedestres")

st.info(
    """
    Informe a demanda horária contada para cada grupo. Esses valores
    serão utilizados diretamente no cálculo do PVer.

    As demandas não serão obtidas a partir da quantidade de tempos
    medidos no Excel.
    """
)

coluna_demanda1, coluna_demanda2, coluna_demanda3 = st.columns(3)

with coluna_demanda1:
    demanda_completas = st.number_input(
        "Demanda horária — travessias completas:",
        min_value=0,
        value=0,
        step=1,
        help=(
            "Total de pedestres por hora que realiza as duas etapas "
            "da travessia."
        ),
    )

with coluna_demanda2:
    demanda_meia_crescente = st.number_input(
        "Demanda horária — meia travessia crescente:",
        min_value=0,
        value=0,
        step=1,
        help=(
            "Total de pedestres por hora que realiza somente "
            "a travessia no sentido crescente."
        ),
    )

with coluna_demanda3:
    demanda_meia_decrescente = st.number_input(
        "Demanda horária — meia travessia decrescente:",
        min_value=0,
        value=0,
        step=1,
        help=(
            "Total de pedestres por hora que realiza somente "
            "a travessia no sentido decrescente."
        ),
    )

demanda_horaria_total = (
    demanda_completas
    + demanda_meia_crescente
    + demanda_meia_decrescente
)

st.metric(
    "Demanda horária total informada",
    f"{demanda_horaria_total} ped/h",
)


# ============================================================
# 3. AMOSTRA DE TEMPOS
# ============================================================

st.header("3. Amostra dos tempos de espera")

st.markdown(
    """
    O Excel deve conter uma linha por pedestre cujo tempo foi medido.

    Estrutura sugerida:

    | pedestre | sentido_crescente | sentido_decrescente |
    |---|---:|---:|
    | 1 | 20 | 30 |
    | 2 | 18 | |
    | 3 | | 25 |
    | 4 | 22 | 28 |

    - duas colunas preenchidas: travessia completa;
    - somente crescente: meia travessia crescente;
    - somente decrescente: meia travessia decrescente;
    - duas colunas vazias: sem tempo medido.
    """
)

arquivo_excel = st.file_uploader(
    "Selecione o arquivo Excel com a amostra de tempos:",
    type=["xlsx", "xls"],
)

dados_classificados = None

tempos_completos: List[float] = []
tempos_meia_crescente: List[float] = []
tempos_meia_decrescente: List[float] = []

if arquivo_excel is not None:
    try:
        df_excel = pd.read_excel(arquivo_excel)

        if df_excel.empty:
            st.warning(
                "O arquivo importado não possui registros."
            )

        elif len(df_excel.columns) < 3:
            st.error(
                "O arquivo deve possuir pelo menos três colunas."
            )

        else:
            st.subheader("Prévia do arquivo importado")

            st.dataframe(
                df_excel.head(30),
                use_container_width=True,
                hide_index=True,
            )

            colunas_disponiveis = df_excel.columns.tolist()

            coluna1, coluna2, coluna3 = st.columns(3)

            with coluna1:
                coluna_id = st.selectbox(
                    "Coluna de identificação do pedestre:",
                    options=colunas_disponiveis,
                    index=0,
                )

            with coluna2:
                indice_crescente = (
                    1 if len(colunas_disponiveis) > 1 else 0
                )

                coluna_crescente = st.selectbox(
                    "Coluna do sentido crescente:",
                    options=colunas_disponiveis,
                    index=indice_crescente,
                )

            with coluna3:
                indice_decrescente = (
                    2 if len(colunas_disponiveis) > 2 else 0
                )

                coluna_decrescente = st.selectbox(
                    "Coluna do sentido decrescente:",
                    options=colunas_disponiveis,
                    index=indice_decrescente,
                )

            (
                dados_classificados,
                tempos_completos,
                tempos_meia_crescente,
                tempos_meia_decrescente,
            ) = processar_excel_travessias(
                df=df_excel,
                coluna_id=coluna_id,
                coluna_crescente=coluna_crescente,
                coluna_decrescente=coluna_decrescente,
            )

            st.subheader("Classificação da amostra")

            st.dataframe(
                dados_classificados,
                use_container_width=True,
                hide_index=True,
            )

            quantidade_completas = len(
                tempos_completos
            )

            quantidade_meia_crescente = len(
                tempos_meia_crescente
            )

            quantidade_meia_decrescente = len(
                tempos_meia_decrescente
            )

            quantidade_sem_tempo = int(
                dados_classificados[
                    "tipo_travessia"
                ]
                .eq("Sem tempo medido")
                .sum()
            )

            metrica1, metrica2, metrica3, metrica4 = st.columns(4)

            metrica1.metric(
                "Amostra — completas",
                quantidade_completas,
            )

            metrica2.metric(
                "Amostra — meia crescente",
                quantidade_meia_crescente,
            )

            metrica3.metric(
                "Amostra — meia decrescente",
                quantidade_meia_decrescente,
            )

            metrica4.metric(
                "Registros sem tempo",
                quantidade_sem_tempo,
            )

            resumo_demanda_amostra = pd.DataFrame(
                {
                    "Grupo": [
                        "Travessia completa",
                        "Meia travessia — crescente",
                        "Meia travessia — decrescente",
                    ],
                    "Demanda horária informada (N)": [
                        demanda_completas,
                        demanda_meia_crescente,
                        demanda_meia_decrescente,
                    ],
                    "Amostra de tempos (n)": [
                        quantidade_completas,
                        quantidade_meia_crescente,
                        quantidade_meia_decrescente,
                    ],
                }
            )

            st.subheader("Separação entre demanda e amostra")

            st.dataframe(
                resumo_demanda_amostra,
                use_container_width=True,
                hide_index=True,
            )

    except Exception as erro:
        st.error(
            f"Erro ao processar o arquivo Excel: {erro}"
        )


# ============================================================
# 4. CRITÉRIO PARA RESULTADO PRINCIPAL
# ============================================================

if dados_classificados is not None:
    st.header("4. Critério para a conclusão principal")

    criterio_final = st.radio(
        "Selecione o critério:",
        options=[
            "Maior demanda horária",
            "Maior limite inferior do PVer",
            "Maior PVer médio",
        ],
        horizontal=True,
    )

    st.caption(
        "Os grupos são calculados separadamente. O critério acima "
        "serve apenas para indicar qual resultado será destacado."
    )


# ============================================================
# 5. CÁLCULO
# ============================================================

if dados_classificados is not None:
    st.header("5. Cálculo dos resultados")

    calcular = st.button(
        "Calcular resultados",
        type="primary",
        use_container_width=True,
    )

    if calcular:
        resultados: List[ResultadoSemaforoPedestres] = []
        avisos: List[str] = []

        grupos = [
            {
                "nome": "Travessia completa",
                "demanda": demanda_completas,
                "tempos": tempos_completos,
            },
            {
                "nome": "Meia travessia — crescente",
                "demanda": demanda_meia_crescente,
                "tempos": tempos_meia_crescente,
            },
            {
                "nome": "Meia travessia — decrescente",
                "demanda": demanda_meia_decrescente,
                "tempos": tempos_meia_decrescente,
            },
        ]

        for grupo in grupos:
            nome = grupo["nome"]
            demanda = grupo["demanda"]
            tempos = grupo["tempos"]

            if demanda <= 0:
                avisos.append(
                    f"{nome}: demanda horária não informada ou igual a zero."
                )
                continue

            if len(tempos) < 2:
                avisos.append(
                    f"{nome}: existem {len(tempos)} tempos medidos. "
                    "São necessárias pelo menos duas observações."
                )
                continue

            try:
                resultado = avaliar_grupo(
                    tipo_travessia=nome,
                    periodo=periodo_input,
                    demanda_horaria=demanda,
                    tempos_amostra=tempos,
                    alpha=alpha_selecionado,
                )

                resultados.append(resultado)

            except ValueError as erro:
                avisos.append(
                    f"{nome}: {erro}"
                )

        if avisos:
            with st.expander(
                "Avisos sobre grupos não calculados",
                expanded=True,
            ):
                for aviso in avisos:
                    st.warning(aviso)

        if not resultados:
            st.error(
                "Nenhum grupo possui simultaneamente uma demanda horária "
                "maior que zero e pelo menos duas observações de tempo."
            )

        else:
            resultado_principal = selecionar_resultado_principal(
                resultados=resultados,
                criterio=criterio_final,
            )

            st.divider()
            st.header("📊 Resultados")

            for resultado in resultados:
                exibir_resultado(
                    resultado=resultado,
                    principal=(
                        resultado is resultado_principal
                    ),
                )

            st.divider()
            st.header("Conclusão principal")

            if criterio_final == "Maior demanda horária":
                st.write(
                    "O grupo principal foi selecionado por possuir "
                    "a maior demanda horária informada."
                )

            elif criterio_final == "Maior PVer médio":
                st.write(
                    "O grupo principal foi selecionado por possuir "
                    "o maior PVer médio."
                )

            else:
                st.write(
                    "O grupo principal foi selecionado por possuir "
                    "o maior limite inferior do PVer."
                )

            if resultado_principal is not None:
                st.markdown(
                    f"**Grupo principal:** "
                    f"{resultado_principal.tipo_travessia}"
                )

                if resultado_principal.status == "justifica":
                    st.success(
                        resultado_principal.decisao
                    )

                elif resultado_principal.status == "nao_justifica":
                    st.error(
                        resultado_principal.decisao
                    )

                else:
                    st.warning(
                        resultado_principal.decisao
                    )

            arquivo_resultado = gerar_excel_resultados(
                dados_classificados=dados_classificados,
                resultados=resultados,
            )

            st.download_button(
                label="Baixar resultados em Excel",
                data=arquivo_resultado,
                file_name="resultado_travessias_pedestres.xlsx",
                mime=(
                    "application/vnd.openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                ),
                use_container_width=True,
            )


# ============================================================
# NOTA METODOLÓGICA
# ============================================================

st.divider()

with st.expander("Nota metodológica"):
    st.markdown(
        """
        A demanda horária e a amostra de tempos são tratadas como
        informações diferentes.

        **Demanda horária**

        É a quantidade total de pedestres observada ou estimada no período
        crítico para determinado tipo de travessia. Esse valor é informado
        manualmente e utilizado diretamente no cálculo do PVer.

        **Amostra de tempos**

        É formada somente pelos pedestres cujo tempo de espera foi medido.
        A amostra é utilizada para calcular o tempo médio, o desvio-padrão,
        a margem de erro e o intervalo de confiança.

        Por exemplo, um grupo pode apresentar:

        - demanda horária: 120 pedestres por hora;
        - amostra de tempos: 25 observações;
        - tempo médio estimado a partir das 25 observações.

        Nesse caso, o PVer será calculado utilizando a demanda de
        120 pedestres por hora, e não as 25 observações.

        Para as travessias completas, o tempo de análise corresponde à soma
        das duas esperas registradas para o mesmo pedestre.

        As meias travessias são analisadas separadamente por sentido.

        O critério positivo utiliza:

        **demanda horária informada × limite inferior do intervalo de
        confiança do tempo médio de espera > 4.750.**
        """
    )


st.sidebar.divider()

st.sidebar.markdown(
    "Aplicativo para análise de engenharia de tráfego."
)
