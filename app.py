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

    # Uma única demanda horária informada pelo usuário.
    demanda_horaria: int

    # Quantidade de tempos medidos no grupo.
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
    """

    if graus_liberdade <= 0:
        raise ValueError(
            "Os graus de liberdade devem ser maiores que zero."
        )

    tabela = T_TABELA.get(
        alpha,
        T_TABELA[0.05],
    )

    if graus_liberdade > 30:
        return tabela["inf"]

    return tabela[graus_liberdade]


def calcular_estatisticas_amostra(
    tempos_espera: List[float],
    alpha: float = 0.05,
) -> Tuple[
    float,
    float,
    float,
    Tuple[float, float],
]:
    """
    Calcula as estatísticas somente com a amostra de tempos.

    A demanda horária não é utilizada nesta função.

    Retorna:
    - tempo médio de espera;
    - desvio-padrão amostral;
    - margem de erro;
    - intervalo de confiança do TME.
    """

    n = len(tempos_espera)

    if n < 2:
        raise ValueError(
            "São necessárias pelo menos duas observações de tempo."
        )

    if any(pd.isna(tempo) for tempo in tempos_espera):
        raise ValueError(
            "A amostra contém valores vazios."
        )

    if any(tempo < 0 for tempo in tempos_espera):
        raise ValueError(
            "Os tempos de espera não podem ser negativos."
        )

    # Tempo médio de espera.
    tme = sum(tempos_espera) / n

    # Desvio-padrão amostral.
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

    limite_inferior = max(
        0.0,
        tme - erro_e0,
    )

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
    Avalia um grupo de tempos.

    A média e o intervalo de confiança são calculados pela amostra.

    A única demanda horária informada pelo usuário é utilizada
    para calcular o PVer de cada grupo.
    """

    if demanda_horaria <= 0:
        raise ValueError(
            "A demanda horária deve ser maior que zero."
        )

    (
        tme,
        desvio_padrao,
        erro_e0,
        tme_ic,
    ) = calcular_estatisticas_amostra(
        tempos_espera=tempos_amostra,
        alpha=alpha,
    )

    # A mesma demanda horária é utilizada para cada grupo.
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
            "JUSTIFICA implantar semáforo para pedestres, pois "
            "o produto entre a demanda horária e o limite inferior "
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
        desvio_padrao=desvio_padrao,
        erro_e0=erro_e0,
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
    Classifica os pedestres conforme os tempos preenchidos.

    Regras:
    - crescente e decrescente preenchidos:
      travessia completa;
    - somente crescente:
      meia travessia crescente;
    - somente decrescente:
      meia travessia decrescente;
    - ambos vazios:
      sem tempo medido.

    Para a travessia completa, soma os dois tempos.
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

    dados = df[
        colunas_escolhidas
    ].copy()

    dados = dados.rename(
        columns={
            coluna_id: "pedestre",
            coluna_crescente: "tempo_crescente",
            coluna_decrescente: "tempo_decrescente",
        }
    )

    # Guarda os dados originais para detectar texto inválido.
    original_crescente = (
        dados["tempo_crescente"].copy()
    )

    original_decrescente = (
        dados["tempo_decrescente"].copy()
    )

    dados["tempo_crescente"] = pd.to_numeric(
        dados["tempo_crescente"],
        errors="coerce",
    )

    dados["tempo_decrescente"] = pd.to_numeric(
        dados["tempo_decrescente"],
        errors="coerce",
    )

    # Verifica valores preenchidos que não puderam ser convertidos.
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
            for indice in dados.index[
                registros_invalidos
            ]
        ]

        raise ValueError(
            "Foram encontrados valores não numéricos nas linhas "
            + ", ".join(linhas)
            + "."
        )

    # Verifica tempos negativos.
    registros_negativos = (
        (dados["tempo_crescente"] < 0).fillna(False)
        |
        (dados["tempo_decrescente"] < 0).fillna(False)
    )

    if registros_negativos.any():
        linhas = [
            str(indice + 2)
            for indice in dados.index[
                registros_negativos
            ]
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

    # Travessia completa:
    # soma crescente + decrescente.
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
    Seleciona o resultado que será destacado.
    """

    if not resultados:
        return None

    if criterio == "Maior tempo médio de espera":
        return max(
            resultados,
            key=lambda resultado: resultado.tme,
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
    Exibe os resultados estatísticos de um grupo.
    """

    titulo = resultado.tipo_travessia

    if principal:
        titulo += " — grupo crítico"

    with st.container(border=True):
        st.subheader(titulo)

        coluna1, coluna2, coluna3 = st.columns(3)

        coluna1.metric(
            "Demanda horária utilizada",
            f"{resultado.demanda_horaria} ped/h",
            help=(
                "Único valor de demanda informado pelo usuário."
            ),
        )

        coluna2.metric(
            "Amostra do grupo",
            f"{resultado.n_amostra} observações",
        )

        coluna3.metric(
            "Tempo médio de espera",
            f"{resultado.tme:.2f} s",
        )

        coluna4, coluna5, coluna6 = st.columns(3)

        coluna4.metric(
            "Desvio-padrão",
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
                "Demanda horária × tempo médio do grupo."
            ),
        )

        coluna8.metric(
            "PVer pelo limite inferior",
            f"{resultado.pver_ic[0]:.0f}",
            help=(
                "Demanda horária × limite inferior do IC do TME."
            ),
        )

        coluna9.metric(
            "PVer pelo limite superior",
            f"{resultado.pver_ic[1]:.0f}",
        )

        st.caption(
            "Intervalo do PVer: "
            f"[{resultado.pver_ic[0]:.0f}; "
            f"{resultado.pver_ic[1]:.0f}]"
        )

        if resultado.status == "justifica":
            st.success(
                resultado.decisao
            )

        elif resultado.status == "nao_justifica":
            st.error(
                resultado.decisao
            )

        else:
            st.warning(
                resultado.decisao
            )


def gerar_excel_resultados(
    dados_classificados: pd.DataFrame,
    resultados: List[ResultadoSemaforoPedestres],
) -> bytes:
    """
    Gera um Excel com os dados classificados e os resultados.
    """

    resumo = pd.DataFrame(
        [
            {
                "tipo_travessia": resultado.tipo_travessia,
                "periodo_critico": resultado.periodo_critico,
                "demanda_horaria_utilizada_ped_h": (
                    resultado.demanda_horaria
                ),
                "tamanho_amostra_n": resultado.n_amostra,
                "tempo_medio_espera_s": resultado.tme,
                "desvio_padrao_s": resultado.desvio_padrao,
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

    Demanda horária informada × limite inferior do intervalo
    de confiança do TME deve ser superior a 4.750.
    """
)


# ============================================================
# 1. IDENTIFICAÇÃO E DEMANDA
# ============================================================

st.header("1. Identificação e demanda horária")

coluna_periodo, coluna_demanda = st.columns(2)

with coluna_periodo:
    periodo_input = st.text_input(
        "Período crítico:",
        value="07:00–08:00",
    )

with coluna_demanda:
    demanda_horaria = st.number_input(
        "Demanda horária de pedestres:",
        min_value=1,
        value=119,
        step=1,
        help=(
            "Total de pedestres observados no período crítico. "
            "Este único valor será utilizado no cálculo do PVer."
        ),
    )

st.info(
    f"""
    A demanda utilizada nos cálculos será de
    **{demanda_horaria} pedestres por hora**.

    A quantidade de tempos registrados no Excel será utilizada
    somente como tamanho da amostra.
    """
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

arquivo_excel = st.file_uploader(
    "Selecione o arquivo Excel com os tempos:",
    type=["xlsx", "xls"],
)

dados_classificados = None

tempos_completos: List[float] = []
tempos_meia_crescente: List[float] = []
tempos_meia_decrescente: List[float] = []

if arquivo_excel is not None:
    try:
        df_excel = pd.read_excel(
            arquivo_excel
        )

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

            colunas_disponiveis = (
                df_excel.columns.tolist()
            )

            coluna1, coluna2, coluna3 = st.columns(3)

            with coluna1:
                coluna_id = st.selectbox(
                    "Coluna de identificação do pedestre:",
                    options=colunas_disponiveis,
                    index=0,
                )

            with coluna2:
                indice_crescente = (
                    1
                    if len(colunas_disponiveis) > 1
                    else 0
                )

                coluna_crescente = st.selectbox(
                    "Coluna do sentido crescente:",
                    options=colunas_disponiveis,
                    index=indice_crescente,
                )

            with coluna3:
                indice_decrescente = (
                    2
                    if len(colunas_disponiveis) > 2
                    else 0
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

            metrica1, metrica2, metrica3, metrica4 = (
                st.columns(4)
            )

            metrica1.metric(
                "Travessias completas",
                quantidade_completas,
            )

            metrica2.metric(
                "Meias — crescente",
                quantidade_meia_crescente,
            )

            metrica3.metric(
                "Meias — decrescente",
                quantidade_meia_decrescente,
            )

            metrica4.metric(
                "Registros sem tempo",
                quantidade_sem_tempo,
            )

            resumo_amostra = pd.DataFrame(
                {
                    "Grupo": [
                        "Travessia completa",
                        "Meia travessia — crescente",
                        "Meia travessia — decrescente",
                    ],
                    "Demanda horária utilizada": [
                        demanda_horaria,
                        demanda_horaria,
                        demanda_horaria,
                    ],
                    "Tempos medidos na amostra": [
                        quantidade_completas,
                        quantidade_meia_crescente,
                        quantidade_meia_decrescente,
                    ],
                }
            )

            st.subheader(
                "Demanda e amostras utilizadas"
            )

            st.dataframe(
                resumo_amostra,
                use_container_width=True,
                hide_index=True,
            )

    except Exception as erro:
        st.error(
            f"Erro ao processar o arquivo Excel: {erro}"
        )


# ============================================================
# 3. CRITÉRIO PARA O GRUPO CRÍTICO
# ============================================================

if dados_classificados is not None:
    st.header("3. Critério para destacar o grupo crítico")

    criterio_final = st.radio(
        "Selecione o critério:",
        options=[
            "Maior limite inferior do PVer",
            "Maior tempo médio de espera",
            "Maior PVer médio",
        ],
        horizontal=True,
    )

    st.caption(
        """
        Os grupos serão avaliados separadamente. Como a demanda
        horária é a mesma, o grupo com maior TME também apresentará
        o maior PVer médio.
        """
    )


# ============================================================
# 4. CÁLCULO
# ============================================================

if dados_classificados is not None:
    st.header("4. Cálculo dos resultados")

    calcular = st.button(
        "Calcular resultados",
        type="primary",
        use_container_width=True,
    )

    if calcular:
        resultados: List[
            ResultadoSemaforoPedestres
        ] = []

        avisos: List[str] = []

        grupos = [
            {
                "nome": "Travessia completa",
                "tempos": tempos_completos,
            },
            {
                "nome": "Meia travessia — crescente",
                "tempos": tempos_meia_crescente,
            },
            {
                "nome": "Meia travessia — decrescente",
                "tempos": tempos_meia_decrescente,
            },
        ]

        for grupo in grupos:
            nome = grupo["nome"]
            tempos = grupo["tempos"]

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
                    demanda_horaria=demanda_horaria,
                    tempos_amostra=tempos,
                    alpha=alpha_selecionado,
                )

                resultados.append(
                    resultado
                )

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
                    st.warning(
                        aviso
                    )

        if not resultados:
            st.error(
                "Nenhum grupo possui pelo menos duas "
                "observações válidas de tempo."
            )

        else:
            resultado_principal = (
                selecionar_resultado_principal(
                    resultados=resultados,
                    criterio=criterio_final,
                )
            )

            st.divider()
            st.header("📊 Resultados da análise")

            for resultado in resultados:
                exibir_resultado(
                    resultado=resultado,
                    principal=(
                        resultado
                        is resultado_principal
                    ),
                )

            st.divider()
            st.header("Conclusão principal")

            if (
                criterio_final
                == "Maior limite inferior do PVer"
            ):
                st.write(
                    "O grupo crítico foi selecionado pelo maior "
                    "produto entre a demanda horária e o limite "
                    "inferior do IC do tempo médio."
                )

            elif (
                criterio_final
                == "Maior tempo médio de espera"
            ):
                st.write(
                    "O grupo crítico foi selecionado pelo maior "
                    "tempo médio de espera."
                )

            else:
                st.write(
                    "O grupo crítico foi selecionado pelo maior "
                    "PVer médio."
                )

            if resultado_principal is not None:
                st.markdown(
                    f"**Grupo crítico:** "
                    f"{resultado_principal.tipo_travessia}"
                )

                st.markdown(
                    f"**Demanda horária utilizada:** "
                    f"{demanda_horaria} ped/h"
                )

                if resultado_principal.status == "justifica":
                    st.success(
                        resultado_principal.decisao
                    )

                elif (
                    resultado_principal.status
                    == "nao_justifica"
                ):
                    st.error(
                        resultado_principal.decisao
                    )

                else:
                    st.warning(
                        resultado_principal.decisao
                    )

            arquivo_resultado = (
                gerar_excel_resultados(
                    dados_classificados=(
                        dados_classificados
                    ),
                    resultados=resultados,
                )
            )

            st.download_button(
                label="Baixar resultados em Excel",
                data=arquivo_resultado,
                file_name=(
                    "resultado_travessias_pedestres.xlsx"
                ),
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
        A demanda horária e a amostra dos tempos de espera são
        informações distintas.

        **Demanda horária**

        É o total de pedestres observado no período crítico. O aplicativo
        possui somente um campo de demanda horária. Esse valor é utilizado
        para calcular o PVer de cada grupo de tempos.

        **Amostra dos tempos**

        É formada pelos pedestres cujo tempo de espera foi efetivamente
        medido. A quantidade de tempos registrados não substitui a demanda
        horária informada.

        **Travessia completa**

        Quando os tempos crescente e decrescente estão preenchidos para o
        mesmo pedestre, o aplicativo soma os dois valores.

        Exemplo:

        - crescente: 20 segundos;
        - decrescente: 30 segundos;
        - tempo total: 50 segundos.

        **Meias travessias**

        Quando somente uma das colunas está preenchida, o tempo é
        classificado como meia travessia e analisado separadamente.

        Para cada grupo, o aplicativo calcula:

        - tempo médio de espera da amostra;
        - intervalo de confiança do tempo médio;
        - PVer médio;
        - limite inferior e superior do PVer.

        A decisão positiva utiliza o produto entre a demanda horária
        informada e o limite inferior do intervalo de confiança do tempo
        médio de espera.
        """
    )


st.sidebar.divider()

st.sidebar.markdown(
    "Aplicativo para análise de engenharia de tráfego."
)
