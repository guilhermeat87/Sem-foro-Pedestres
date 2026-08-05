import streamlit as st
import pandas as pd
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional


# ============================================================
# CONFIGURAÇÕES GERAIS
# ============================================================

CRITICO_PVER = 4750.0

T_TABELA = {
    0.05: {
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
# ESTRUTURAS DE RESULTADO
# ============================================================

@dataclass
class ResultadoSemaforoPedestres:
    tipo_travessia: str
    periodo_critico: str
    N: int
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
# FUNÇÕES AUXILIARES
# ============================================================

def t_critico(gl: int, alpha: float = 0.05) -> float:
    """
    Retorna o valor crítico da distribuição t de Student.
    """

    tabela = T_TABELA.get(alpha, T_TABELA[0.05])

    if gl > 30:
        return tabela["inf"]

    if gl <= 7:
        return tabela[7]

    return tabela.get(gl, tabela["inf"])


def converter_texto_em_lista(texto: str) -> List[float]:
    """
    Converte números separados por vírgula, ponto e vírgula
    ou quebra de linha em uma lista de floats.
    """

    if not texto:
        return []

    texto_tratado = (
        texto
        .replace("\n", ",")
        .replace(";", ",")
    )

    valores = []

    for item in texto_tratado.split(","):
        item = item.strip()

        if not item:
            continue

        valor = float(item)

        if valor < 0:
            raise ValueError("Os tempos de espera não podem ser negativos.")

        valores.append(valor)

    return valores


def calcular_tme_S_e0(
    tempos_espera_s: List[float],
    N_populacao: int,
    alpha: float = 0.05,
    aplicar_correcao_populacao_finita: bool = True,
) -> Tuple[float, float, float, Tuple[float, float]]:
    """
    Calcula:
    - tempo médio de espera;
    - desvio-padrão amostral;
    - margem de erro;
    - intervalo de confiança da média.
    """

    n = len(tempos_espera_s)

    if n < 2:
        raise ValueError(
            "São necessárias pelo menos duas observações."
        )

    if N_populacao < 1:
        raise ValueError(
            "O volume de pedestres deve ser maior que zero."
        )

    tme = sum(tempos_espera_s) / n

    soma_quadrados = sum(
        (tempo - tme) ** 2
        for tempo in tempos_espera_s
    )

    desvio_padrao = math.sqrt(
        soma_quadrados / (n - 1)
    )

    graus_liberdade = n - 1
    tcrit = t_critico(graus_liberdade, alpha)

    erro_padrao = desvio_padrao / math.sqrt(n)

    if aplicar_correcao_populacao_finita:
        if n > N_populacao:
            raise ValueError(
                "A amostra não pode ser maior que o volume do grupo "
                "quando a correção para população finita estiver ativada."
            )

        if N_populacao > 1:
            fpc = math.sqrt(
                (N_populacao - n) /
                (N_populacao - 1)
            )
        else:
            fpc = 1.0

        erro_padrao *= fpc

    erro_e0 = tcrit * erro_padrao

    intervalo = (
        tme - erro_e0,
        tme + erro_e0,
    )

    return (
        tme,
        desvio_padrao,
        erro_e0,
        intervalo,
    )


def avaliar_grupo(
    tipo_travessia: str,
    periodo: str,
    volume: int,
    tempos: List[float],
    alpha: float,
    aplicar_fpc: bool,
) -> ResultadoSemaforoPedestres:
    """
    Avalia um grupo homogêneo de travessias.
    """

    tme, S, e0, tme_ic = calcular_tme_S_e0(
        tempos_espera_s=tempos,
        N_populacao=volume,
        alpha=alpha,
        aplicar_correcao_populacao_finita=aplicar_fpc,
    )

    pver = tme * volume

    limite_inferior = tme_ic[0] * volume
    limite_superior = tme_ic[1] * volume

    # O critério principal é demanda média x limite inferior
    # do intervalo de confiança do TME.
    if limite_inferior > CRITICO_PVER:
        status = "justifica"
        decisao = (
            "JUSTIFICA implantar semáforo de pedestres, pois o "
            f"limite inferior do PVer é superior a {CRITICO_PVER:.0f}."
        )

    elif limite_superior < CRITICO_PVER:
        status = "nao_justifica"
        decisao = (
            "NÃO justifica implantar semáforo, pois o limite "
            f"superior do PVer é inferior a {CRITICO_PVER:.0f}."
        )

    else:
        status = "inconclusivo"
        decisao = (
            "INCONCLUSIVO, pois o valor crítico está dentro do "
            "intervalo de confiança do PVer."
        )

    return ResultadoSemaforoPedestres(
        tipo_travessia=tipo_travessia,
        periodo_critico=periodo,
        N=volume,
        n_amostra=len(tempos),
        tme=tme,
        desvio_padrao=S,
        erro_e0=e0,
        tme_ic=tme_ic,
        pver=pver,
        pver_ic=(limite_inferior, limite_superior),
        status=status,
        decisao=decisao,
    )


def somar_tempos_pareados(
    tempos_primeira_etapa: List[float],
    tempos_segunda_etapa: List[float],
) -> List[float]:
    """
    Soma os tempos das duas etapas para cada pedestre.

    A posição 1 da primeira lista deve corresponder ao mesmo
    pedestre da posição 1 da segunda lista, e assim por diante.
    """

    if len(tempos_primeira_etapa) != len(tempos_segunda_etapa):
        raise ValueError(
            "Para calcular a travessia completa, as duas listas "
            "precisam possuir a mesma quantidade de observações."
        )

    if len(tempos_primeira_etapa) < 2:
        raise ValueError(
            "Informe pelo menos duas travessias completas pareadas."
        )

    return [
        etapa_1 + etapa_2
        for etapa_1, etapa_2 in zip(
            tempos_primeira_etapa,
            tempos_segunda_etapa,
        )
    ]


def selecionar_resultado_principal(
    resultados: List[ResultadoSemaforoPedestres],
    criterio: str,
) -> Optional[ResultadoSemaforoPedestres]:
    """
    Define qual grupo será utilizado como resultado principal.

    - Maior demanda: grupo com maior volume.
    - Mais crítico: grupo com maior limite inferior do PVer.
    """

    if not resultados:
        return None

    if criterio == "Maior demanda":
        return max(
            resultados,
            key=lambda resultado: resultado.N,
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
    Exibe os resultados de um grupo no Streamlit.
    """

    titulo = resultado.tipo_travessia

    if principal:
        titulo += " — critério principal"

    with st.container(border=True):
        st.subheader(titulo)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Volume do grupo",
            f"{resultado.N} ped/h",
        )

        col2.metric(
            "Amostra",
            f"{resultado.n_amostra} observações",
        )

        col3.metric(
            "TME",
            f"{resultado.tme:.2f} s",
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Desvio-padrão",
            f"{resultado.desvio_padrao:.2f} s",
        )

        col5.metric(
            "Margem de erro",
            f"{resultado.erro_e0:.2f} s",
        )

        col6.metric(
            "IC do TME",
            (
                f"[{resultado.tme_ic[0]:.2f}; "
                f"{resultado.tme_ic[1]:.2f}] s"
            ),
        )

        col7, col8, col9 = st.columns(3)

        col7.metric(
            "PVer médio",
            f"{resultado.pver:.0f}",
        )

        col8.metric(
            "PVer pelo limite inferior",
            f"{resultado.pver_ic[0]:.0f}",
        )

        col9.metric(
            "IC do PVer",
            (
                f"[{resultado.pver_ic[0]:.0f}; "
                f"{resultado.pver_ic[1]:.0f}]"
            ),
        )

        if resultado.status == "justifica":
            st.success(resultado.decisao)

        elif resultado.status == "nao_justifica":
            st.error(resultado.decisao)

        else:
            st.warning(resultado.decisao)


# ============================================================
# INTERFACE DO STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Avaliação de Travessia Semaforizada",
    layout="wide",
)

st.title("🚦 Avaliação de Implantação de Semáforo para Pedestres")

st.markdown(
    """
    O aplicativo avalia separadamente os diferentes comportamentos
    de travessia. Tempos de **travessia completa** e de
    **meia travessia** não são misturados na mesma média.
    """
)


# ============================================================
# BARRA LATERAL
# ============================================================

st.sidebar.header("Configurações estatísticas")

alpha_opcoes = {
    0.05: "5% — intervalo de confiança de 95%",
    0.10: "10% — intervalo de confiança de 90%",
}

alpha_selecionado = st.sidebar.selectbox(
    "Nível de significância:",
    options=list(alpha_opcoes.keys()),
    format_func=lambda valor: alpha_opcoes[valor],
)

aplicar_fpc = st.sidebar.checkbox(
    "Aplicar correção para população finita",
    value=True,
    help=(
        "Use somente quando o volume informado representar efetivamente "
        "a população da qual a amostra foi retirada."
    ),
)

st.sidebar.markdown(
    f"**PVer crítico:** {CRITICO_PVER:.0f}"
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Critério estatístico**

    A decisão positiva utiliza:

    `volume do grupo × limite inferior do IC do TME > 4.750`
    """
)


# ============================================================
# CONFIGURAÇÕES DA ANÁLISE
# ============================================================

st.header("1. Caracterização da travessia")

col1, col2 = st.columns(2)

with col1:
    periodo_input = st.text_input(
        "Período crítico:",
        value="07:00–08:00",
    )

with col2:
    tipo_local = st.selectbox(
        "Configuração da travessia:",
        options=[
            "Travessia simples, sem canteiro",
            "Travessia completa em duas etapas",
            "Somente meias travessias",
            "Situação mista: travessias completas e meias travessias",
        ],
    )


resultados = []


# ============================================================
# TRAVESSIA SIMPLES
# ============================================================

if tipo_local == "Travessia simples, sem canteiro":

    st.header("2. Dados da travessia simples")

    volume_simples = st.number_input(
        "Volume de pedestres da travessia:",
        min_value=1,
        value=119,
        step=1,
    )

    texto_simples = st.text_area(
        "Tempos de espera da travessia simples:",
        value=(
            "23, 8, 81, 18, 12, 97, 68, 9, 34, 18, "
            "31, 77, 85, 64, 17, 44, 13, 31, 27, 55, "
            "23, 64, 76"
        ),
        height=150,
    )

    if st.button(
        "Calcular resultado",
        type="primary",
        use_container_width=True,
    ):
        try:
            tempos = converter_texto_em_lista(texto_simples)

            resultado = avaliar_grupo(
                tipo_travessia="Travessia simples",
                periodo=periodo_input,
                volume=volume_simples,
                tempos=tempos,
                alpha=alpha_selecionado,
                aplicar_fpc=aplicar_fpc,
            )

            resultados.append(resultado)

        except ValueError as erro:
            st.error(str(erro))


# ============================================================
# TRAVESSIA COMPLETA EM DUAS ETAPAS
# ============================================================

elif tipo_local == "Travessia completa em duas etapas":

    st.header("2. Travessia completa com canteiro")

    st.info(
        """
        Cada linha ou posição das duas listas deve representar o mesmo
        pedestre. O aplicativo somará as duas esperas individualmente
        antes de calcular a média.
        """
    )

    volume_completo = st.number_input(
        "Volume de pedestres que realiza a travessia completa:",
        min_value=1,
        value=119,
        step=1,
    )

    col_etapa1, col_etapa2 = st.columns(2)

    with col_etapa1:
        texto_etapa1 = st.text_area(
            "Espera na primeira etapa:",
            value="20, 18, 25, 22, 30, 16",
            height=180,
        )

    with col_etapa2:
        texto_etapa2 = st.text_area(
            "Espera na segunda etapa:",
            value="30, 28, 34, 25, 35, 27",
            height=180,
        )

    if st.button(
        "Calcular travessia completa",
        type="primary",
        use_container_width=True,
    ):
        try:
            tempos_etapa1 = converter_texto_em_lista(
                texto_etapa1
            )

            tempos_etapa2 = converter_texto_em_lista(
                texto_etapa2
            )

            tempos_totais = somar_tempos_pareados(
                tempos_etapa1,
                tempos_etapa2,
            )

            resultado = avaliar_grupo(
                tipo_travessia="Travessia completa",
                periodo=periodo_input,
                volume=volume_completo,
                tempos=tempos_totais,
                alpha=alpha_selecionado,
                aplicar_fpc=aplicar_fpc,
            )

            resultados.append(resultado)

            tabela_pareada = pd.DataFrame(
                {
                    "Pedestre": range(
                        1,
                        len(tempos_totais) + 1,
                    ),
                    "Espera na etapa 1 (s)": tempos_etapa1,
                    "Espera na etapa 2 (s)": tempos_etapa2,
                    "Espera total (s)": tempos_totais,
                }
            )

            st.subheader("Composição dos tempos")

            st.dataframe(
                tabela_pareada,
                use_container_width=True,
                hide_index=True,
            )

        except ValueError as erro:
            st.error(str(erro))


# ============================================================
# MEIAS TRAVESSIAS
# ============================================================

elif tipo_local == "Somente meias travessias":

    st.header("2. Meias travessias por sentido")

    st.warning(
        """
        Os sentidos são analisados separadamente. Os tempos não serão
        reunidos em uma única média.
        """
    )

    col_sentido1, col_sentido2 = st.columns(2)

    with col_sentido1:
        st.subheader("Sentido 1")

        volume_sentido1 = st.number_input(
            "Volume do sentido 1:",
            min_value=1,
            value=70,
            step=1,
            key="volume_sentido1",
        )

        texto_sentido1 = st.text_area(
            "Tempos do sentido 1:",
            value="20, 18, 25, 22, 30, 16",
            height=180,
            key="texto_sentido1",
        )

    with col_sentido2:
        st.subheader("Sentido 2")

        volume_sentido2 = st.number_input(
            "Volume do sentido 2:",
            min_value=1,
            value=49,
            step=1,
            key="volume_sentido2",
        )

        texto_sentido2 = st.text_area(
            "Tempos do sentido 2:",
            value="30, 28, 34, 25, 35, 27",
            height=180,
            key="texto_sentido2",
        )

    criterio_final = st.radio(
        "Critério para selecionar o resultado principal:",
        options=[
            "Maior demanda",
            "Mais crítico",
        ],
        horizontal=True,
        help=(
            "Maior demanda seleciona o grupo com mais pedestres. "
            "Mais crítico seleciona o grupo com maior limite inferior "
            "do PVer."
        ),
    )

    if st.button(
        "Calcular os dois sentidos",
        type="primary",
        use_container_width=True,
    ):
        try:
            tempos_sentido1 = converter_texto_em_lista(
                texto_sentido1
            )

            tempos_sentido2 = converter_texto_em_lista(
                texto_sentido2
            )

            resultados = [
                avaliar_grupo(
                    tipo_travessia="Meia travessia — sentido 1",
                    periodo=periodo_input,
                    volume=volume_sentido1,
                    tempos=tempos_sentido1,
                    alpha=alpha_selecionado,
                    aplicar_fpc=aplicar_fpc,
                ),
                avaliar_grupo(
                    tipo_travessia="Meia travessia — sentido 2",
                    periodo=periodo_input,
                    volume=volume_sentido2,
                    tempos=tempos_sentido2,
                    alpha=alpha_selecionado,
                    aplicar_fpc=aplicar_fpc,
                ),
            ]

        except ValueError as erro:
            st.error(str(erro))


# ============================================================
# SITUAÇÃO MISTA
# ============================================================

else:

    st.header("2. Situação mista")

    st.info(
        """
        Serão avaliados três grupos independentes:

        - pedestres que realizam a travessia completa;
        - pedestres que realizam apenas a meia travessia no sentido 1;
        - pedestres que realizam apenas a meia travessia no sentido 2.
        """
    )

    aba_completa, aba_sentido1, aba_sentido2 = st.tabs(
        [
            "Travessia completa",
            "Meia travessia — sentido 1",
            "Meia travessia — sentido 2",
        ]
    )

    with aba_completa:
        volume_completo = st.number_input(
            "Volume de travessias completas:",
            min_value=1,
            value=60,
            step=1,
            key="volume_completo_misto",
        )

        col_a, col_b = st.columns(2)

        with col_a:
            texto_completo_etapa1 = st.text_area(
                "Primeira espera dos pedestres completos:",
                value="20, 18, 25, 22, 30, 16",
                height=170,
                key="completo_etapa1_misto",
            )

        with col_b:
            texto_completo_etapa2 = st.text_area(
                "Segunda espera dos pedestres completos:",
                value="30, 28, 34, 25, 35, 27",
                height=170,
                key="completo_etapa2_misto",
            )

    with aba_sentido1:
        volume_meia1 = st.number_input(
            "Volume de meias travessias no sentido 1:",
            min_value=1,
            value=35,
            step=1,
            key="volume_meia1",
        )

        texto_meia1 = st.text_area(
            "Tempos das meias travessias no sentido 1:",
            value="18, 20, 15, 24, 19, 22",
            height=170,
            key="texto_meia1",
        )

    with aba_sentido2:
        volume_meia2 = st.number_input(
            "Volume de meias travessias no sentido 2:",
            min_value=1,
            value=24,
            step=1,
            key="volume_meia2",
        )

        texto_meia2 = st.text_area(
            "Tempos das meias travessias no sentido 2:",
            value="27, 32, 30, 25, 29, 35",
            height=170,
            key="texto_meia2",
        )

    criterio_final = st.radio(
        "Critério para selecionar o resultado principal:",
        options=[
            "Maior demanda",
            "Mais crítico",
        ],
        horizontal=True,
    )

    if st.button(
        "Calcular todos os grupos",
        type="primary",
        use_container_width=True,
    ):
        try:
            tempos_completo_etapa1 = converter_texto_em_lista(
                texto_completo_etapa1
            )

            tempos_completo_etapa2 = converter_texto_em_lista(
                texto_completo_etapa2
            )

            tempos_completos = somar_tempos_pareados(
                tempos_completo_etapa1,
                tempos_completo_etapa2,
            )

            tempos_meia1 = converter_texto_em_lista(
                texto_meia1
            )

            tempos_meia2 = converter_texto_em_lista(
                texto_meia2
            )

            resultados = [
                avaliar_grupo(
                    tipo_travessia="Travessia completa",
                    periodo=periodo_input,
                    volume=volume_completo,
                    tempos=tempos_completos,
                    alpha=alpha_selecionado,
                    aplicar_fpc=aplicar_fpc,
                ),
                avaliar_grupo(
                    tipo_travessia="Meia travessia — sentido 1",
                    periodo=periodo_input,
                    volume=volume_meia1,
                    tempos=tempos_meia1,
                    alpha=alpha_selecionado,
                    aplicar_fpc=aplicar_fpc,
                ),
                avaliar_grupo(
                    tipo_travessia="Meia travessia — sentido 2",
                    periodo=periodo_input,
                    volume=volume_meia2,
                    tempos=tempos_meia2,
                    alpha=alpha_selecionado,
                    aplicar_fpc=aplicar_fpc,
                ),
            ]

        except ValueError as erro:
            st.error(str(erro))


# ============================================================
# EXIBIÇÃO DOS RESULTADOS
# ============================================================

if resultados:

    st.divider()
    st.header("📊 Resultados da análise")

    if len(resultados) == 1:
        exibir_resultado(
            resultados[0],
            principal=True,
        )

    else:
        principal = selecionar_resultado_principal(
            resultados=resultados,
            criterio=criterio_final,
        )

        for resultado in resultados:
            exibir_resultado(
                resultado,
                principal=resultado is principal,
            )

        st.divider()
        st.subheader("Conclusão geral")

        if criterio_final == "Maior demanda":
            justificativa_criterio = (
                "O resultado principal foi definido pelo grupo com "
                "maior volume de pedestres."
            )
        else:
            justificativa_criterio = (
                "O resultado principal foi definido pelo grupo com "
                "maior limite inferior do PVer."
            )

        st.write(justificativa_criterio)

        if principal:
            if principal.status == "justifica":
                st.success(
                    f"Resultado principal: {principal.tipo_travessia}. "
                    f"{principal.decisao}"
                )

            elif principal.status == "nao_justifica":
                st.error(
                    f"Resultado principal: {principal.tipo_travessia}. "
                    f"{principal.decisao}"
                )

            else:
                st.warning(
                    f"Resultado principal: {principal.tipo_travessia}. "
                    f"{principal.decisao}"
                )


# ============================================================
# NOTA METODOLÓGICA
# ============================================================

st.divider()

with st.expander("Nota metodológica sobre travessias com canteiro"):

    st.markdown(
        """
        Para pedestres que atravessam as duas pistas, a análise considera
        a **espera total da travessia**, obtida pela soma das esperas nas
        duas etapas. Essa abordagem representa o desconforto e a exposição
        acumulados durante a travessia completa.

        Para pedestres que atravessam somente uma das pistas, os tempos
        são analisados separadamente por sentido. Esses registros não devem
        ser misturados aos tempos de travessia completa, pois correspondem
        a comportamentos e níveis de exposição diferentes.

        Quando coexistirem travessias completas e meias travessias, devem
        ser apresentados os resultados de cada grupo. Para a conclusão
        principal, pode ser adotado o grupo de maior demanda ou o grupo
        estatisticamente mais crítico, desde que o critério seja explicado
        no relatório.

        A decisão estatística considera o produto entre a demanda média do
        grupo e o limite inferior do intervalo de confiança do tempo médio
        de espera.
        """
    )


st.sidebar.markdown("---")
st.sidebar.markdown(
    "Aplicativo para análise de engenharia de tráfego."
)
