import io
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

import pandas as pd
import streamlit as st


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
# CLASSES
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
# FUNÇÕES ESTATÍSTICAS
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


def calcular_tme_S_e0(
    tempos_espera_s: List[float],
    N_populacao: int,
    alpha: float = 0.05,
    aplicar_correcao_populacao_finita: bool = False,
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
            "São necessárias pelo menos duas observações para "
            "calcular o intervalo de confiança."
        )

    if N_populacao <= 0:
        raise ValueError(
            "O volume de pedestres deve ser maior que zero."
        )

    if any(tempo < 0 for tempo in tempos_espera_s):
        raise ValueError(
            "Os tempos de espera não podem ser negativos."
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

    valor_t = t_critico(
        gl=graus_liberdade,
        alpha=alpha,
    )

    erro_padrao = desvio_padrao / math.sqrt(n)

    if aplicar_correcao_populacao_finita:
        if n > N_populacao:
            raise ValueError(
                "A amostra não pode ser maior que o volume do grupo "
                "quando a correção para população finita está ativada."
            )

        if N_populacao > 1:
            fator_correcao = math.sqrt(
                (N_populacao - n) /
                (N_populacao - 1)
            )
        else:
            fator_correcao = 1.0

        erro_padrao *= fator_correcao

    erro_e0 = valor_t * erro_padrao

    limite_inferior = tme - erro_e0
    limite_superior = tme + erro_e0

    return (
        tme,
        desvio_padrao,
        erro_e0,
        (limite_inferior, limite_superior),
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
    Avalia estatisticamente um grupo homogêneo de travessias.
    """

    tme, desvio, erro, tme_ic = calcular_tme_S_e0(
        tempos_espera_s=tempos,
        N_populacao=volume,
        alpha=alpha,
        aplicar_correcao_populacao_finita=aplicar_fpc,
    )

    pver = tme * volume

    pver_limite_inferior = tme_ic[0] * volume
    pver_limite_superior = tme_ic[1] * volume

    if pver_limite_inferior > CRITICO_PVER:
        status = "justifica"

        decisao = (
            "JUSTIFICA implantar semáforo para pedestres, pois o "
            f"limite inferior do PVer ({pver_limite_inferior:.0f}) "
            f"é superior ao valor crítico de {CRITICO_PVER:.0f}."
        )

    elif pver_limite_superior < CRITICO_PVER:
        status = "nao_justifica"

        decisao = (
            "NÃO justifica implantar semáforo para pedestres, pois o "
            f"limite superior do PVer ({pver_limite_superior:.0f}) "
            f"é inferior ao valor crítico de {CRITICO_PVER:.0f}."
        )

    else:
        status = "inconclusivo"

        decisao = (
            "INCONCLUSIVO, pois o valor crítico de "
            f"{CRITICO_PVER:.0f} está dentro do intervalo de confiança "
            "do PVer."
        )

    return ResultadoSemaforoPedestres(
        tipo_travessia=tipo_travessia,
        periodo_critico=periodo,
        N=volume,
        n_amostra=len(tempos),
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
    Classifica os pedestres conforme as colunas preenchidas.

    Regras:
    - crescente e decrescente preenchidos:
      travessia completa;
    - somente crescente:
      meia travessia crescente;
    - somente decrescente:
      meia travessia decrescente;
    - ambos vazios:
      registro sem dados.
    """

    colunas_selecionadas = [
        coluna_id,
        coluna_crescente,
        coluna_decrescente,
    ]

    if len(set(colunas_selecionadas)) < 3:
        raise ValueError(
            "As colunas de identificação, sentido crescente e "
            "sentido decrescente devem ser diferentes."
        )

    dados = df[colunas_selecionadas].copy()

    dados = dados.rename(
        columns={
            coluna_id: "pedestre",
            coluna_crescente: "tempo_crescente",
            coluna_decrescente: "tempo_decrescente",
        }
    )

    dados["tempo_crescente"] = pd.to_numeric(
        dados["tempo_crescente"],
        errors="coerce",
    )

    dados["tempo_decrescente"] = pd.to_numeric(
        dados["tempo_decrescente"],
        errors="coerce",
    )

    linhas_negativas = (
        (dados["tempo_crescente"] < 0).fillna(False)
        |
        (dados["tempo_decrescente"] < 0).fillna(False)
    )

    if linhas_negativas.any():
        numeros_linhas = [
            str(indice + 2)
            for indice in dados.index[linhas_negativas]
        ]

        raise ValueError(
            "Foram encontrados tempos negativos nas linhas do Excel: "
            + ", ".join(numeros_linhas)
        )

    crescente_preenchido = dados["tempo_crescente"].notna()
    decrescente_preenchido = dados["tempo_decrescente"].notna()

    travessia_completa = (
        crescente_preenchido
        & decrescente_preenchido
    )

    meia_crescente = (
        crescente_preenchido
        & ~decrescente_preenchido
    )

    meia_decrescente = (
        ~crescente_preenchido
        & decrescente_preenchido
    )

    sem_dados = (
        ~crescente_preenchido
        & ~decrescente_preenchido
    )

    dados["tipo_travessia"] = "Sem dados"

    dados.loc[
        travessia_completa,
        "tipo_travessia",
    ] = "Travessia completa"

    dados.loc[
        meia_crescente,
        "tipo_travessia",
    ] = "Meia travessia — crescente"

    dados.loc[
        meia_decrescente,
        "tipo_travessia",
    ] = "Meia travessia — decrescente"

    dados["tempo_total_analise"] = float("nan")

    # Para travessia completa, soma as duas esperas.
    dados.loc[
        travessia_completa,
        "tempo_total_analise",
    ] = (
        dados.loc[
            travessia_completa,
            "tempo_crescente",
        ]
        +
        dados.loc[
            travessia_completa,
            "tempo_decrescente",
        ]
    )

    # Para meia travessia crescente, usa apenas o tempo crescente.
    dados.loc[
        meia_crescente,
        "tempo_total_analise",
    ] = dados.loc[
        meia_crescente,
        "tempo_crescente",
    ]

    # Para meia travessia decrescente, usa apenas o tempo decrescente.
    dados.loc[
        meia_decrescente,
        "tempo_total_analise",
    ] = dados.loc[
        meia_decrescente,
        "tempo_decrescente",
    ]

    dados.loc[
        sem_dados,
        "tempo_total_analise",
    ] = float("nan")

    tempos_completos = (
        dados.loc[
            travessia_completa,
            "tempo_total_analise",
        ]
        .astype(float)
        .tolist()
    )

    tempos_meia_crescente = (
        dados.loc[
            meia_crescente,
            "tempo_total_analise",
        ]
        .astype(float)
        .tolist()
    )

    tempos_meia_decrescente = (
        dados.loc[
            meia_decrescente,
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
    Seleciona o grupo principal conforme o critério informado.
    """

    if not resultados:
        return None

    if criterio == "Maior demanda":
        return max(
            resultados,
            key=lambda resultado: resultado.N,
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
    Exibe os indicadores de um grupo.
    """

    titulo = resultado.tipo_travessia

    if principal:
        titulo += " — resultado principal"

    with st.container(border=True):
        st.subheader(titulo)

        coluna1, coluna2, coluna3 = st.columns(3)

        coluna1.metric(
            "Volume do grupo",
            f"{resultado.N} ped/h",
        )

        coluna2.metric(
            "Tamanho da amostra",
            f"{resultado.n_amostra}",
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
        )

        coluna8.metric(
            "Limite inferior do PVer",
            f"{resultado.pver_ic[0]:.0f}",
        )

        coluna9.metric(
            "Intervalo do PVer",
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


def gerar_excel_resultados(
    dados_classificados: pd.DataFrame,
    resultados: List[ResultadoSemaforoPedestres],
) -> bytes:
    """
    Gera um arquivo Excel com:
    - dados classificados;
    - resumo dos resultados.
    """

    resumo = pd.DataFrame(
        [
            {
                "tipo_travessia": resultado.tipo_travessia,
                "periodo_critico": resultado.periodo_critico,
                "volume_ped_h": resultado.N,
                "n_amostra": resultado.n_amostra,
                "tme_s": resultado.tme,
                "desvio_padrao_s": resultado.desvio_padrao,
                "erro_e0_s": resultado.erro_e0,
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
            sheet_name="Dados classificados",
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
    O aplicativo classifica automaticamente os pedestres conforme os
    tempos preenchidos no arquivo Excel.

    - **Dois sentidos preenchidos:** travessia completa;
    - **Somente sentido crescente:** meia travessia crescente;
    - **Somente sentido decrescente:** meia travessia decrescente;
    - **Dois sentidos vazios:** registro desconsiderado.

    Para a travessia completa, o tempo analisado corresponde à soma
    dos tempos dos dois sentidos.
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

aplicar_fpc = st.sidebar.checkbox(
    "Aplicar correção para população finita",
    value=False,
    help=(
        "Ative apenas quando o volume informado representar uma "
        "população fechada e a amostra tiver sido retirada sem reposição."
    ),
)

st.sidebar.markdown(
    f"**PVer crítico:** {CRITICO_PVER:.0f}"
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Critério de decisão positiva**

    `Volume × limite inferior do IC do TME > 4.750`
    """
)


# ============================================================
# IDENTIFICAÇÃO DO PERÍODO
# ============================================================

st.header("1. Identificação da análise")

periodo_input = st.text_input(
    "Período crítico:",
    value="07:00–08:00",
)


# ============================================================
# UPLOAD DO EXCEL
# ============================================================

st.header("2. Importação dos tempos por pedestre")

st.markdown(
    """
    Estrutura sugerida do arquivo:

    | pedestre | sentido_crescente | sentido_decrescente |
    |---|---:|---:|
    | 1 | 20 | 30 |
    | 2 | 18 | |
    | 3 | | 25 |
    | 4 | 22 | 28 |
    """
)

arquivo_excel = st.file_uploader(
    "Selecione o arquivo Excel:",
    type=["xlsx", "xls"],
)

dados_classificados = None
tempos_completos = []
tempos_meia_crescente = []
tempos_meia_decrescente = []

if arquivo_excel is not None:
    try:
        df_excel = pd.read_excel(arquivo_excel)

        if df_excel.empty:
            st.warning(
                "O arquivo importado não possui registros."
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

            st.subheader("Classificação automática")

            st.dataframe(
                dados_classificados,
                use_container_width=True,
                hide_index=True,
            )

            quantidade_completas = len(tempos_completos)
            quantidade_meia_crescente = len(
                tempos_meia_crescente
            )
            quantidade_meia_decrescente = len(
                tempos_meia_decrescente
            )

            quantidade_sem_dados = int(
                dados_classificados[
                    "tipo_travessia"
                ]
                .eq("Sem dados")
                .sum()
            )

            metrica1, metrica2, metrica3, metrica4 = st.columns(4)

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
                "Registros sem tempos",
                quantidade_sem_dados,
            )

    except Exception as erro:
        st.error(
            f"Erro ao processar o arquivo Excel: {erro}"
        )


# ============================================================
# VOLUMES DOS GRUPOS
# ============================================================

if dados_classificados is not None:
    st.header("3. Volumes horários por grupo")

    st.info(
        """
        A quantidade de linhas no Excel corresponde ao tamanho da
        amostra. O volume horário deve representar a demanda total
        estimada para cada tipo de travessia.
        """
    )

    usar_amostra_como_volume = st.checkbox(
        "Usar a quantidade de observações como volume horário",
        value=False,
        help=(
            "Use esta opção somente quando todas as travessias do "
            "período tiverem sido observadas e registradas."
        ),
    )

    if usar_amostra_como_volume:
        volume_completas = len(tempos_completos)
        volume_meia_crescente = len(
            tempos_meia_crescente
        )
        volume_meia_decrescente = len(
            tempos_meia_decrescente
        )

        volume1, volume2, volume3 = st.columns(3)

        volume1.metric(
            "Volume de travessias completas",
            volume_completas,
        )

        volume2.metric(
            "Volume de meias — crescente",
            volume_meia_crescente,
        )

        volume3.metric(
            "Volume de meias — decrescente",
            volume_meia_decrescente,
        )

    else:
        volume1, volume2, volume3 = st.columns(3)

        with volume1:
            volume_completas = st.number_input(
                "Volume de travessias completas:",
                min_value=0,
                value=len(tempos_completos),
                step=1,
            )

        with volume2:
            volume_meia_crescente = st.number_input(
                "Volume de meias travessias — crescente:",
                min_value=0,
                value=len(tempos_meia_crescente),
                step=1,
            )

        with volume3:
            volume_meia_decrescente = st.number_input(
                "Volume de meias travessias — decrescente:",
                min_value=0,
                value=len(tempos_meia_decrescente),
                step=1,
            )


# ============================================================
# CRITÉRIO DO RESULTADO PRINCIPAL
# ============================================================

if dados_classificados is not None:
    st.header("4. Critério para a conclusão principal")

    criterio_final = st.radio(
        "Selecione o critério:",
        options=[
            "Maior demanda",
            "Maior limite inferior do PVer",
            "Maior PVer médio",
        ],
        horizontal=True,
    )

    st.caption(
        """
        Todos os grupos serão apresentados separadamente. O critério
        selecionado serve apenas para identificar o grupo principal
        da conclusão.
        """
    )


# ============================================================
# CÁLCULO
# ============================================================

if dados_classificados is not None:
    st.header("5. Cálculo dos resultados")

    calcular = st.button(
        "Calcular resultados",
        type="primary",
        use_container_width=True,
    )

    if calcular:
        resultados = []
        avisos = []

        if len(tempos_completos) >= 2:
            if volume_completas > 0:
                try:
                    resultados.append(
                        avaliar_grupo(
                            tipo_travessia="Travessia completa",
                            periodo=periodo_input,
                            volume=volume_completas,
                            tempos=tempos_completos,
                            alpha=alpha_selecionado,
                            aplicar_fpc=aplicar_fpc,
                        )
                    )

                except ValueError as erro:
                    avisos.append(
                        f"Travessia completa: {erro}"
                    )
            else:
                avisos.append(
                    "Travessia completa: o volume informado é zero."
                )

        elif len(tempos_completos) == 1:
            avisos.append(
                "Travessia completa: existe somente uma observação. "
                "Não é possível calcular o intervalo de confiança."
            )

        else:
            avisos.append(
                "Travessia completa: não existem observações."
            )

        if len(tempos_meia_crescente) >= 2:
            if volume_meia_crescente > 0:
                try:
                    resultados.append(
                        avaliar_grupo(
                            tipo_travessia=(
                                "Meia travessia — sentido crescente"
                            ),
                            periodo=periodo_input,
                            volume=volume_meia_crescente,
                            tempos=tempos_meia_crescente,
                            alpha=alpha_selecionado,
                            aplicar_fpc=aplicar_fpc,
                        )
                    )

                except ValueError as erro:
                    avisos.append(
                        f"Meia travessia crescente: {erro}"
                    )
            else:
                avisos.append(
                    "Meia travessia crescente: o volume informado é zero."
                )

        elif len(tempos_meia_crescente) == 1:
            avisos.append(
                "Meia travessia crescente: existe somente uma "
                "observação. Não é possível calcular o intervalo "
                "de confiança."
            )

        else:
            avisos.append(
                "Meia travessia crescente: não existem observações."
            )

        if len(tempos_meia_decrescente) >= 2:
            if volume_meia_decrescente > 0:
                try:
                    resultados.append(
                        avaliar_grupo(
                            tipo_travessia=(
                                "Meia travessia — sentido decrescente"
                            ),
                            periodo=periodo_input,
                            volume=volume_meia_decrescente,
                            tempos=tempos_meia_decrescente,
                            alpha=alpha_selecionado,
                            aplicar_fpc=aplicar_fpc,
                        )
                    )

                except ValueError as erro:
                    avisos.append(
                        f"Meia travessia decrescente: {erro}"
                    )
            else:
                avisos.append(
                    "Meia travessia decrescente: o volume informado é zero."
                )

        elif len(tempos_meia_decrescente) == 1:
            avisos.append(
                "Meia travessia decrescente: existe somente uma "
                "observação. Não é possível calcular o intervalo "
                "de confiança."
            )

        else:
            avisos.append(
                "Meia travessia decrescente: não existem observações."
            )

        if avisos:
            with st.expander(
                "Avisos sobre os grupos não analisados",
                expanded=False,
            ):
                for aviso in avisos:
                    st.warning(aviso)

        if not resultados:
            st.error(
                "Nenhum grupo possui pelo menos duas observações "
                "e volume válido para análise."
            )

        else:
            resultado_principal = selecionar_resultado_principal(
                resultados=resultados,
                criterio=criterio_final,
            )

            st.divider()
            st.header("📊 Resultados da análise")

            for resultado in resultados:
                exibir_resultado(
                    resultado=resultado,
                    principal=(
                        resultado is resultado_principal
                    ),
                )

            st.divider()
            st.header("Conclusão principal")

            if criterio_final == "Maior demanda":
                explicacao_criterio = (
                    "O grupo principal foi selecionado por apresentar "
                    "o maior volume horário de pedestres."
                )

            elif criterio_final == "Maior PVer médio":
                explicacao_criterio = (
                    "O grupo principal foi selecionado por apresentar "
                    "o maior valor médio do PVer."
                )

            else:
                explicacao_criterio = (
                    "O grupo principal foi selecionado por apresentar "
                    "o maior limite inferior do intervalo de confiança "
                    "do PVer."
                )

            st.write(explicacao_criterio)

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

with st.expander(
    "Nota metodológica sobre travessias com canteiro"
):
    st.markdown(
        """
        Quando o pedestre realiza a travessia das duas pistas, considera-se
        que sua intenção de deslocamento é completar toda a travessia.
        Nesse caso, o tempo de espera analisado é a soma dos tempos
        observados nos dois sentidos.

        Por exemplo:

        - espera no sentido crescente: 20 segundos;
        - espera no sentido decrescente: 30 segundos;
        - tempo total da travessia completa: 50 segundos.

        Os pedestres que realizam somente uma parte da travessia são
        avaliados separadamente. Assim, os tempos das meias travessias não
        são misturados aos tempos das travessias completas.

        Essa separação evita a combinação de fenômenos diferentes:

        - travessia completa, com duas etapas;
        - meia travessia no sentido crescente;
        - meia travessia no sentido decrescente.

        Para a decisão estatística positiva, o aplicativo compara o produto
        entre o volume do grupo e o limite inferior do intervalo de
        confiança do tempo médio de espera com o valor crítico de 4.750.
        """
    )


st.sidebar.divider()

st.sidebar.markdown(
    "Aplicativo para análise de engenharia de tráfego."
)
