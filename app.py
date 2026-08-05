import io
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd
import streamlit as st


# ============================================================
# CONFIGURAÇÕES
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
# ESTRUTURA DOS RESULTADOS
# ============================================================

@dataclass
class ResultadoSemaforoPedestres:
    tipo_travessia: str
    periodo_critico: str
    demanda_horaria: int
    n_amostra: int
    cobertura_amostral: float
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

    if gl >= 30:
        return tabela["inf"]

    if gl <= 7:
        return tabela[7]

    return tabela.get(gl, tabela["inf"])


def calcular_estatisticas(
    tempos_espera: List[float],
    demanda_horaria: int,
    alpha: float = 0.05,
    aplicar_correcao_populacao_finita: bool = False,
) -> Tuple[float, float, float, Tuple[float, float]]:
    """
    Calcula o tempo médio de espera, o desvio-padrão,
    a margem de erro e o intervalo de confiança.
    """

    n = len(tempos_espera)

    if n < 2:
        raise ValueError(
            "São necessárias pelo menos duas observações de tempo."
        )

    if demanda_horaria <= 0:
        raise ValueError(
            "A demanda horária deve ser maior que zero."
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
        gl=graus_liberdade,
        alpha=alpha,
    )

    erro_padrao = desvio_padrao / math.sqrt(n)

    if aplicar_correcao_populacao_finita:
        if n > demanda_horaria:
            raise ValueError(
                "A amostra não pode ser maior que a demanda horária "
                "quando a correção para população finita estiver ativada."
            )

        if demanda_horaria > 1:
            fator_correcao = math.sqrt(
                (demanda_horaria - n)
                / (demanda_horaria - 1)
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
    demanda_horaria: int,
    tempos: List[float],
    alpha: float,
    aplicar_fpc: bool,
) -> ResultadoSemaforoPedestres:
    """
    Avalia um grupo homogêneo de travessias.
    """

    tme, desvio, erro, tme_ic = calcular_estatisticas(
        tempos_espera=tempos,
        demanda_horaria=demanda_horaria,
        alpha=alpha,
        aplicar_correcao_populacao_finita=aplicar_fpc,
    )

    pver = tme * demanda_horaria

    pver_limite_inferior = (
        tme_ic[0] * demanda_horaria
    )

    pver_limite_superior = (
        tme_ic[1] * demanda_horaria
    )

    if pver_limite_inferior > CRITICO_PVER:
        status = "justifica"

        decisao = (
            "JUSTIFICA implantar semáforo para pedestres, pois "
            f"o limite inferior do PVer ({pver_limite_inferior:.0f}) "
            f"é superior ao valor crítico de {CRITICO_PVER:.0f}."
        )

    elif pver_limite_superior < CRITICO_PVER:
        status = "nao_justifica"

        decisao = (
            "NÃO justifica implantar semáforo para pedestres, pois "
            f"o limite superior do PVer ({pver_limite_superior:.0f}) "
            f"é inferior ao valor crítico de {CRITICO_PVER:.0f}."
        )

    else:
        status = "inconclusivo"

        decisao = (
            "INCONCLUSIVO, pois o valor crítico de "
            f"{CRITICO_PVER:.0f} está dentro do intervalo "
            "de confiança do PVer."
        )

    cobertura_amostral = (
        len(tempos) / demanda_horaria * 100
        if demanda_horaria > 0
        else 0
    )

    return ResultadoSemaforoPedestres(
        tipo_travessia=tipo_travessia,
        periodo_critico=periodo,
        demanda_horaria=demanda_horaria,
        n_amostra=len(tempos),
        cobertura_amostral=cobertura_amostral,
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
    Classifica os pedestres conforme o preenchimento dos sentidos.

    Regras:
    - dois sentidos preenchidos: travessia completa;
    - somente crescente: meia travessia crescente;
    - somente decrescente: meia travessia decrescente;
    - dois sentidos vazios: sem dados.
    """

    colunas = [
        coluna_id,
        coluna_crescente,
        coluna_decrescente,
    ]

    if len(set(colunas)) < 3:
        raise ValueError(
            "Selecione três colunas diferentes."
        )

    dados = df[colunas].copy()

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
            "Foram encontrados tempos negativos nas linhas: "
            + ", ".join(linhas)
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

    condicao_sem_dados = (
        ~crescente_preenchido
        & ~decrescente_preenchido
    )

    dados["tipo_travessia"] = "Sem dados"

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

    dados.loc[
        condicao_meia_crescente,
        "tempo_total_analise",
    ] = dados.loc[
        condicao_meia_crescente,
        "tempo_crescente",
    ]

    dados.loc[
        condicao_meia_decrescente,
        "tempo_total_analise",
    ] = dados.loc[
        condicao_meia_decrescente,
        "tempo_decrescente",
    ]

    dados.loc[
        condicao_sem_dados,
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
# FUNÇÕES DE APOIO À INTERFACE
# ============================================================

def selecionar_resultado_principal(
    resultados: List[ResultadoSemaforoPedestres],
    criterio: str,
) -> Optional[ResultadoSemaforoPedestres]:
    """
    Seleciona o grupo principal da conclusão.
    """

    if not resultados:
        return None

    if criterio == "Maior demanda":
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
    Exibe os resultados estatísticos de um grupo.
    """

    titulo = resultado.tipo_travessia

    if principal:
        titulo += " — resultado principal"

    with st.container(border=True):
        st.subheader(titulo)

        coluna1, coluna2, coluna3 = st.columns(3)

        coluna1.metric(
            "Demanda horária",
            f"{resultado.demanda_horaria} ped/h",
        )

        coluna2.metric(
            "Tempos medidos",
            f"{resultado.n_amostra}",
        )

        coluna3.metric(
            "Cobertura amostral",
            f"{resultado.cobertura_amostral:.1f}%",
        )

        coluna4, coluna5, coluna6 = st.columns(3)

        coluna4.metric(
            "Tempo médio de espera",
            f"{resultado.tme:.2f} s",
        )

        coluna5.metric(
            "Desvio-padrão",
            f"{resultado.desvio_padrao:.2f} s",
        )

        coluna6.metric(
            "Margem de erro",
            f"{resultado.erro_e0:.2f} s",
        )

        coluna7, coluna8, coluna9 = st.columns(3)

        coluna7.metric(
            "IC do tempo médio",
            (
                f"[{resultado.tme_ic[0]:.2f}; "
                f"{resultado.tme_ic[1]:.2f}] s"
            ),
        )

        coluna8.metric(
            "PVer médio",
            f"{resultado.pver:.0f}",
        )

        coluna9.metric(
            "Limite inferior do PVer",
            f"{resultado.pver_ic[0]:.0f}",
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
    Gera um arquivo Excel com os dados classificados
    e o resumo dos resultados.
    """

    resumo = pd.DataFrame(
        [
            {
                "tipo_travessia": resultado.tipo_travessia,
                "periodo_critico": resultado.periodo_critico,
                "demanda_horaria_ped_h": resultado.demanda_horaria,
                "tempos_medidos_n": resultado.n_amostra,
                "cobertura_amostral_percentual": (
                    resultado.cobertura_amostral
                ),
                "tme_s": resultado.tme,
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
    O aplicativo utiliza a **demanda horária total de pedestres**
    e uma **amostra de tempos de espera**.

    A demanda não precisa ser igual à quantidade de tempos medidos.

    - dois sentidos preenchidos: travessia completa;
    - somente crescente: meia travessia crescente;
    - somente decrescente: meia travessia decrescente;
    - dois sentidos vazios: registro desconsiderado.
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
        "Ative somente quando a demanda representar uma população "
        "fechada e a amostra tiver sido coletada sem reposição."
    ),
)

st.sidebar.markdown(
    f"**PVer crítico:** {CRITICO_PVER:.0f}"
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Critério de decisão positiva**

    Demanda × limite inferior do intervalo de confiança do TME
    deve ser superior a 4.750.
    """
)


# ============================================================
# IDENTIFICAÇÃO
# ============================================================

st.header("1. Identificação da análise")

periodo_input = st.text_input(
    "Período crítico:",
    value="07:00–08:00",
)


# ============================================================
# UPLOAD DO EXCEL
# ============================================================

st.header("2. Importação dos tempos de espera")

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
            st.subheader("Prévia do arquivo")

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

            quantidade_completas = len(
                tempos_completos
            )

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
# DEMANDA HORÁRIA
# ============================================================

if dados_classificados is not None:
    st.header("3. Demanda horária de pedestres")

    st.info(
        """
        A demanda horária corresponde ao total de pedestres contados no
        período, incluindo aqueles cujo tempo de espera não foi medido.

        A quantidade de tempos preenchidos no Excel corresponde apenas
        ao tamanho da amostra estatística.
        """
    )

    total_amostra = (
        len(tempos_completos)
        + len(tempos_meia_crescente)
        + len(tempos_meia_decrescente)
    )

    demanda_total = st.number_input(
        "Demanda horária total de pedestres:",
        min_value=1,
        value=max(total_amostra, 1),
        step=1,
        help=(
            "Total de pedestres observados no período crítico, "
            "mesmo que nem todos tenham o tempo de espera medido."
        ),
    )

    modo_demanda = st.radio(
        "Como deseja informar a demanda dos grupos?",
        options=[
            "Informar separadamente",
            "Distribuir proporcionalmente pela amostra",
            "Usar somente a demanda total",
        ],
        horizontal=True,
    )

    if modo_demanda == "Informar separadamente":
        st.caption(
            "Informe a demanda horária total correspondente a cada grupo."
        )

        coluna_demanda1, coluna_demanda2, coluna_demanda3 = st.columns(3)

        with coluna_demanda1:
            demanda_completas = st.number_input(
                "Demanda — travessias completas:",
                min_value=0,
                value=len(tempos_completos),
                step=1,
            )

        with coluna_demanda2:
            demanda_meia_crescente = st.number_input(
                "Demanda — meias crescentes:",
                min_value=0,
                value=len(tempos_meia_crescente),
                step=1,
            )

        with coluna_demanda3:
            demanda_meia_decrescente = st.number_input(
                "Demanda — meias decrescentes:",
                min_value=0,
                value=len(tempos_meia_decrescente),
                step=1,
            )

        soma_demandas = (
            demanda_completas
            + demanda_meia_crescente
            + demanda_meia_decrescente
        )

        if soma_demandas != demanda_total:
            st.warning(
                f"A soma das demandas dos grupos é {soma_demandas} ped/h, "
                f"mas a demanda total informada é {demanda_total} ped/h."
            )
        else:
            st.success(
                "A soma das demandas dos grupos coincide com a demanda total."
            )

    elif modo_demanda == "Distribuir proporcionalmente pela amostra":
        if total_amostra == 0:
            demanda_completas = 0
            demanda_meia_crescente = 0
            demanda_meia_decrescente = 0

            st.error(
                "Não há tempos válidos para distribuir a demanda."
            )

        else:
            proporcao_completas = (
                len(tempos_completos) / total_amostra
            )

            proporcao_meia_crescente = (
                len(tempos_meia_crescente) / total_amostra
            )

            demanda_completas = round(
                demanda_total * proporcao_completas
            )

            demanda_meia_crescente = round(
                demanda_total * proporcao_meia_crescente
            )

            demanda_meia_decrescente = (
                demanda_total
                - demanda_completas
                - demanda_meia_crescente
            )

            st.warning(
                """
                Essa opção pressupõe que a composição da amostra de tempos
                representa a composição da demanda horária total.
                """
            )

            coluna_demanda1, coluna_demanda2, coluna_demanda3 = st.columns(3)

            coluna_demanda1.metric(
                "Demanda estimada — completas",
                f"{demanda_completas} ped/h",
            )

            coluna_demanda2.metric(
                "Demanda estimada — meia crescente",
                f"{demanda_meia_crescente} ped/h",
            )

            coluna_demanda3.metric(
                "Demanda estimada — meia decrescente",
                f"{demanda_meia_decrescente} ped/h",
            )

    else:
        st.warning(
            """
            A demanda total será aplicada somente a um grupo principal.
            Selecione abaixo qual grupo representa a demanda horária informada.
            """
        )

        grupos_disponiveis = []

        if len(tempos_completos) >= 2:
            grupos_disponiveis.append(
                "Travessia completa"
            )

        if len(tempos_meia_crescente) >= 2:
            grupos_disponiveis.append(
                "Meia travessia — crescente"
            )

        if len(tempos_meia_decrescente) >= 2:
            grupos_disponiveis.append(
                "Meia travessia — decrescente"
            )

        if grupos_disponiveis:
            grupo_demanda_total = st.selectbox(
                "Grupo correspondente à demanda total:",
                options=grupos_disponiveis,
            )
        else:
            grupo_demanda_total = None

        demanda_completas = (
            demanda_total
            if grupo_demanda_total == "Travessia completa"
            else 0
        )

        demanda_meia_crescente = (
            demanda_total
            if grupo_demanda_total == "Meia travessia — crescente"
            else 0
        )

        demanda_meia_decrescente = (
            demanda_total
            if grupo_demanda_total == "Meia travessia — decrescente"
            else 0
        )

    resumo_demanda = pd.DataFrame(
        {
            "Grupo": [
                "Travessia completa",
                "Meia travessia — crescente",
                "Meia travessia — decrescente",
            ],
            "Demanda horária (N)": [
                demanda_completas,
                demanda_meia_crescente,
                demanda_meia_decrescente,
            ],
            "Tempos medidos (n)": [
                len(tempos_completos),
                len(tempos_meia_crescente),
                len(tempos_meia_decrescente),
            ],
        }
    )

    resumo_demanda["Cobertura amostral (%)"] = (
        resumo_demanda["Tempos medidos (n)"]
        / resumo_demanda["Demanda horária (N)"].replace(0, pd.NA)
        * 100
    ).round(1)

    st.subheader("Resumo da demanda e da amostra")

    st.dataframe(
        resumo_demanda,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# CRITÉRIO PRINCIPAL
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
        "Todos os grupos válidos serão apresentados separadamente."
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

        grupos = [
            {
                "nome": "Travessia completa",
                "tempos": tempos_completos,
                "demanda": demanda_completas,
            },
            {
                "nome": "Meia travessia — crescente",
                "tempos": tempos_meia_crescente,
                "demanda": demanda_meia_crescente,
            },
            {
                "nome": "Meia travessia — decrescente",
                "tempos": tempos_meia_decrescente,
                "demanda": demanda_meia_decrescente,
            },
        ]

        for grupo in grupos:
            nome = grupo["nome"]
            tempos = grupo["tempos"]
            demanda = grupo["demanda"]

            if len(tempos) < 2:
                avisos.append(
                    f"{nome}: menos de duas observações de tempo."
                )
                continue

            if demanda <= 0:
                avisos.append(
                    f"{nome}: demanda horária não informada ou igual a zero."
                )
                continue

            try:
                resultado = avaliar_grupo(
                    tipo_travessia=nome,
                    periodo=periodo_input,
                    demanda_horaria=demanda,
                    tempos=tempos,
                    alpha=alpha_selecionado,
                    aplicar_fpc=aplicar_fpc,
                )

                resultados.append(resultado)

            except ValueError as erro:
                avisos.append(
                    f"{nome}: {erro}"
                )

        if avisos:
            with st.expander(
                "Avisos sobre grupos não analisados",
                expanded=False,
            ):
                for aviso in avisos:
                    st.warning(aviso)

        if not resultados:
            st.error(
                "Nenhum grupo possui demanda válida e pelo menos "
                "duas observações de tempo."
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
                st.write(
                    "O resultado principal corresponde ao grupo "
                    "com maior demanda horária."
                )

            elif criterio_final == "Maior PVer médio":
                st.write(
                    "O resultado principal corresponde ao grupo "
                    "com maior PVer médio."
                )

            else:
                st.write(
                    "O resultado principal corresponde ao grupo "
                    "com maior limite inferior do PVer."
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

with st.expander(
    "Nota metodológica"
):
    st.markdown(
        """
        A demanda horária representa o total de pedestres observados no
        período crítico. A amostra corresponde somente aos pedestres cujo
        tempo de espera foi medido.

        Por exemplo, se foram contados 120 pedestres, mas apenas 25 tiveram
        o tempo registrado:

        - demanda horária: 120 ped/h;
        - tamanho da amostra: 25 observações.

        Quando os dois sentidos estão preenchidos para o mesmo pedestre,
        o aplicativo considera uma travessia completa e soma os dois tempos.

        Exemplo:

        - sentido crescente: 20 segundos;
        - sentido decrescente: 30 segundos;
        - tempo total da travessia completa: 50 segundos.

        Pedestres que realizaram somente uma parte da travessia são
        analisados separadamente por sentido.

        A decisão positiva utiliza o produto entre a demanda horária do
        grupo e o limite inferior do intervalo de confiança do tempo médio
        de espera.
        """
    )


st.sidebar.divider()

st.sidebar.markdown(
    "Aplicativo para análise de engenharia de tráfego."
)
