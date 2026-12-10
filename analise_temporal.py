# -*- coding: utf-8 -*-
"""
MÓDULO DE ANÁLISE TEMPORAL
Gera gráficos de evolução do risco ao longo do tempo
"""

import json

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

# Paleta do tema claro (.streamlit/config.toml)
PAPEL, TINTA, TEXTO, GRADE, REGUA = "#F7F5F0", "#14213D", "#556070", "#E9E4DA", "#CBC3B4"
COR_MODELO = {'clinico': "#1F4E79", 'comportamental': "#C8482A"}
NOME_MODELO = {'clinico': "Exames (Random Forest)", 'comportamental': "Questionário (XGBoost)"}
COR_BAIXO, COR_ELEVADO = "#1E6B45", "#A3241A"


def _limiar(tipo_modelo):
    """Limiar de risco elevado do modelo (o mesmo que o app usa para classificar)"""
    with open(f'modelo_{tipo_modelo}_meta.json', encoding='utf-8') as f:
        return json.load(f)['threshold'] * 100


def _eixos(fig, ax):
    fig.patch.set_facecolor(PAPEL)
    ax.set_facecolor(PAPEL)
    for lado in ('top', 'right'):
        ax.spines[lado].set_visible(False)
    for lado in ('left', 'bottom'):
        ax.spines[lado].set_color(REGUA)
    ax.tick_params(colors=TEXTO, labelsize=10)
    ax.grid(axis='y', color=GRADE, linewidth=1)
    ax.set_axisbelow(True)


def criar_grafico_evolucao(predicoes_usuario):
    """Figura com a probabilidade de cada avaliação ao longo do tempo, uma linha por modelo,
    com o limiar de risco elevado de cada modelo tracejado na mesma cor. None se houver menos de 2."""
    if len(predicoes_usuario) < 2:
        return None
    df = pd.DataFrame(predicoes_usuario)
    df['data'] = pd.to_datetime(df['created_at'], utc=True).dt.tz_convert('America/Sao_Paulo').dt.tz_localize(None)
    df = df.sort_values('data')

    fig, ax = plt.subplots(figsize=(10, 4.2))
    _eixos(fig, ax)
    for tipo, grupo in df.groupby('tipo_modelo'):
        cor = COR_MODELO.get(tipo, TINTA)
        ax.plot(grupo['data'], grupo['probabilidade'] * 100, marker='o', linewidth=2, markersize=7,
                color=cor, label=NOME_MODELO.get(tipo, tipo))
        limiar = _limiar(tipo)
        ax.axhline(limiar, color=cor, linestyle=(0, (4, 4)), linewidth=1, alpha=0.7)
        ax.annotate(f"limiar {limiar:.0f}%", xy=(1, limiar), xycoords=('axes fraction', 'data'),
                    xytext=(-4, 4), textcoords='offset points', ha='right', fontsize=9, color=cor)
    ax.set_ylabel('Probabilidade (%)', color=TEXTO, fontsize=10)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
    ax.legend(loc='upper left', frameon=False, fontsize=10, labelcolor=TINTA)
    fig.tight_layout()
    return fig


def criar_grafico_progresso(predicoes_usuario):
    """Figura com a primeira e a última avaliação (do mesmo modelo), coloridas pelo resultado
    em relação ao limiar do modelo. None se houver menos de 2."""
    if len(predicoes_usuario) < 2:
        return None
    df = pd.DataFrame(predicoes_usuario)
    df['data'] = pd.to_datetime(df['created_at'], utc=True).dt.tz_convert('America/Sao_Paulo').dt.tz_localize(None)
    df = df.sort_values('data')
    primeira, ultima = df.iloc[0], df.iloc[-1]
    limiar = _limiar(ultima['tipo_modelo'])

    rotulos = [f"Primeira\n{primeira['data']:%d/%m/%Y}", f"Última\n{ultima['data']:%d/%m/%Y}"]
    valores = [primeira['probabilidade'] * 100, ultima['probabilidade'] * 100]
    cores = [COR_ELEVADO if v >= limiar else COR_BAIXO for v in valores]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    _eixos(fig, ax)
    barras = ax.bar(rotulos, valores, color=cores, width=0.5)
    for barra, v in zip(barras, valores):
        ax.text(barra.get_x() + barra.get_width() / 2, v + 2, f"{v:.1f}%".replace('.', ','),
                ha='center', va='bottom', fontsize=13, fontweight='bold', color=TINTA, family='serif')
    ax.axhline(limiar, color=TINTA, linestyle=(0, (4, 4)), linewidth=1)
    ax.annotate(f"limiar {limiar:.0f}%", xy=(1, limiar), xycoords=('axes fraction', 'data'),
                xytext=(-4, 4), textcoords='offset points', ha='right', fontsize=9, color=TINTA)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Probabilidade (%)', color=TEXTO, fontsize=10)
    fig.tight_layout()
    return fig


def calcular_estatisticas_evolucao(predicoes_usuario):
    """
    Calcula estatísticas de evolução

    Args:
        predicoes_usuario: Lista de predições

    Returns:
        Dicionário com estatísticas
    """

    if len(predicoes_usuario) < 2:
        return None

    df = pd.DataFrame(predicoes_usuario)
    df['data'] = pd.to_datetime(df['created_at'], utc=True).dt.tz_convert('America/Sao_Paulo').dt.tz_localize(None)
    df = df.sort_values('data')

    primeira = df.iloc[0]
    ultima = df.iloc[-1]

    diferenca = (ultima['probabilidade'] - primeira['probabilidade']) * 100
    diferenca_pct = ((ultima['probabilidade'] - primeira['probabilidade']) / primeira['probabilidade']) * 100 if primeira['probabilidade'] > 0 else 0

    dias_decorridos = (ultima['data'] - primeira['data']).days

    return {
        'primeira_prob': primeira['probabilidade'] * 100,
        'ultima_prob': ultima['probabilidade'] * 100,
        'diferenca_absoluta': diferenca,
        'diferenca_percentual': diferenca_pct,
        'dias_decorridos': dias_decorridos,
        'total_predicoes': len(df),
        'media_prob': df['probabilidade'].mean() * 100,
        'melhorou': diferenca < 0,
        'piorou': diferenca > 0,
        'estavel': abs(diferenca) < 5
    }
