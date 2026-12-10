# -*- coding: utf-8 -*-
"""
MÓDULO DE ANÁLISE TEMPORAL
Estatísticas e gráfico de evolução do risco ao longo do tempo
"""

import json

import altair as alt
import pandas as pd

# Paleta do tema claro (.streamlit/config.toml)
TEXTO, GRADE, REGUA = "#52627A", "#EDF1F6", "#CBD3DE"
COR_MODELO = {'clinico': "#0F766E", 'comportamental': "#E08A1E"}
NOME_MODELO = {'clinico': "Exames laboratoriais", 'comportamental': "Questionário rápido"}


def _limiar(tipo_modelo):
    """Limiar de risco elevado do modelo (o mesmo que o app usa para classificar)"""
    with open(f'modelo_{tipo_modelo}_meta.json', encoding='utf-8') as f:
        return json.load(f)['threshold'] * 100


def grafico_evolucao(predicoes_usuario, altura=260):
    """Gráfico Altair da probabilidade de cada avaliação ao longo do tempo, uma linha por modelo, com o
    limiar de risco elevado de cada modelo tracejado na mesma cor. None se houver menos de 2 avaliações."""
    if len(predicoes_usuario) < 2:
        return None
    df = pd.DataFrame(predicoes_usuario)
    df['data'] = pd.to_datetime(df['created_at'], utc=True, format='ISO8601').dt.tz_convert('America/Sao_Paulo').dt.tz_localize(None)
    df['prob'] = df['probabilidade'] * 100
    df['modelo'] = df['tipo_modelo'].map(NOME_MODELO).fillna(df['tipo_modelo'])
    df['resultado_txt'] = df['resultado'].map({1: 'Risco elevado', 0: 'Risco baixo'})
    df = df.sort_values('data')

    tipos = [t for t in ('comportamental', 'clinico') if t in set(df['tipo_modelo'])]
    limiares = pd.DataFrame([{'modelo': NOME_MODELO[t], 'limiar': _limiar(t),
                              'texto': f"limiar {_limiar(t):.0f}%"} for t in tipos])
    # Escala até um pouco acima do maior valor ou limiar: com 0-100 fixo, riscos baixos viram uma linha reta no chão
    teto = min(100, max(df['prob'].max(), limiares['limiar'].max()) * 1.25 + 2)

    cores = alt.Scale(domain=[NOME_MODELO[t] for t in tipos], range=[COR_MODELO[t] for t in tipos])
    legenda = alt.Legend(orient='bottom', title=None, labelColor=TEXTO, labelFontSize=12) if len(tipos) > 1 else None
    x = alt.X('data:T', title=None, axis=alt.Axis(format='%d/%m', labelAngle=0, labelColor=TEXTO, grid=False,
                                                   domainColor=REGUA, tickColor=REGUA))
    y = alt.Y('prob:Q', title=None, scale=alt.Scale(domain=[0, teto], nice=False),
              axis=alt.Axis(labelExpr="datum.value + '%'", labelColor=TEXTO, gridColor=GRADE, domain=False,
                            ticks=False, tickCount=5))

    linhas = alt.Chart(df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=55, filled=True)).encode(
        x=x, y=y, color=alt.Color('modelo:N', scale=cores, legend=legenda),
        tooltip=[alt.Tooltip('data:T', title='Data', format='%d/%m/%Y'), alt.Tooltip('modelo:N', title='Avaliação'),
                 alt.Tooltip('prob:Q', title='Probabilidade (%)', format='.1f'),
                 alt.Tooltip('resultado_txt:N', title='Resultado')])
    regras = alt.Chart(limiares).mark_rule(strokeDash=[4, 4], strokeWidth=1, opacity=0.8).encode(
        y='limiar:Q', color=alt.Color('modelo:N', scale=cores, legend=legenda))
    textos = alt.Chart(limiares).mark_text(align='right', dy=-7, fontSize=11).encode(
        y='limiar:Q', x=alt.value('width'), text='texto:N', color=alt.Color('modelo:N', scale=cores, legend=legenda))
    return (alt.layer(regras, textos, linhas).properties(height=altura, padding={'left': 8, 'right': 4, 'top': 6, 'bottom': 4})
            .configure_view(stroke=None).configure(font='IBM Plex Sans'))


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
    df['data'] = pd.to_datetime(df['created_at'], utc=True, format='ISO8601').dt.tz_convert('America/Sao_Paulo').dt.tz_localize(None)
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
