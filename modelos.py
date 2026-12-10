# -*- coding: utf-8 -*-
"""
MODELOS - carregamento e cálculo da probabilidade, sem depender do Streamlit
Usado pelo app (app_diabetes.py) e pelo script de dados de demonstração (dados_demo.py).
"""

import json

import numpy as np
import xgboost as xgb


# Modelos em JSON nativo do XGBoost, carregados pelo Booster: não dependem de pickle nem do scikit-learn,
# cujas versões variam entre esta máquina e o Streamlit Cloud
def carregar_modelo(nome):
    """Devolve (modelo, meta) de <nome>.json / <nome>_meta.json; meta['tipo'] = 'xgboost' ou 'random_forest'"""
    with open(f'{nome}_meta.json', encoding='utf-8') as f:
        meta = json.load(f)
    if meta['tipo'] == 'xgboost':
        modelo = xgb.Booster()
        modelo.load_model(f'{nome}.json')
    else:
        with open(f'{nome}.json', encoding='utf-8') as f:
            modelo = [{k: np.array(v) for k, v in arvore.items()} for arvore in json.load(f)['arvores']]
    return modelo, meta


def prever_probabilidade(modelo, meta, linha):
    """Probabilidade de diabetes para um dict {feature: valor}"""
    x = np.array([linha[f] for f in meta['features']], dtype=float)
    if meta['tipo'] == 'xgboost':
        nomes = meta['features'] if modelo.feature_names else None
        return float(modelo.predict(xgb.DMatrix(x[None, :], feature_names=nomes))[0])

    # Random Forest exportado por otimizar_modelo_clinico.py: mesma sequência do pipeline de treino
    for i, f in enumerate(meta['features']):
        if f in meta['zero_e_ausente'] and x[i] == 0:
            x[i] = np.nan  # no dataset Pima, zero nesses exames significa "não medido"
    x = np.where(np.isnan(x), meta['imputer_medianas'], x)
    # O scikit-learn arredonda a entrada para float32 e compara com os limites em float64
    z = ((x - meta['scaler_media']) / meta['scaler_escala']).astype(np.float32).astype(np.float64)
    total = 0.0
    for a in modelo:
        no = 0
        while a['esquerda'][no] != -1:
            no = a['esquerda'][no] if z[a['variavel'][no]] <= a['limite'][no] else a['direita'][no]
        total += a['prob'][no]
    return float(total / len(modelo))


def faixa_idade_brfss(idade: int) -> int:
    """BRFSS codifica idade em faixas: 1 = 18-24, 2 = 25-29, ..., 13 = 80+"""
    return 1 if idade < 25 else min(13, (idade - 25) // 5 + 2)
