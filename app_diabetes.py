# -*- coding: utf-8 -*-
"""
INTERFACE WEB - SISTEMA DE PREDICAO DE DIABETES
TCC: Agente de IA para Estimativa de Risco de Diabetes Tipo 2
Autor: David Reis
"""

import streamlit as st
# import lightgbm as lgb  # Desabilitado para economizar RAM
# from catboost import CatBoostClassifier  # Desabilitado para economizar RAM
import warnings
import os
import re
import tempfile
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo
warnings.filterwarnings('ignore')

# Importar módulos
from supabase_db import db as supabase_db
from auth import auth, SENHA_MINIMA
from privacidade import TERMO_PRIVACIDADE
import diario
import modelos
import medico
from medico import UFS
from pdf_generator import gerar_relatorio_predicao
# from shap_explicabilidade import criar_grafico_barras_shap, obter_top_features_shap  # Desabilitado - muito pesado
from analise_temporal import grafico_evolucao, calcular_estatisticas_evolucao
import json
import html

# Configuração da página
st.set_page_config(
    page_title="NeuroVita · Risco de diabetes",
    page_icon="⚕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Tema "clínico claro": fundo branco, texto azul-marinho e um único destaque azul. Títulos e números
# em serifa (Source Serif 4), texto em IBM Plex Sans. Pouca caixa: listas com linhas finas, cartões só
# onde há formulário ou resultado. As fontes são carregadas pelo tema (.streamlit/config.toml).
st.markdown("""
<style>
    :root {
        --bg: #FFFFFF;
        --sidebar: #F2F7F6;
        --surface: #FFFFFF;
        --surface-2: #F1F4F8;
        --border: #E3E8EF;
        --border-strong: #CBD3DE;
        --border-input: #D5DCE5;
        --text: #334155;
        --heading: #0B2E2C;
        --subtle: #52627A;
        --muted: #7A879A;
        --accent: #0F766E;
        --accent-hover: #0B5D57;
        --accent-soft: rgba(15, 118, 110, 0.08);
        --on-accent: #FFFFFF;
        --ink: #0B2E2C;
        --success-bg: #E2F0E7;
        --success: #1E6B45;
        --warning-bg: #FAEFD7;
        --warning: #8A5A00;
        --danger-bg: #F9E1DC;
        --danger: #A3241A;
        --info-bg: #E3EAF4;
        --info: #0F766E;
        /* Régua de risco: tons suaves, com claridade bem diferente entre as faixas (legível para daltônicos) */
        --risco-baixo: #A9DCC9;
        --risco-alto: #E58A6F;
        --serif: "Outfit", "IBM Plex Sans", system-ui, sans-serif;
    }

    .stApp { background: var(--bg); }

    .block-container {
        max-width: 1080px !important;
        padding-top: 1.75rem !important;  /* a barra do topo do Streamlit é transparente e só tem o menu à direita */
        padding-bottom: 2.5rem !important;
    }

    [data-testid="stVerticalBlock"] { gap: 0.75rem !important; }

    h1, h2, h3, h4, h5 { color: var(--heading) !important; letter-spacing: -0.005em !important; }
    h1, h2, h3 { font-family: var(--serif) !important; font-weight: 600 !important; }
    h2 { font-size: 22px !important; }
    h3 {
        font-size: 19px !important; padding: 18px 0 8px !important; margin-bottom: 4px !important;
        border-bottom: 1px solid var(--border-strong);
    }
    h4, h5 { font-size: 14px !important; font-weight: 600 !important; }
    p, li { font-size: 14px !important; }
    p { margin-bottom: 4px !important; }

    /* O Streamlit compensa a margem de 16px dos parágrafos com -16px no container; como a margem foi reduzida, zera a compensação */
    [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
    [data-testid="stAlertContainer"] p { margin-bottom: 0 !important; }

    hr { border-color: var(--border) !important; margin: 8px 0 !important; }

    /* ---------- Cabeçalho das páginas ---------- */
    .page-header { display: flex; flex-direction: column; gap: 6px; padding-bottom: 14px; }
    .page-header .eyebrow {
        font-size: 11px; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; color: var(--accent);
    }
    .page-header .title {
        font-family: var(--serif); font-size: 34px; line-height: 40px; font-weight: 600; color: var(--heading);
        letter-spacing: -0.01em;
    }
    .page-header .subtitle { color: var(--subtle); font-size: 15px; max-width: 640px; }

    /* ---------- Cards, etiquetas e listas ---------- */
    .card {
        background: var(--surface); border: 1px solid var(--border); border-radius: 4px;
        padding: 20px 22px; display: flex; flex-direction: column; gap: 10px; height: 100%; box-sizing: border-box;
    }
    .card-title { font-weight: 600; color: var(--heading); font-size: 15px; }
    .card-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .card-big {
        font-family: var(--serif); font-size: 34px; line-height: 40px; font-weight: 600; color: var(--heading);
        font-variant-numeric: lining-nums tabular-nums;
    }
    .card-note { font-size: 12px; color: var(--muted); }
    .card-text { color: var(--text); font-size: 14px; line-height: 21px; }

    /* Cards lado a lado ficam com a mesma altura (o card é o único elemento da coluna) */
    [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:only-child:has(.card) { flex: 1; }
    [data-testid="stElementContainer"]:only-child:has(.card) .stMarkdown,
    [data-testid="stElementContainer"]:only-child:has(.card) .stMarkdown > div,
    [data-testid="stElementContainer"]:only-child:has(.card) [data-testid="stMarkdownContainer"] { height: 100%; }

    /* Números de destaque: uma faixa entre duas réguas, sem caixas */
    .kpis {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
        border-top: 2px solid var(--ink); border-bottom: 1px solid var(--border-strong); margin: 4px 0 8px;
    }
    .kpi { padding: 14px 20px 16px; display: flex; flex-direction: column-reverse; gap: 2px; border-left: 1px solid var(--border); }
    .kpi:first-child { border-left: none; padding-left: 0; }
    .kpi span { font-size: 12px; color: var(--subtle); line-height: 16px; }
    .kpi b {
        font-family: var(--serif); font-size: 40px; line-height: 46px; font-weight: 600; color: var(--heading);
        font-variant-numeric: lining-nums tabular-nums;
    }
    .kpi.alerta b { color: var(--danger); }
    .kpi.aviso b { color: var(--warning); }

    /* Recomendações: cada item numa linha com marcador */
    .recs { display: flex; flex-direction: column; }
    .rec { display: flex; gap: 12px; align-items: flex-start; padding: 10px 0; border-bottom: 1px solid var(--border); }
    .rec:last-child { border-bottom: none; padding-bottom: 0; }
    .rec .ponto { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); flex: none; margin-top: 8px; }
    .rec div { font-size: 14px; line-height: 21px; color: var(--text); }
    .rec b { color: var(--heading); font-weight: 600; }

    /* Containers com key "card_*" viram cards (aceitam botões dentro, ao contrário do HTML puro) */
    [class*="st-key-card_"] {
        background: var(--surface); border: 1px solid var(--border) !important; border-radius: 4px !important;
        padding: 20px 22px !important;
    }
    [class*="st-key-card_"] [data-testid="stVerticalBlock"] { gap: 10px !important; }
    [class*="st-key-card_"] .stButton:last-child { margin-top: auto; }

    /* Lista "Precisam de atenção": linhas separadas por régua fina, sem caixa */
    [class*="st-key-card_atencao_"] {
        background: transparent !important; border: none !important; border-bottom: 1px solid var(--border) !important;
        border-radius: 0 !important; padding: 12px 0 !important;
    }
    [class*="st-key-card_atencao_"]:hover { background: rgba(15, 35, 71, 0.03) !important; }
    .linha-paciente { display: flex; align-items: center; gap: 16px; padding-left: 4px; }
    .linha-paciente .risco {
        font-family: var(--serif); font-size: 26px; line-height: 30px; font-weight: 600; width: 76px; flex: none;
        font-variant-numeric: lining-nums tabular-nums; color: var(--heading);
    }
    .linha-paciente .risco.alto { color: var(--danger); }
    .linha-paciente .risco small { font-family: "IBM Plex Sans", sans-serif; font-size: 11px; font-weight: 500; color: var(--muted); display: block; line-height: 14px; }
    .linha-paciente .nome { color: var(--heading); font-weight: 600; font-size: 15px; }
    .linha-paciente .detalhe { font-size: 13px; color: var(--subtle); margin-top: 2px; }
    .linha-paciente .achados { font-size: 13px; color: var(--warning); font-weight: 600; white-space: nowrap; }

    /* Botão terciário fora do menu funciona como link */
    [data-testid="stMain"] .stButton > button[kind="tertiary"] {
        color: var(--accent) !important; padding: 0 !important; min-height: 0; font-size: 13px; font-weight: 600 !important;
    }
    [data-testid="stMain"] .stButton > button[kind="tertiary"] * { color: var(--accent) !important; }
    [data-testid="stMain"] .stButton > button[kind="tertiary"]:hover { text-decoration: underline; background: transparent !important; }

    /* Réguas coloridas (IMC, risco): o valor aparece como um marcador sobre as faixas */
    .escala { position: relative; height: 8px; margin: 14px 0 4px; }
    .escala .faixas { position: absolute; inset: 0; border-radius: 4px; overflow: hidden; }
    .escala .faixas div { position: absolute; top: 0; bottom: 0; opacity: 0.55; }
    .escala .marcador {
        position: absolute; top: 50%; width: 14px; height: 14px; border-radius: 50%; transform: translate(-50%, -50%);
        background: var(--ink); border: 3px solid var(--surface); box-shadow: 0 0 0 1px var(--ink);
    }
    .escala-rotulos { position: relative; height: 14px; font-size: 11px; color: var(--muted); }
    .escala-rotulos span { position: absolute; transform: translateX(-50%); }
    .escala-legenda { display: flex; justify-content: space-between; gap: 8px; font-size: 12px; color: var(--muted); }
    .escala-legenda i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
    .significado {
        background: var(--accent-soft); border-radius: 12px; padding: 12px 16px;
        color: var(--text); font-size: 14px; line-height: 21px;
    }
    .significado b { color: var(--heading); }

    .estado {
        width: 22px; height: 22px; flex: none; border-radius: 50%; display: flex; align-items: center;
        justify-content: center; font-size: 12px; font-weight: 700;
    }
    .estado.success { background: var(--success-bg); color: var(--success); }
    .estado.warning { background: var(--warning-bg); color: var(--warning); }
    .estado.danger { background: var(--danger-bg); color: var(--danger); }
    .estado.info { background: var(--info-bg); color: var(--info); }
    .estado.neutral { background: var(--surface-2); color: var(--muted); }

    /* Card do próximo passo: a ação recomendada fica em destaque */
    .st-key-card_passo { background: var(--surface) !important; border: 1px solid var(--border) !important; border-top: 3px solid var(--accent) !important; }

    .progresso { height: 4px; border-radius: 2px; background: var(--surface-2); overflow: hidden; margin: 2px 0 4px; }
    .progresso div { height: 100%; background: var(--success); }

    .tecnico { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0; border-top: 1px solid var(--border); }
    .tecnico div { padding: 10px 14px 10px 0; display: flex; flex-direction: column; gap: 2px; border-bottom: 1px solid var(--border); }
    .tecnico > div > span { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
    .tecnico b { color: var(--heading); font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
    .tabela code { font-size: 12px; color: var(--subtle); background: transparent; }

    .lozenge {
        display: inline-block; font-size: 12px; font-weight: 600; padding: 1px 8px; border-radius: 999px;
        white-space: nowrap; line-height: 18px;
    }
    .lozenge.success { background: var(--success-bg); color: var(--success); }
    .lozenge.warning { background: var(--warning-bg); color: var(--warning); }
    .lozenge.danger { background: var(--danger-bg); color: var(--danger); }
    .lozenge.info { background: var(--info-bg); color: var(--info); }
    .lozenge.neutral { background: var(--surface-2); color: var(--subtle); }

    .fatores { display: flex; flex-direction: column; }
    .fator {
        display: flex; align-items: center; gap: 12px;
        padding: 10px 0; border-bottom: 1px solid var(--border);
    }
    .fator:last-child { border-bottom: none; }
    .fator .nome { color: var(--heading); }
    .fator .detalhe { font-size: 12px; color: var(--muted); }

    .tabela { width: 100%; border-collapse: collapse; font-size: 14px; }
    .tabela th {
        text-align: left; font-size: 11px; font-weight: 600; color: var(--subtle); text-transform: uppercase;
        letter-spacing: 0.06em; padding: 10px 16px; border-bottom: 1px solid var(--border-strong);
    }
    .tabela td { padding: 12px 16px; border-bottom: 1px solid var(--border); color: var(--text); }
    .tabela tr:last-child td { border-bottom: none; }
    /* O Streamlit desenha bordas em todas as células de tabelas no markdown */
    .tabela th, .tabela td { border-left: none !important; border-right: none !important; border-top: none !important; }
    .tabela-card table { margin: 0 !important; }

    /* Ícone de link que o Streamlit põe ao lado dos títulos */
    [data-testid="stHeaderActionElements"] { display: none !important; }
    .tabela-card { background: var(--surface); border: 1px solid var(--border); border-radius: 4px; overflow-x: auto; }

    /* ---------- Resultado da avaliação ---------- */
    .risco-prob {
        font-family: var(--serif); font-size: 48px; line-height: 54px; font-weight: 600; color: var(--heading);
        font-variant-numeric: lining-nums tabular-nums;
    }
    .risco-barra { position: relative; height: 8px; border-radius: 4px; background: var(--surface-2); margin: 18px 0 6px; }
    .risco-barra .preenchido { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 4px; }
    .risco-barra .limite { position: absolute; top: -6px; bottom: -6px; width: 2px; background: var(--ink); }
    .risco-legenda { position: relative; height: 16px; font-size: 12px; color: var(--muted); }
    .risco-legenda span { position: absolute; transform: translateX(-50%); white-space: nowrap; }

    /* Métricas do Streamlit (st.metric) no mesmo estilo dos números de destaque */
    [data-testid="stMetricLabel"] p { font-size: 12px !important; color: var(--subtle) !important; }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div, [data-testid="stMetricValue"] p {
        font-family: var(--serif) !important; font-size: 34px !important; line-height: 40px !important;
        font-weight: 600 !important; color: var(--heading) !important;
    }
    [data-testid="stMetricDelta"] p { font-size: 13px !important; }

    /* ---------- Botões ---------- */
    .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
        border-radius: 4px !important; font-weight: 500 !important; min-height: 38px;
        transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    }
    .stButton > button[kind="secondary"], .stDownloadButton > button {
        background: var(--surface) !important; border: 1px solid var(--border-strong) !important; color: var(--heading) !important;
    }
    .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
        border-color: var(--ink) !important; color: var(--ink) !important;
    }

    button[kind="primary"], button[kind="primaryFormSubmit"] {
        background: var(--accent) !important; border: none !important;
        color: var(--on-accent) !important; font-weight: 600 !important;
    }
    button[kind="primary"] *, button[kind="primaryFormSubmit"] * { color: var(--on-accent) !important; }
    button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover { background: var(--accent-hover) !important; }
    button[kind="primary"]:disabled, button[kind="primaryFormSubmit"]:disabled {
        background: var(--surface-2) !important; cursor: not-allowed;
    }
    button[kind="primary"]:disabled *, button[kind="primaryFormSubmit"]:disabled * { color: var(--muted) !important; }

    /* ---------- Campos ---------- */
    .stTextInput label, .stNumberInput label, .stSelectbox label, .stTextArea label,
    .stDateInput label, .stRadio > label, .stMultiSelect label {
        color: var(--subtle) !important; font-weight: 600 !important; font-size: 12px !important;
    }
    input::placeholder, textarea::placeholder { color: var(--muted) !important; opacity: 1 !important; }

    [data-testid="stForm"] {
        background: var(--surface) !important; border: 1px solid var(--border) !important;
        border-radius: 4px !important; padding: 20px 22px !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) { border-radius: 4px; }

    /* ---------- Abas ---------- */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid var(--border-strong); }
    .stTabs [data-baseweb="tab"] { padding: 10px 4px !important; color: var(--subtle) !important; font-weight: 500 !important; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { color: var(--heading) !important; font-weight: 600 !important; }
    .stTabs [data-baseweb="tab-highlight"] { background: var(--accent) !important; }

    /* ---------- Avisos ---------- */
    [data-testid="stAlertContainer"] { border-radius: 4px !important; }

    /* ---------- Menu lateral ---------- */
    [data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid var(--border); }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 2px !important; }

    .marca { display: flex; flex-direction: column; gap: 2px; padding: 0 12px 18px; border-bottom: 1px solid var(--border-strong); margin-bottom: 6px; }
    .marca .nome { font-family: var(--serif); font-weight: 600; color: var(--heading); font-size: 21px; line-height: 26px; letter-spacing: -0.01em; }
    .marca .nome i { font-style: normal; color: var(--accent); }
    .marca .desc { font-size: 12px; color: var(--muted); }

    .grupo-menu {
        font-size: 10.5px; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase;
        color: var(--muted); padding: 16px 12px 4px;
    }

    /* Itens do menu: texto simples; o ativo vira uma "aba" branca com régua azul à esquerda */
    [data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start; min-height: 36px; padding: 6px 12px; border: none !important;
        border-radius: 4px !important; background: transparent !important;
        transition: background 0.15s ease, color 0.15s ease;
    }
    [data-testid="stSidebar"] .stButton > button[kind="tertiary"] { color: var(--subtle) !important; }
    [data-testid="stSidebar"] .stButton > button[kind="tertiary"]:hover { color: var(--heading) !important; background: rgba(255, 255, 255, 0.7) !important; }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: var(--surface) !important; color: var(--heading) !important; font-weight: 600 !important;
        box-shadow: inset 2px 0 0 var(--accent), 0 2px 10px rgba(15, 35, 71, 0.05);
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] * { color: var(--heading) !important; }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] [data-testid="stIconMaterial"] { color: var(--accent) !important; }
    [data-testid="stSidebar"] .stButton > button > div { justify-content: flex-start; }

    /* Perfil no pé do menu: sem caixa, separado por uma régua */
    [data-testid="stSidebar"] .st-key-card_perfil {
        background: transparent !important; border: none !important; border-top: 1px solid var(--border-strong) !important;
        border-radius: 0 !important; padding: 16px 0 0 !important;
    }
    .perfil-card { display: flex; flex-direction: column; gap: 12px; padding: 0 12px 6px; }
    .perfil-topo { display: flex; align-items: center; gap: 10px; }
    .avatar {
        width: 36px; height: 36px; flex: none; border-radius: 50%; background: var(--ink);
        color: #FFFFFF; display: flex; align-items: center; justify-content: center; font-weight: 600; font-size: 13px;
        letter-spacing: 0.02em;
    }
    .perfil-nome { color: var(--heading); font-weight: 600; line-height: 18px; }
    .perfil-tipo { font-size: 12px; color: var(--muted); }
    .perfil-resumo { font-size: 12px; color: var(--subtle); line-height: 17px; }
    .perfil-imc { border-top: 1px solid var(--border); border-bottom: 1px solid var(--border); padding: 10px 0 8px; }
    .perfil-imc .rotulo { font-size: 12px; font-weight: 600; color: var(--subtle); }
    .perfil-imc .valor { color: var(--heading); font-weight: 600; font-size: 14px; }
    .perfil-frase { font-size: 12px; color: var(--text); line-height: 17px; padding-top: 4px; }

    /* Editar perfil e Sair viram links lado a lado */
    [data-testid="stSidebar"] .st-key-perfil_editar button,
    [data-testid="stSidebar"] .st-key-perfil_sair button { min-height: 30px; color: var(--subtle) !important; }
    [data-testid="stSidebar"] .st-key-perfil_editar button *,
    [data-testid="stSidebar"] .st-key-perfil_sair button * { color: var(--subtle) !important; }
    [data-testid="stSidebar"] .st-key-perfil_editar button p,
    [data-testid="stSidebar"] .st-key-perfil_sair button p { font-size: 13px !important; }
    [data-testid="stSidebar"] .st-key-perfil_editar button:hover *,
    [data-testid="stSidebar"] .st-key-perfil_sair button:hover * { color: var(--heading) !important; }
    /* Atalho de compartilhar: a ação do perfil em destaque */
    [data-testid="stSidebar"] .st-key-perfil_compartilhar button {
        justify-content: center; background: var(--accent) !important; min-height: 34px; margin: 0 12px 6px;
        padding: 4px 8px !important; gap: 6px; border-radius: 4px !important; width: calc(100% - 24px) !important;
    }
    [data-testid="stSidebar"] .st-key-perfil_compartilhar button > div { justify-content: center; }
    [data-testid="stSidebar"] .st-key-perfil_compartilhar button,
    [data-testid="stSidebar"] .st-key-perfil_compartilhar button * { color: #FFFFFF !important; }
    [data-testid="stSidebar"] .st-key-perfil_compartilhar button p { font-size: 13px !important; }

    .aviso-rodape { font-size: 11.5px; color: var(--muted); padding: 14px 12px 0; line-height: 16px; }

    /* ---------- Login ---------- */
    .login-marca { display: flex; align-items: center; gap: 10px; padding: 8px 0 18px; }
    .login-marca .title { font-family: var(--serif); font-size: 26px; line-height: 32px; font-weight: 700; color: var(--heading); letter-spacing: -0.02em; }
    .login-painel {
        position: relative; overflow: hidden; background: var(--accent); color: #FFFFFF; border-radius: 20px;
        padding: 40px 36px 32px; min-height: 520px; display: flex; flex-direction: column; justify-content: space-between;
    }
    .login-painel::after {
        content: ""; position: absolute; right: -90px; top: -90px; width: 260px; height: 260px; border-radius: 50%;
        border: 38px solid rgba(255, 255, 255, 0.08);
    }
    .login-painel .marca-topo { display: flex; align-items: center; gap: 10px; font-family: var(--serif); font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }
    .login-painel .marca-topo svg rect { fill: #FFFFFF; }
    .login-painel .marca-topo svg path { stroke: #0F766E; }
    .login-painel h1 {
        font-family: var(--serif) !important; color: #FFFFFF !important; font-size: 34px !important; line-height: 40px !important;
        font-weight: 600 !important; letter-spacing: -0.02em !important; margin: 36px 0 12px !important; padding: 0 !important; max-width: 420px;
    }
    .login-painel .lead { font-size: 15px; line-height: 23px; color: rgba(255, 255, 255, 0.86); max-width: 400px; }
    .login-numeros { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 32px; padding-top: 22px; border-top: 1px solid rgba(255, 255, 255, 0.22); }
    .login-numeros b { display: block; font-family: var(--serif); font-size: 26px; line-height: 30px; font-weight: 700; color: #FFFFFF; }
    .login-numeros span { display: block; font-size: 12px; line-height: 16px; color: rgba(255, 255, 255, 0.78); margin-top: 4px; }
    /* No celular o painel vira uma faixa curta acima do formulário: sem o parágrafo, para o login aparecer sem rolar */
    @media (max-width: 760px) {
        .login-painel { min-height: 0; padding: 22px 20px; border-radius: 16px; }
        .login-painel h1 { font-size: 22px !important; line-height: 28px !important; margin: 16px 0 0 !important; }
        .login-painel .lead { display: none; }
        .login-numeros { margin-top: 16px; padding-top: 14px; gap: 10px; }
        .login-numeros b { font-size: 20px; line-height: 24px; }
        .login-numeros span { font-size: 11px; line-height: 14px; }
    }
    .auth-footer { text-align: center; margin-top: 12px; font-size: 12px; color: var(--muted); }

    /* ---------- Painel do paciente ----------
       Faixa principal sem caixas: risco à esquerda, diário à direita separado por régua vertical */
    .rotulo-secao {
        font-size: 12px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: var(--subtle);
    }
    .st-key-painel_topo { border-top: 1px solid var(--border); padding-top: 26px; margin-top: 4px; }
    .st-key-painel_diario { border-left: 1px solid var(--border); padding-left: 26px; }
    .st-key-painel_risco [data-testid="stVerticalBlock"], .st-key-painel_diario [data-testid="stVerticalBlock"] { gap: 12px !important; }

    .risco-hero {
        display: flex; align-items: baseline; gap: 4px; font-family: var(--serif); color: var(--heading);
        font-variant-numeric: lining-nums tabular-nums;
    }
    .risco-hero b { font-size: 68px; line-height: 68px; font-weight: 600; letter-spacing: -0.03em; }
    .risco-hero span { font-size: 26px; color: var(--muted); }

    /* Régua grande com etiqueta "Atual" apontando para o valor */
    .escala.grande { height: 12px; margin-top: 38px; }
    .escala.grande .faixas div { opacity: 0.75; }
    .escala .ponteiro {
        position: absolute; bottom: 100%; margin-bottom: 5px; transform: translateX(-50%);
        display: flex; flex-direction: column; align-items: center; gap: 1px;
    }
    .escala .ponteiro span {
        font-size: 10px; font-weight: 600; color: var(--heading); background: var(--surface); line-height: 15px;
        border: 1px solid var(--border); border-radius: 3px; padding: 0 5px; white-space: nowrap;
        box-shadow: 0 1px 2px rgba(15, 35, 71, 0.06);
    }
    .escala .ponteiro i { width: 0; height: 0; border-left: 5px solid transparent; border-right: 5px solid transparent; border-top: 5px solid var(--ink); }

    /* Chamada do próximo passo: fundo azul-acinzentado com régua azul */
    .st-key-chamada_passo {
        background: var(--sidebar); border-left: 4px solid var(--accent); border-radius: 4px; padding: 16px 18px;
    }
    .st-key-chamada_passo [data-testid="stVerticalBlock"] { gap: 10px !important; }
    .chamada { display: flex; gap: 12px; align-items: flex-start; }
    .chamada .estado { margin-top: 1px; }
    .chamada b { display: block; color: var(--heading); font-size: 14px; font-weight: 600; margin-bottom: 2px; }
    .chamada div { color: var(--text); font-size: 14px; line-height: 21px; }
    .st-key-chamada_passo .stButton { padding-left: 34px; }

    /* Diário de hoje: cada item numa linha com caixa de seleção (preenchida quando registrado) */
    .tarefas { display: flex; flex-direction: column; gap: 10px; }
    .tarefa { display: flex; align-items: flex-start; gap: 12px; padding: 11px 12px; border: 1px solid var(--border); border-radius: 4px; }
    .tarefa .caixa {
        width: 18px; height: 18px; flex: none; margin-top: 1px; border: 1px solid var(--border-strong); border-radius: 3px;
        display: flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 700; color: #FFFFFF;
    }
    .tarefa.feita .caixa { background: var(--accent); border-color: var(--accent); }
    .tarefa .nome { font-size: 14px; font-weight: 500; color: var(--heading); line-height: 20px; }
    .tarefa .valor { font-size: 12px; color: var(--muted); line-height: 16px; }
    .tarefa.feita .valor { color: var(--subtle); }
    .contagem { font-size: 12px; font-weight: 600; color: var(--accent); }

    /* Cards de nova avaliação: ícone em quadro, título em serifa, ação como link com seta */
    .icone-tile {
        width: 40px; height: 40px; border-radius: 4px; background: var(--sidebar); color: var(--heading);
        display: flex; align-items: center; justify-content: center; margin-bottom: 4px; transition: background 0.2s, color 0.2s;
    }
    .titulo-serifa { font-family: var(--serif); font-size: 19px; line-height: 24px; font-weight: 600; color: var(--heading); }
    .st-key-card_questionario, .st-key-card_exames { transition: border-color 0.2s ease, box-shadow 0.2s ease; }
    .st-key-card_questionario:hover, .st-key-card_exames:hover {
        border-color: var(--accent) !important; box-shadow: 0 2px 10px rgba(15, 35, 71, 0.05);
    }
    .st-key-card_questionario:hover .icone-tile, .st-key-card_exames:hover .icone-tile { background: var(--accent-soft); color: var(--accent); }

    /* Cabeçalho de seção com régua em cima e um resumo à direita */
    .secao-topo {
        display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
        border-top: 1px solid var(--border); padding-top: 26px; margin-top: 14px; margin-bottom: 14px;
    }
    .secao-topo .titulo { font-family: var(--serif); font-size: 22px; line-height: 28px; font-weight: 600; color: var(--heading); }
    .secao-topo .nota { font-size: 13px; color: var(--subtle); margin-top: 2px; }
    .comparativo { display: flex; align-items: center; gap: 14px; }
    .comparativo > div { display: flex; flex-direction: column; }
    .comparativo > div:first-child { align-items: flex-end; }
    .comparativo small { font-size: 12px; color: var(--muted); }
    .comparativo b { font-family: var(--serif); font-size: 20px; line-height: 24px; font-weight: 600; color: var(--heading); font-variant-numeric: tabular-nums; }
    .comparativo b.melhorou { color: var(--success); }
    .comparativo b.piorou { color: var(--danger); }
    .comparativo .divisor { width: 1px; height: 30px; background: var(--border-strong); }

    .tabela tbody tr:hover td { background: rgba(15, 35, 71, 0.02); }

    /* Questionário: resumo do perfil e uma pergunta por linha, separadas por régua fina */
    .resumo-perfil { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
    .resumo-perfil > span:last-child { color: var(--heading); font-weight: 500; }
    [class*="st-key-pergunta_"] { border-top: 1px solid var(--border); padding-top: 12px; }
    .pergunta { display: flex; gap: 14px; align-items: flex-start; }
    .pergunta .numero {
        font-family: var(--serif); font-size: 20px; line-height: 22px; font-weight: 600; color: var(--accent);
        width: 16px; flex: none;
    }
    .pergunta b { display: block; color: var(--heading); font-size: 14px; font-weight: 500; line-height: 21px; }
    .pergunta small { display: block; color: var(--muted); font-size: 12px; line-height: 17px; margin-top: 2px; }

    /* Lista de avaliações: cada linha abre as respostas */
    .lista-avaliacoes details { border-bottom: 1px solid var(--border); }
    .lista-avaliacoes details:last-child { border-bottom: none; }
    .lista-avaliacoes summary {
        list-style: none; cursor: pointer; display: grid; grid-template-columns: minmax(0, 1fr) auto auto 10px;
        align-items: center; gap: 10px; padding: 10px 14px; font-size: 13.5px; color: var(--text);
    }
    .lista-avaliacoes summary::-webkit-details-marker { display: none; }
    .lista-avaliacoes summary:focus { outline: none !important; box-shadow: none !important; }
    .lista-avaliacoes summary:focus-visible { box-shadow: inset 0 0 0 2px var(--accent) !important; }
    .lista-avaliacoes summary:hover { background: rgba(15, 35, 71, 0.02); }
    .lista-avaliacoes .data { color: var(--heading); }
    .lista-avaliacoes .data small { display: block; font-size: 12px; color: var(--muted); line-height: 16px; }
    .lista-avaliacoes .tecnico { grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); }
    .st-key-lista_rolagem { padding-right: 4px; }
    .lista-avaliacoes summary .lozenge { justify-self: start; }
    .lista-avaliacoes .prob { color: var(--heading); font-weight: 600; font-variant-numeric: tabular-nums; text-align: right; }
    .lista-avaliacoes .seta::after { content: "›"; display: inline-block; color: var(--muted); font-size: 18px; transition: transform 0.15s; }
    .lista-avaliacoes details[open] .seta::after { transform: rotate(90deg); }
    .lista-avaliacoes details[open] summary { background: var(--sidebar); }
    .lista-avaliacoes .tecnico, .lista-avaliacoes .card-note { margin: 0 16px 14px; }
    .lista-avaliacoes details[open] > .tecnico { border-top: none; }

    /* ---------- Diário ---------- */
    .nome-dia { font-family: var(--serif); font-size: 20px; font-weight: 600; color: var(--heading); }
    .st-key-diario_pac_dia_anterior button, .st-key-diario_pac_dia_seguinte button,
    .st-key-diario_med_dia_anterior button, .st-key-diario_med_dia_seguinte button { min-height: 40px; padding: 0 10px; }
    .st-key-card_registrar [data-testid="stButtonGroup"] { flex-wrap: wrap; gap: 6px; }
    .st-key-card_registrar [data-testid="stForm"] { border: none !important; padding: 0 !important; }
    .st-key-painel_registros { border-left: 1px solid var(--border); padding-left: 24px; }
    .st-key-painel_registros [data-testid="stVerticalBlock"] { gap: 4px !important; }
    .grupo-registros {
        display: flex; justify-content: space-between; align-items: baseline; gap: 8px; flex-wrap: wrap;
        padding: 14px 0 4px; border-bottom: 1px solid var(--border-strong); margin-bottom: 2px;
    }
    .grupo-registros b { color: var(--heading); font-size: 14px; font-weight: 600; }
    .grupo-registros span { font-size: 12px; color: var(--subtle); }
    .registro { display: flex; gap: 10px; align-items: baseline; padding: 6px 0; }
    .registro .hora { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; width: 38px; flex: none; }
    .registro .texto { font-size: 13.5px; line-height: 19px; color: var(--text); }
    .porcao { display: flex; gap: 6px; align-items: baseline; flex-wrap: wrap; font-size: 13px; color: var(--subtle);
              background: var(--sidebar); border-radius: 4px; padding: 10px 12px; }
    .porcao b { font-family: var(--serif); font-size: 18px; color: var(--heading); font-weight: 600; margin-left: 6px; }
    .porcao b:first-child { margin-left: 0; margin-right: 8px; }
    .porcao span { flex-basis: 100%; font-size: 12px; color: var(--muted); }
    .meta-semana { display: flex; flex-direction: column; gap: 8px; max-width: 420px; }
    .meta-semana > div:first-child { display: flex; align-items: baseline; gap: 8px; }
    .meta-semana b { font-family: var(--serif); font-size: 34px; line-height: 38px; font-weight: 600; color: var(--heading); }
    .meta-semana span { font-size: 13px; color: var(--subtle); }
    .meta-semana .progresso { height: 8px; border-radius: 4px; }

    /* Página "Sobre os modelos" */
    .passos { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 0; border-top: 2px solid var(--ink); }
    .passo { padding: 16px 20px 4px 0; display: flex; gap: 14px; align-items: flex-start; }
    .passo + .passo { border-left: 1px solid var(--border); padding-left: 20px; }
    .passo .numero { font-family: var(--serif); font-size: 30px; line-height: 32px; font-weight: 600; color: var(--accent); }
    .passo b { display: block; color: var(--heading); font-size: 15px; margin-bottom: 2px; }
    .passo div { font-size: 14px; line-height: 21px; color: var(--text); }
    .pros-contras { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    .pros-contras ul { margin: 4px 0 0; padding-left: 18px; }
    .pros-contras li { font-size: 14px !important; color: var(--text); }
</style>
""", unsafe_allow_html=True)

# Carregados uma vez por processo; o cálculo fica em modelos.py (sem Streamlit, usado também por dados_demo.py)
carregar_modelo = st.cache_resource(modelos.carregar_modelo)
prever_probabilidade = modelos.prever_probabilidade


# ============================================================================
# COMPONENTES VISUAIS (HTML com as classes do CSS acima)
# ============================================================================

# Círculo azul: símbolo mundial da diabetes (International Diabetes Federation)
# Símbolo do NeuroVita: quadrado arredondado verde-petróleo com uma linha de pulso
ICONE_LOGO = ('<svg width="{t}" height="{t}" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
              '<rect width="32" height="32" rx="9" fill="#0F766E"></rect>'
              '<path d="M6 17h5l2.5-6 4 11 2.5-5H26" stroke="#FFFFFF" stroke-width="2.6" '
              'stroke-linecap="round" stroke-linejoin="round"></path></svg>')

# Ícone redondo ao lado de cada fator, para o estado ser entendido sem ler a etiqueta
SIMBOLO_ESTADO = {"success": "✓", "warning": "!", "danger": "!", "info": "i", "neutral": "–"}


def cabecalho(titulo, subtitulo="", eyebrow=""):
    partes = [f'<span class="eyebrow">{eyebrow}</span>' if eyebrow else "",
              f'<span class="title">{titulo}</span>',
              f'<span class="subtitle">{subtitulo}</span>' if subtitulo else ""]
    st.markdown(f'<div class="page-header">{"".join(partes)}</div>', unsafe_allow_html=True)


def lozenge(texto, tipo="neutral"):
    return f'<span class="lozenge {tipo}">{texto}</span>'


def data_local(valor):
    """Timestamp do banco (UTC) no horário de Brasília"""
    momento = datetime.fromisoformat(valor.replace('Z', '+00:00'))
    return momento.astimezone(ZoneInfo("America/Sao_Paulo")) if momento.tzinfo else momento


def num(valor, casas=1):
    return f"{valor:.{casas}f}".replace(".", ",")


def formatar_pct(valor):
    return f"{num(valor * 100)}%"


def faixa_imc(imc):
    """(rótulo, tipo do lozenge) pelas faixas da OMS"""
    if imc <= 0:
        return "Não informado", "neutral"
    if imc < 18.5:
        return "Abaixo do peso", "warning"
    if imc < 25:
        return "Normal", "success"
    if imc < 30:
        return "Sobrepeso", "warning"
    return "Obesidade", "danger"


FRASE_IMC = {
    "Abaixo do peso": "Seu peso está abaixo do recomendado para sua altura.",
    "Normal": "Seu peso está adequado para sua altura.",
    "Sobrepeso": "Seu peso está um pouco acima do recomendado para sua altura.",
    "Obesidade": "Seu peso está bem acima do recomendado e aumenta o risco de diabetes.",
}


def escala(valor, faixas, minimo, maximo, marcas, ponteiro="", sufixo=""):
    """Régua colorida com um marcador na posição do valor.
    faixas: [(fim da faixa, cor)]; marcas: valores escritos embaixo da régua;
    ponteiro: texto de uma etiqueta acima do marcador (régua grande, usada no painel)."""
    def pos(v):
        return (min(max(v, minimo), maximo) - minimo) / (maximo - minimo) * 100
    inicio, segmentos = minimo, ""
    for fim, cor in faixas:
        segmentos += f'<div style="left: {pos(inicio):.1f}%; width: {pos(fim) - pos(inicio):.1f}%; background: {cor}"></div>'
        inicio = fim
    rotulos = "".join(f'<span style="left: {pos(m):.1f}%">{num(m, 1 if m % 1 else 0)}{sufixo}</span>' for m in marcas)
    etiqueta = (f'<div class="ponteiro" style="left: {pos(valor):.1f}%"><span>{ponteiro}</span><i></i></div>'
                if ponteiro else "")
    return (f'<div class="escala{" grande" if ponteiro else ""}"><div class="faixas">{segmentos}</div>{etiqueta}'
            f'<div class="marcador" style="left: {pos(valor):.1f}%"></div></div>'
            + (f'<div class="escala-rotulos">{rotulos}</div>' if marcas else ''))


def escala_imc(imc):
    return escala(imc, [(18.5, "var(--warning)"), (25, "var(--success)"), (30, "var(--warning)"), (40, "var(--danger)")],
                  15, 40, [18.5, 25, 30])


def escala_risco(probabilidade, threshold, ponteiro=""):
    """Verde até o limite em que o modelo passa a indicar risco elevado, vermelho depois"""
    return escala(probabilidade * 100, [(threshold * 100, "var(--risco-baixo)"), (100, "var(--risco-alto)")], 0, 100, [],
                  ponteiro=ponteiro)


def legenda_risco(threshold):
    return (f'<div class="escala-legenda"><span><i style="background: var(--risco-baixo)"></i>Risco baixo</span>'
            f'<span>risco elevado a partir de {threshold * 100:.0f}%</span>'
            f'<span><i style="background: var(--risco-alto)"></i>Risco elevado</span></div>')


def cartao_resultado(probabilidade, threshold, predicao, significado, titulo="Seu resultado"):
    etiqueta = lozenge("Risco elevado", "danger") if predicao else lozenge("Risco baixo", "success")
    st.markdown(f"""<div class="card">
<div class="card-row"><span class="card-title">{titulo}</span>{etiqueta}</div>
<span class="risco-prob">{formatar_pct(probabilidade)}</span>
<span class="card-note">de probabilidade estimada pelo modelo</span>
{escala_risco(probabilidade, threshold)}
{legenda_risco(threshold)}
<div class="significado"><b>O que isso significa?</b> {significado}</div>
</div>""", unsafe_allow_html=True)


def lista_recomendacoes(recomendacoes):
    """Recomendações escritas com **negrito** no início, uma por linha"""
    itens = "".join(f'<div class="rec"><span class="ponto"></span><div>{re.sub(r"[*][*](.+?)[*][*]", r"<b>\1</b>", r)}</div></div>'
                    for r in recomendacoes)
    st.markdown(f'<div class="recs">{itens}</div>', unsafe_allow_html=True)


def lista_fatores(fatores, titulo="Valores comparados ao normal"):
    """fatores: lista de (nome, explicação, rótulo do lozenge, tipo do lozenge)"""
    linhas = "".join(
        f'<div class="fator"><span class="estado {tipo}">{SIMBOLO_ESTADO[tipo]}</span>'
        f'<div style="flex: 1"><div class="nome">{nome}</div><div class="detalhe">{detalhe}</div></div>'
        f'{lozenge(rotulo, tipo)}</div>'
        for nome, detalhe, rotulo, tipo in fatores
    )
    st.markdown(f'<div class="card"><span class="card-title">{titulo}</span>'
                f'<div class="fatores">{linhas}</div></div>', unsafe_allow_html=True)


# Visão técnica, mostrada só para contas de médico
NOMES_VARIAVEIS = {
    'Pregnancies': 'Gestações', 'Glucose': 'Glicemia TOTG 2h (mg/dL)', 'BloodPressure': 'Pressão diastólica (mm Hg)',
    'SkinThickness': 'Dobra cutânea do tríceps (mm)', 'Insulin': 'Insulina sérica (µU/ml)', 'BMI': 'IMC (kg/m²)',
    'DiabetesPedigreeFunction': 'Função pedigree', 'Age': 'Idade', 'HighBP': 'Hipertensão (0/1)',
    'HighChol': 'Colesterol alto (0/1)', 'Smoker': 'Fumante, 100+ cigarros (0/1)',
    'PhysActivity': 'Atividade física 30 dias (0/1)', 'GenHlth': 'Saúde autoavaliada (1 = excelente, 5 = ruim)',
    'Sex': 'Sexo (1 = masculino)',
}
MODELOS_DESCRICAO = {
    'modelo_clinico': ("Random Forest", "Pima Indians Diabetes (768 mulheres, 268 com diabetes)",
                       "validação cruzada aninhada 5 × 3"),
    'modelo_comportamental': ("XGBoost", "BRFSS 2015, versão Kaggle (253.680 entrevistas; pré-diabetes e diabetes agrupados)",
                              "conjunto de teste separado (20%)"),
}


def metricas_modelo(meta):
    """(AUC, F1, precisão, recall, Brier) dos dois formatos de meta"""
    if 'metricas_cv_aninhada' in meta:
        m = meta['metricas_cv_aninhada']
        return m['auc_media'], m['f1_media'], m['precisao_media'], m['recall_media'], m['brier_media']
    m = meta['metricas']
    return m['roc_auc'], m['f1_score'], m['precision'], m['recall'], m['brier']


def detalhes_tecnicos(nome_modelo, meta, probabilidade, entrada, extra=None):
    """Card técnico: modelo, validação, limiar e o vetor de entrada como o modelo o recebeu"""
    algoritmo, base, validacao = MODELOS_DESCRICAO[nome_modelo]
    auc, f1, precisao, recall, brier = metricas_modelo(meta)
    threshold = meta['threshold']
    linhas = ""
    for i, f in enumerate(meta['features']):
        valor = entrada[f]
        usado = valor
        observacao = ""
        if f in meta.get('zero_e_ausente', []) and valor == 0:
            usado = meta['imputer_medianas'][i]
            observacao = "não medido: mediana do treino"
        if f == 'Age' and nome_modelo == 'modelo_comportamental':
            observacao = "faixa de 5 anos do BRFSS (1 = 18-24, 13 = 80+)"
        linhas += (f"<tr><td>{NOMES_VARIAVEIS.get(f, f)}</td><td><code>{f}</code></td>"
                   f"<td>{extra.get(f, valor) if extra else valor}</td><td>{usado}</td>"
                   f"<td style='color: var(--muted)'>{observacao}</td></tr>")
    st.markdown(f"""<div class="card">
<div class="card-row"><span class="card-title">Detalhes técnicos</span>{lozenge("Visão do médico", "info")}</div>
<div class="tecnico">
<div><span>Modelo</span><b>{algoritmo}</b></div>
<div><span>Probabilidade</span><b>{probabilidade:.3f}</b></div>
<div><span>Limiar de decisão</span><b>{threshold:.2f}</b></div>
<div><span>Distância ao limiar</span><b>{probabilidade - threshold:+.3f}</b></div>
<div><span>AUC</span><b>{num(auc, 3)}</b></div>
<div><span>F1</span><b>{num(f1, 3)}</b></div>
<div><span>Precisão / recall</span><b>{num(precisao * 100, 0)}% / {num(recall * 100, 0)}%</b></div>
<div><span>Brier</span><b>{num(brier, 3)}</b></div>
</div>
<div class="card-note">Base de treino: {base}. Métricas em {validacao}. O limiar foi escolhido para maximizar o F1
(sem usar os dados de avaliação); a probabilidade não é calibrada como risco absoluto.</div>
<div class="tabela-card"><table class="tabela">
<thead><tr><th>Variável</th><th>Nome no modelo</th><th>Informado</th><th>Usado</th><th></th></tr></thead>
<tbody>{linhas}</tbody></table></div>
</div>""", unsafe_allow_html=True)


NOME_AVALIACAO = {'clinico': "Exames laboratoriais", 'comportamental': "Questionário rápido"}
PILULA_AVALIACAO = {'clinico': ("Exames", "info"), 'comportamental': ("Questionário", "neutral")}


def comparativo_evolucao(predicoes):
    """Primeira x última avaliação do mesmo modelo da mais recente (os dois modelos têm escalas diferentes).
    Devolve (html do comparativo, estatísticas ou None, tipo do modelo)."""
    tipo = max(predicoes, key=lambda p: p['created_at'])['tipo_modelo']
    stats = calcular_estatisticas_evolucao([p for p in predicoes if p['tipo_modelo'] == tipo])
    if not stats:
        return "", None, tipo
    classe, seta = ("", "") if stats['estavel'] else (("melhorou", " ↓") if stats['melhorou'] else ("piorou", " ↑"))
    comparativo = (f'<div class="comparativo"><div><small>Primeira</small><b>{num(stats["primeira_prob"])}%</b></div>'
                   f'<span class="divisor"></span>'
                   f'<div><small>Atual</small><b class="{classe}">{num(stats["ultima_prob"])}%{seta}</b></div></div>')
    return comparativo, stats, tipo


# Respostas guardadas em dados_input, na ordem e com os nomes da tela
RESPOSTAS = {
    'comportamental': [('age', 'Idade', ' anos'), ('sex', 'Sexo', ''), ('bmi', 'IMC', ''),
                       ('high_bp', 'Pressão alta', ''), ('high_chol', 'Colesterol alto', ''),
                       ('phys_activity', 'Atividade física (30 dias)', ''), ('smoker', '100 cigarros na vida', ''),
                       ('gen_health', 'Saúde autoavaliada', '')],
    'clinico': [('age', 'Idade', ' anos'), ('sex', 'Sexo', ''), ('bmi', 'IMC', ''),
                ('glucose', 'Glicemia TOTG 2h', ' mg/dL'), ('insulin', 'Insulina', ' µU/ml'),
                ('blood_pressure', 'Pressão diastólica', ' mm Hg'), ('skin_thickness', 'Dobra cutânea', ' mm'),
                ('pregnancies', 'Gestações', ''), ('pedigree', 'Função pedigree', '')],
}
# Exames em que 0 significa "não informado"
OPCIONAIS_ZERO = {'insulin', 'blood_pressure', 'skin_thickness'}


def lista_avaliacoes(predicoes):
    """Uma linha por avaliação (data, tipo, probabilidade, resultado) que abre as respostas usadas"""
    linhas = ""
    for p in predicoes:
        dados = p.get('dados_input') or {}
        if isinstance(dados, str):
            try:
                dados = json.loads(dados)
            except ValueError:
                dados = {}
        celulas = ""
        for chave, rotulo, unidade in RESPOSTAS.get(p['tipo_modelo'], []):
            if chave not in dados:
                continue
            valor = dados[chave]
            if chave in OPCIONAIS_ZERO and not valor:
                texto = "Não informado"
            elif isinstance(valor, float):
                texto = num(valor, 2 if chave == 'pedigree' else 1) + unidade
            else:
                texto = f"{valor}{unidade}"
            celulas += f'<div><span>{rotulo}</span><b>{html.escape(texto)}</b></div>'
        respostas = (f'<div class="tecnico">{celulas}</div>' if celulas else
                     '<div class="card-note">As respostas desta avaliação não foram guardadas.</div>')
        etiqueta = lozenge('Risco elevado', 'danger') if p['resultado'] == 1 else lozenge('Risco baixo', 'success')
        linhas += (f'<details class="avaliacao"><summary>'
                   f'<span class="data">{data_local(p["created_at"]):%d/%m/%Y}'
                   f'<small>{PILULA_AVALIACAO.get(p["tipo_modelo"], (p["tipo_modelo"],))[0]} · '
                   f'{data_local(p["created_at"]):%H:%M}</small></span>'
                   f'<span class="prob">{formatar_pct(p["probabilidade"])}</span>{etiqueta}'
                   f'<span class="seta"></span></summary>{respostas}</details>')
    st.markdown(f'<div class="tabela-card lista-avaliacoes">{linhas}</div>', unsafe_allow_html=True)


def secao_evolucao(predicoes, nota):
    """Título com o comparativo primeira x atual e o gráfico da evolução; devolve (estatísticas, tipo do modelo)"""
    comparativo, stats, tipo = comparativo_evolucao(predicoes)
    st.markdown(f'<div class="secao-topo"><div><div class="titulo">Evolução do risco</div>'
                f'<div class="nota">{nota}</div></div>{comparativo}</div>', unsafe_allow_html=True)
    grafico = grafico_evolucao(predicoes, altura=300)
    if grafico is not None:
        st.altair_chart(grafico, width="stretch")
    else:
        st.markdown('<div class="card-text" style="color: var(--subtle); padding-top: 12px">Faça mais uma '
                    'avaliação para ver a evolução do seu risco num gráfico.</div>', unsafe_allow_html=True)
    return stats, tipo


def titulo_lista(titulo, nota):
    st.markdown(f'<div class="secao-topo"><div><div class="titulo">{titulo}</div>'
                f'<div class="nota">{nota}</div></div></div>', unsafe_allow_html=True)


def ir_para(pagina_destino):
    st.session_state.pagina = pagina_destino


def voltar_para_avaliacoes():
    st.button("Avaliações", key="voltar_avaliacoes", type="tertiary", icon=":material/arrow_back:",
              on_click=ir_para, args=("Histórico & Estatísticas",))


def abrir_compartilhamento():
    """Atalho do card de perfil: abre o perfil já na aba de compartilhamento com o médico"""
    st.session_state.pagina = "Meu Perfil"
    st.session_state.aba_perfil = "Médicos com acesso"


# Inicializar session_state
if 'resultado_mostrado' not in st.session_state:
    st.session_state.resultado_mostrado = False

if 'session_id' not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# Dados do perfil
if 'perfil_nome' not in st.session_state:
    st.session_state.perfil_nome = ""
if 'perfil_idade' not in st.session_state:
    st.session_state.perfil_idade = 30
if 'perfil_sexo' not in st.session_state:
    st.session_state.perfil_sexo = "Masculino"
if 'perfil_altura' not in st.session_state:
    st.session_state.perfil_altura = 170.0
if 'perfil_peso' not in st.session_state:
    st.session_state.perfil_peso = 70.0
if 'perfil_imc' not in st.session_state:
    st.session_state.perfil_imc = 0.0
if 'perfil_alergias' not in st.session_state:
    st.session_state.perfil_alergias = ""
if 'perfil_hist_familiar' not in st.session_state:
    st.session_state.perfil_hist_familiar = "Não"
if 'perfil_medicacoes' not in st.session_state:
    st.session_state.perfil_medicacoes = ""
if 'perfil_preenchido' not in st.session_state:
    st.session_state.perfil_preenchido = False
if 'perfil_tipo_conta' not in st.session_state:
    st.session_state.perfil_tipo_conta = "paciente"
if 'perfil_crm' not in st.session_state:
    st.session_state.perfil_crm = ""
if 'perfil_crm_uf' not in st.session_state:
    st.session_state.perfil_crm_uf = ""

# ============================================================================
# VERIFICAÇÃO DE AUTENTICAÇÃO
# ============================================================================

auth.restaurar_sessao()
auth.sincronizar_cookie()

if not auth.is_logged_in():
    # Container centralizado melhorado
    # ~430px de largura dentro do block-container de 1150px
    col_painel, col_espaco, col2 = st.columns([1.15, 0.12, 1], vertical_alignment="center")

    with col_painel:
        st.markdown(f"""<div class="login-painel">
<div><div class="marca-topo">{ICONE_LOGO.format(t=30)}<span>NeuroVita</span></div>
<h1>Descubra seu risco de diabetes tipo 2 antes do exame.</h1>
<div class="lead">Responda perguntas sobre seus hábitos ou informe seus exames. Modelos de Machine Learning
estimam o risco e explicam o que mais pesou, em linguagem simples.</div></div>
<div class="login-numeros">
<div><b>253 mil</b><span>entrevistas do BRFSS usadas no treino</span></div>
<div><b>0,82</b><span>AUC do modelo de hábitos</span></div>
<div><b>Brasil</b><span>validado com dados do VIGITEL 2023</span></div>
</div></div>""", unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="login-marca">
                <span class="title">Acesse o NeuroVita</span>
            </div>
        """, unsafe_allow_html=True)

        if st.session_state.pop('conta_excluida', False):
            st.success("Sua conta e todos os seus dados foram excluídos.")

        # Tabs de Login/Cadastro
        tab1, tab2 = st.tabs(["Entrar", "Criar conta"])

        with tab1:
            with st.form("login_form"):
                st.text_input("Email", key="email_login", placeholder="seu@email.com")
                st.text_input("Senha", type="password", key="senha_login", placeholder="Sua senha")

                submit_login = st.form_submit_button("Entrar", width="stretch", type="primary")

                if submit_login:
                    email_login = st.session_state.email_login
                    senha_login = st.session_state.senha_login

                    if not email_login or not senha_login:
                        st.error("Por favor, preencha email e senha")
                    else:
                        with st.spinner("Fazendo login..."):
                            sucesso, mensagem = auth.login(email_login, senha_login)
                            if sucesso:
                                st.success(mensagem)
                                auth.carregar_perfil()
                                st.rerun()
                            else:
                                st.error(mensagem)

            # Só aparece com o SMTP configurado no Supabase; sem ele o email com o código não chega
            if os.getenv("RECUPERACAO_SENHA_ATIVA") == "1":
                with st.expander("Esqueci minha senha"):
                    if 'reset_email' not in st.session_state:
                        with st.form("reset_solicitar_form"):
                            st.text_input("Email da conta", key="reset_email_input", placeholder="seu@email.com")
                            enviar_codigo = st.form_submit_button("Enviar código", width="stretch", type="primary")

                            if enviar_codigo:
                                email_reset = st.session_state.reset_email_input.strip()
                                if not email_reset:
                                    st.error("Informe o email da conta")
                                else:
                                    with st.spinner("Enviando código..."):
                                        sucesso, mensagem = auth.solicitar_reset_senha(email_reset)
                                    if sucesso:
                                        st.session_state.reset_email = email_reset
                                        st.rerun()
                                    else:
                                        st.error(mensagem)
                    else:
                        st.info(f"Se {st.session_state.reset_email} estiver cadastrado, você receberá um código por email.")
                        with st.form("reset_confirmar_form"):
                            st.text_input("Código recebido", key="reset_codigo", max_chars=10, placeholder="Código do email")
                            st.text_input("Nova senha", type="password", key="reset_nova_senha", placeholder=f"Mínimo {SENHA_MINIMA} caracteres")
                            st.text_input("Confirmar nova senha", type="password", key="reset_confirma_senha", placeholder="Repita a senha")
                            redefinir = st.form_submit_button("Redefinir senha", width="stretch", type="primary")

                            if redefinir:
                                codigo = st.session_state.reset_codigo.strip()
                                nova_senha = st.session_state.reset_nova_senha
                                if not codigo or not nova_senha:
                                    st.error("Preencha o código e a nova senha")
                                elif nova_senha != st.session_state.reset_confirma_senha:
                                    st.error("As senhas não coincidem")
                                elif len(nova_senha) < SENHA_MINIMA:
                                    st.error(f"Senha deve ter no mínimo {SENHA_MINIMA} caracteres")
                                else:
                                    with st.spinner("Redefinindo senha..."):
                                        sucesso, mensagem = auth.redefinir_senha(st.session_state.reset_email, codigo, nova_senha)
                                    if sucesso:
                                        del st.session_state.reset_email
                                        auth.carregar_perfil()
                                        st.rerun()
                                    else:
                                        st.error(mensagem)

                        if st.button("Usar outro email / reenviar código", width="stretch"):
                            del st.session_state.reset_email
                            st.rerun()

        with tab2:
            with st.expander("Ler Termo de Consentimento e Política de Privacidade"):
                st.markdown(TERMO_PRIVACIDADE)

            if 'cadastro_msg' in st.session_state:
                st.success(st.session_state.pop('cadastro_msg'))

            st.markdown("#### Crie sua conta gratuitamente")
            # Fora do form para os campos de CRM aparecerem assim que "Médico" for escolhido
            tipo_conta_cadastro = st.radio("Tipo de conta", ["Paciente", "Médico"], horizontal=True,
                                           key="tipo_conta_cadastro")

            with st.form("signup_form"):
                st.text_input("Nome Completo", key="nome_cadastro", placeholder="Seu nome completo")
                st.text_input("Email", key="email_cadastro", placeholder="seu@email.com")

                if tipo_conta_cadastro == "Médico":
                    col_crm, col_uf = st.columns([2, 1])
                    col_crm.text_input("CRM", key="crm_cadastro", max_chars=10, placeholder="Somente números")
                    col_uf.selectbox("UF", UFS, key="crm_uf_cadastro", index=UFS.index("SP"))

                col_s1, col_s2 = st.columns(2)
                with col_s1:
                    st.text_input("Senha", type="password", key="senha_cadastro",
                                help=f"Mínimo {SENHA_MINIMA} caracteres", placeholder="Sua senha")
                with col_s2:
                    st.text_input("Confirmar Senha", type="password", key="senha_confirma",
                                placeholder="Repita a senha")

                st.checkbox(
                    "Li e aceito o Termo de Consentimento e a Política de Privacidade, "
                    "incluindo o tratamento dos meus dados de saúde",
                    key="aceite_termo_cadastro",
                )

                submit_cadastro = st.form_submit_button("Criar conta", width="stretch", type="primary")

                if submit_cadastro:
                    nome_cadastro = st.session_state.nome_cadastro
                    email_cadastro = st.session_state.email_cadastro
                    senha_cadastro = st.session_state.senha_cadastro
                    senha_confirma = st.session_state.senha_confirma

                    e_medico = tipo_conta_cadastro == "Médico"
                    crm_cadastro = st.session_state.get('crm_cadastro', '').strip() if e_medico else ''

                    if not email_cadastro or not senha_cadastro or not nome_cadastro:
                        st.error("Por favor, preencha todos os campos")
                    elif e_medico and not crm_cadastro.isdigit():
                        st.error("Informe o número do CRM (somente números)")
                    elif not st.session_state.aceite_termo_cadastro:
                        st.error("Para criar a conta, é preciso aceitar o Termo de Consentimento")
                    elif senha_cadastro != senha_confirma:
                        st.error("As senhas não coincidem")
                    elif len(senha_cadastro) < SENHA_MINIMA:
                        st.error(f"Senha deve ter no mínimo {SENHA_MINIMA} caracteres")
                    else:
                        with st.spinner("Criando conta..."):
                            sucesso, mensagem = auth.signup(
                                email_cadastro, senha_cadastro, nome_cadastro,
                                tipo_conta='medico' if e_medico else 'paciente',
                                crm=crm_cadastro,
                                crm_uf=st.session_state.get('crm_uf_cadastro', '') if e_medico else '',
                            )
                        if sucesso:
                            # Com confirmação de email não há login ainda: a mensagem precisa
                            # sobreviver ao rerun para a pessoa saber que deve abrir o email
                            if not auth.is_logged_in():
                                st.session_state.cadastro_msg = mensagem
                            st.rerun()
                        else:
                            st.error(mensagem)


        # Footer
        st.markdown('<div class="auth-footer">David Reis · 2026 · Uso educacional, não substitui consulta médica.</div>',
                    unsafe_allow_html=True)

    st.stop()

# ============================================================================
# CONSENTIMENTO (contas criadas antes do termo, ou termo atualizado)
# ============================================================================

def secao_excluir_conta():
    """Exclusão da conta e de todos os dados (LGPD art. 18, VI)"""
    with st.expander("Excluir minha conta"):
        st.warning("Isto apaga **definitivamente** sua conta, seu perfil e todas as suas avaliações. "
                   "Não é possível desfazer.")
        confirmacao = st.text_input("Para confirmar, digite EXCLUIR", key="confirma_exclusao")
        if st.button("Excluir minha conta e meus dados", type="primary", width="stretch",
                     disabled=confirmacao.strip().upper() != "EXCLUIR"):
            with st.spinner("Excluindo..."):
                sucesso, mensagem = auth.excluir_conta()
            if sucesso:
                st.session_state.conta_excluida = True
                st.rerun()
            else:
                st.error(mensagem)

if not auth.consentimento_em_dia():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        cabecalho("Privacidade dos seus dados")
        st.info("Para continuar usando o sistema, leia e aceite o termo abaixo.")
        with st.container(height=400):
            st.markdown(TERMO_PRIVACIDADE)

        aceite = st.checkbox(
            "Li e aceito o Termo de Consentimento e a Política de Privacidade, "
            "incluindo o tratamento dos meus dados de saúde"
        )
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Continuar", type="primary", width="stretch", disabled=not aceite):
                sucesso, mensagem = auth.registrar_consentimento()
                if sucesso:
                    st.rerun()
                else:
                    st.error(mensagem)
        with col_b:
            if st.button("Não aceito (sair)", width="stretch"):
                auth.logout()
                st.rerun()
        st.markdown("---")
        secao_excluir_conta()
    st.stop()

# ============================================================================
# USUÁRIO LOGADO - MENU LATERAL
# ============================================================================

e_medico = st.session_state.perfil_tipo_conta == "medico"

# (chave da página, rótulo no menu, ícone)
# O médico acompanha pacientes: não tem diário nem histórico próprio, e usa as avaliações como
# calculadoras na consulta, sem salvar o resultado
MENU = [
    ("Principal", [
        ("Início", "Painel", ":material/dashboard:"),
        ("Meus Pacientes", "Meus pacientes", ":material/groups:"),
    ]),
    ("Ferramentas", [
        ("Modelo Clínico", "Calculadora com exames", ":material/biotech:"),
        ("Modelo Comportamental", "Questionário de triagem", ":material/assignment:"),
    ]),
    ("Sobre", [
        ("Comparação", "Sobre os modelos", ":material/info:"),
    ]),
] if e_medico else [
    ("Principal", [
        ("Início", "Início", ":material/home:"),
        ("Meu Diário", "Meu diário", ":material/menu_book:"),
        ("Histórico & Estatísticas", "Avaliações", ":material/monitoring:"),
    ]),
    ("Sobre", [
        ("Comparação", "Sobre os modelos", ":material/info:"),
    ]),
]
# Para o paciente, os dois formulários ficam dentro de "Avaliações" (o item do menu fica marcado neles)
PAGINAS = {chave for _, itens in MENU for chave, _, _ in itens} | {"Meu Perfil", "Modelo Comportamental", "Modelo Clínico"}
ITEM_MENU_ATIVO = {"Modelo Comportamental": "Histórico & Estatísticas",
                   "Modelo Clínico": "Histórico & Estatísticas"} if not e_medico else {}
if st.session_state.get('pagina') not in PAGINAS:
    st.session_state.pagina = "Início"
pagina = st.session_state.pagina
item_ativo = ITEM_MENU_ATIVO.get(pagina, pagina)

nome_exibir = st.session_state.perfil_nome or auth.get_user_email().split('@')[0]
# Iniciais e saudação ignoram o título ("Dr.", "Dra.") e observações entre parênteses
partes_nome = re.sub(r"\s*\(.*?\)", "", nome_exibir).split() or [nome_exibir]
titulo_nome = partes_nome[0] if partes_nome[0].lower().rstrip('.') in ("dr", "dra") and len(partes_nome) > 1 else ""
partes_sem_titulo = partes_nome[1:] if titulo_nome else partes_nome
iniciais = (partes_sem_titulo[0][0] + (partes_sem_titulo[-1][0] if len(partes_sem_titulo) > 1 else "")).upper()
nome_saudacao = f"{titulo_nome} {partes_sem_titulo[0]}".strip()

with st.sidebar:
    st.markdown(f"""
        <div class="marca">
            <div class="nome" style="display:flex;align-items:center;gap:8px">{ICONE_LOGO.format(t=26)}NeuroVita</div>
            <div class="desc">Risco de diabetes tipo 2</div>
        </div>
    """, unsafe_allow_html=True)

    for grupo, itens in MENU:
        st.markdown(f'<div class="grupo-menu">{grupo}</div>', unsafe_allow_html=True)
        for chave, rotulo, icone in itens:
            st.button(rotulo, icon=icone, key=f"nav_{chave}", width="stretch",
                      type="primary" if item_ativo == chave else "tertiary",
                      on_click=ir_para, args=(chave,))

    # Perfil fica separado da navegação, num card próprio
    st.markdown('<div style="height: 20px"></div>', unsafe_allow_html=True)
    with st.container(border=True, key="card_perfil"):
        if e_medico:
            tipo_conta_txt = "Médico"
            if st.session_state.perfil_crm:
                tipo_conta_txt += f" · CRM {st.session_state.perfil_crm}/{st.session_state.perfil_crm_uf}"
        else:
            tipo_conta_txt = "Paciente"

        if st.session_state.perfil_preenchido and not e_medico:
            imc_txt, imc_tipo = faixa_imc(st.session_state.perfil_imc)
            imc_perfil = st.session_state.perfil_imc
            resumo = (f"{st.session_state.perfil_idade} anos · {st.session_state.perfil_sexo}<br>"
                      f"{num(st.session_state.perfil_altura / 100, 2)} m · {num(st.session_state.perfil_peso)} kg")
            familia = ("Tem diabetes na família" if st.session_state.perfil_hist_familiar == "Sim"
                       else "Sem diabetes na família")
            # Numa linha só: com indentação o markdown trataria o HTML como bloco de código
            dados_html = (f'<div class="perfil-resumo">{resumo}</div>'
                          f'<div class="perfil-imc"><div class="card-row"><span class="rotulo">IMC</span>'
                          f'<span class="valor">{num(imc_perfil)} {lozenge(imc_txt, imc_tipo)}</span></div>'
                          f'{escala_imc(imc_perfil)}'
                          f'<div class="perfil-frase">{FRASE_IMC.get(imc_txt, "")}</div></div>'
                          f'<div class="perfil-resumo">{familia}</div>')
        elif e_medico:
            dados_html = ""
        else:
            dados_html = '<div class="perfil-tipo">Complete seu perfil: os dados preenchem as avaliações.</div>'

        st.markdown(f"""
            <div class="perfil-card">
                <div class="perfil-topo">
                    <div class="avatar">{html.escape(iniciais)}</div>
                    <div><div class="perfil-nome">{html.escape(nome_exibir)}</div><div class="perfil-tipo">{tipo_conta_txt}</div></div>
                </div>
                {dados_html}
            </div>
        """, unsafe_allow_html=True)

        if not e_medico:
            st.button("Compartilhar com médico", key="perfil_compartilhar", icon=":material/share:",
                      width="stretch", type="tertiary", on_click=abrir_compartilhamento)
        st.button("Editar perfil", key="perfil_editar", icon=":material/edit:", width="stretch",
                  type="primary" if pagina == "Meu Perfil" else "secondary",
                  on_click=ir_para, args=("Meu Perfil",))
        if st.button("Sair", key="perfil_sair", icon=":material/logout:", width="stretch"):
            auth.logout()
            st.rerun()

    st.markdown('<div class="aviso-rodape">Uso educacional. Não substitui consulta médica.</div>',
                unsafe_allow_html=True)

# Ao trocar de página, o Streamlit mantém os elementos da anterior na tela (marcados com
# data-stale) até a nova terminar de carregar. Só nessas execuções esses elementos são escondidos;
# nas demais (cliques dentro da mesma página) o espaço recebe um texto vazio, que substitui o estilo
# logo no começo da execução e evita que a tela pisque.
estilo_troca = st.empty()
if st.session_state.get('pagina_desenhada') != pagina:
    estilo_troca.markdown("""<style>
        [data-testid="stMain"] [data-stale="true"],
        [data-testid="stMain"] [data-testid="stLayoutWrapper"]:has([data-stale="true"]):not(:has([data-stale="false"])) {
            display: none !important;
        }
    </style>""", unsafe_allow_html=True)
    st.session_state.pagina_desenhada = pagina
else:
    estilo_troca.markdown("")

# ============================================================================
# PÁGINAS DAS AVALIAÇÕES
# Para o paciente, os campos começam com os dados do perfil e o resultado vai para o histórico.
# Para o médico são calculadoras de consulta: campos neutros, nada é salvo e os textos falam
# do paciente na terceira pessoa.
# ============================================================================

usar_perfil = not e_medico
idade_inicial = int(st.session_state.perfil_idade) if usar_perfil and st.session_state.perfil_idade >= 18 else 30
imc_inicial = st.session_state.perfil_imc if usar_perfil and st.session_state.perfil_imc > 0 else 25.0
sexo_inicial = 0 if not usar_perfil or st.session_state.perfil_sexo == "Masculino" else 1
hist_familiar_avaliado = st.session_state.perfil_hist_familiar if usar_perfil else "Não"
quem = "o paciente" if e_medico else "você"

# ============================================================================
# PÁGINA INÍCIO
# ============================================================================

if pagina == "Início" and e_medico:
    medico.painel_medico(auth.get_user_id(), nome_saudacao)

elif pagina == "Início":
    try:
        predicoes_recentes = supabase_db.obter_ultimas_predicoes(limite=50, user_id=auth.get_user_id())
    except Exception:
        predicoes_recentes = []

    col_titulo, col_acoes = st.columns([3, 2], vertical_alignment="bottom")
    with col_titulo:
        cabecalho(f"Olá, {html.escape(nome_saudacao)}",
                  "Acompanhe seu risco de diabetes tipo 2 e sua rotina.", eyebrow="Início")
    with col_acoes:
        col_a, col_b = st.columns(2)
        col_a.button("Registrar no diário", icon=":material/edit_note:", width="stretch",
                     on_click=ir_para, args=("Meu Diário",))
        col_b.button("Nova avaliação", icon=":material/add:", type="primary", width="stretch",
                     on_click=ir_para, args=("Modelo Comportamental",))

    # Diário de hoje (calculado antes: o próximo passo depende dele)
    registros_hoje = diario.carregar_registros(auth.get_user_id(), diario.hoje(), diario.hoje())
    n_refeicoes = len([r for r in registros_hoje if r['tipo'] == 'refeicao'])
    minutos = sum(r['dados'].get('minutos', 0) for r in registros_hoje if r['tipo'] == 'atividade')
    glicemias = [r['dados'] for r in registros_hoje if r['tipo'] == 'glicemia']
    itens_dia = [
        ("Refeições", f"{n_refeicoes} registrada{'s' if n_refeicoes > 1 else ''}" if n_refeicoes else ""),
        ("Atividade física", f"{minutos} min" if minutos else ""),
        ("Glicemia", f"{glicemias[-1]['valor']} mg/dL" if glicemias else ""),
    ]
    feitos = sum(1 for _, valor in itens_dia if valor)

    # Próximo passo: a ação mais útil agora, em ordem de prioridade
    imc_perfil = st.session_state.perfil_imc
    if predicoes_recentes and predicoes_recentes[0]['resultado'] == 1:
        texto_passo = ("Sua última avaliação indicou risco elevado. Procure um médico e leve o "
                       "relatório em PDF gerado na avaliação.")
        destino, rotulo_passo = "Modelo Clínico", "Avaliar com exames"
    elif not predicoes_recentes:
        texto_passo = "Faça sua primeira avaliação. O questionário rápido leva um minuto e não precisa de exames."
        destino, rotulo_passo = "Modelo Comportamental", "Começar questionário"
    elif not st.session_state.perfil_preenchido:
        texto_passo = "Complete seu perfil: idade, sexo, altura e peso preenchem as avaliações sozinhos."
        destino, rotulo_passo = "Meu Perfil", "Completar perfil"
    elif imc_perfil >= 25:
        texto_passo = (f"Seu IMC ({num(imc_perfil)}) está na faixa de {faixa_imc(imc_perfil)[0].lower()}. "
                       "Chegar abaixo de 25 com alimentação e exercícios reduz o risco.")
        destino, rotulo_passo = "Meu Diário", "Registrar atividade"
    elif feitos < len(itens_dia):
        texto_passo = ("Registrar refeições, atividade e glicemia todo dia mostra como sua rotina "
                       "afeta sua saúde ao longo do tempo.")
        destino, rotulo_passo = "Meu Diário", "Preencher o diário de hoje"
    else:
        texto_passo = "Continue com hábitos saudáveis e refaça a avaliação uma vez por ano."
        destino, rotulo_passo = "Modelo Comportamental", "Nova avaliação"

    # ---- Faixa principal: risco + próximo passo | diário de hoje ----
    with st.container(key="painel_topo"):
        col_risco, col_dia = st.columns([2, 1], gap="large")

        with col_risco, st.container(key="painel_risco"):
            if predicoes_recentes:
                ultima = predicoes_recentes[0]
                elevado = ultima['resultado'] == 1
                etiqueta = lozenge("Risco elevado", "danger") if elevado else lozenge("Risco baixo", "success")
                limite = carregar_modelo('modelo_clinico' if ultima['tipo_modelo'] == 'clinico'
                                         else 'modelo_comportamental')[1]['threshold']
                valor = num(ultima['probabilidade'] * 100)
                st.markdown(
                    f'<div class="card-row" style="align-items: flex-start"><div>'
                    f'<div class="rotulo-secao">Última avaliação</div>'
                    f'<div class="risco-hero"><b>{valor}</b><span>%</span></div>'
                    f'<div class="card-note">{NOME_AVALIACAO[ultima["tipo_modelo"]]} · '
                    f'{data_local(ultima["created_at"]):%d/%m/%Y} · probabilidade estimada pelo modelo</div>'
                    f'</div>{etiqueta}</div>'
                    f'{escala_risco(ultima["probabilidade"], limite, ponteiro="Atual")}'
                    f'{legenda_risco(limite)}', unsafe_allow_html=True)
            else:
                st.markdown('<div class="rotulo-secao">Última avaliação</div>'
                            '<div class="risco-hero"><b>—</b></div>'
                            '<div class="card-text">Você ainda não fez nenhuma avaliação. O resultado aparece aqui, '
                            'numa régua de risco baixo a elevado.</div>', unsafe_allow_html=True)

            with st.container(key="chamada_passo"):
                st.markdown(f'<div class="chamada"><span class="estado info">i</span>'
                            f'<div><b>Próximo passo</b>{texto_passo}</div></div>', unsafe_allow_html=True)
                st.button(rotulo_passo, key="ir_passo", type="primary", icon=":material/arrow_forward:",
                          icon_position="right", on_click=ir_para, args=(destino,))

        with col_dia, st.container(key="painel_diario"):
            tarefas = "".join(
                f'<div class="tarefa{" feita" if valor else ""}"><span class="caixa">{"✓" if valor else ""}</span>'
                f'<div><div class="nome">{rotulo}</div><div class="valor">{valor or "Falta registrar"}</div></div></div>'
                for rotulo, valor in itens_dia)
            st.markdown(
                f'<div class="card-row"><span class="rotulo-secao">Diário de hoje</span>'
                f'<span class="contagem">{feitos} de {len(itens_dia)} feitos</span></div>'
                f'<div class="tarefas">{tarefas}</div>', unsafe_allow_html=True)
            st.button("Abrir diário", key="ir_diario", type="tertiary", icon=":material/arrow_forward:",
                      icon_position="right", on_click=ir_para, args=("Meu Diário",))

    # ---- Nova avaliação ----
    st.markdown('<div class="secao-topo"><div><div class="titulo">Nova avaliação</div>'
                '<div class="nota">Comece pelo questionário; se tiver exames de sangue, use os dois.</div></div></div>',
                unsafe_allow_html=True)
    icone_questionario = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                          'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
                          '<rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4V3h6v1"/>'
                          '<path d="M9 10h6M9 14h6M9 18h3"/></svg>')
    icone_exames = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                    'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
                    '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3"/><path d="M7.5 15h9"/></svg>')
    col1, col2 = st.columns(2)
    with col1, st.container(border=True, key="card_questionario", height="stretch"):
        st.markdown(
            f'<div class="card-row" style="align-items: flex-start"><div class="icone-tile">{icone_questionario}</div>'
            f'{lozenge("Sem exames", "info")}</div>'
            '<div class="titulo-serifa">Questionário rápido</div>'
            '<div class="card-text">5 perguntas simples sobre sua saúde e seus hábitos, como pressão e atividade física; idade, sexo e IMC vêm do perfil.</div>'
            '<div class="card-note">Leva 1 minuto · bom para começar</div>', unsafe_allow_html=True)
        st.button("Responder questionário", key="ir_comportamental", type="tertiary",
                  icon=":material/arrow_forward:", icon_position="right",
                  on_click=ir_para, args=("Modelo Comportamental",))
    with col2, st.container(border=True, key="card_exames", height="stretch"):
        st.markdown(
            f'<div class="card-row" style="align-items: flex-start"><div class="icone-tile">{icone_exames}</div>'
            f'{lozenge("Mais preciso", "success")}</div>'
            '<div class="titulo-serifa">Exames laboratoriais</div>'
            '<div class="card-text">Use os resultados dos seus exames de sangue, como a curva glicêmica (TOTG) e a insulina.</div>'
            '<div class="card-note">Leva 2 minutos · precisa ter os exames em mãos</div>', unsafe_allow_html=True)
        st.button("Informar exames", key="ir_clinico", type="tertiary",
                  icon=":material/arrow_forward:", icon_position="right",
                  on_click=ir_para, args=("Modelo Clínico",))

    # ---- Evolução e últimas avaliações ----
    if predicoes_recentes:
        col_evolucao, col_lista = st.columns([3, 2], gap="large")
        with col_evolucao:
            secao_evolucao(predicoes_recentes, "Cada ponto é uma avaliação; o tracejado é o limiar de risco elevado.")
        with col_lista:
            titulo_lista("Últimas avaliações", "Clique numa avaliação para ver as respostas.")
            lista_avaliacoes(predicoes_recentes[:5])
            st.button("Ver todas as avaliações", key="ir_historico_completo", type="tertiary",
                      icon=":material/arrow_forward:", icon_position="right",
                      on_click=ir_para, args=("Histórico & Estatísticas",))
    else:
        st.markdown('<div class="secao-topo"><div><div class="titulo">Evolução do risco</div>'
                    '<div class="nota">Suas avaliações e a evolução do risco vão aparecer aqui.</div></div></div>',
                    unsafe_allow_html=True)


# ============================================================================
# PÁGINAS DO DIÁRIO (paciente) E MEUS PACIENTES (médico)
# ============================================================================

elif pagina == "Meu Diário":
    cabecalho("Meu diário", "Registre sua rotina: alimentação, atividade física, glicemia e mais.", eyebrow="Principal")
    diario.mostrar_diario(auth.get_user_id())

elif pagina == "Meus Pacientes":
    medico.pagina_meus_pacientes(auth.get_user_id())


# ============================================================================
# PÁGINA MEU PERFIL
# ============================================================================

elif pagina == "Meu Perfil":
    col_titulo, col_acoes = st.columns([3, 1], vertical_alignment="bottom")
    with col_titulo:
        cabecalho("Meu perfil", "Esses dados preenchem as avaliações automaticamente.", eyebrow="Conta")
    # O botão fica no topo, mas os campos abaixo já têm os valores editados quando ele é clicado
    salvar = col_acoes.button("Salvar perfil", type="primary", width="stretch")
    aviso_perfil = st.empty()

    abas = ["Dados pessoais", "Saúde"] + ([] if e_medico else ["Médicos com acesso"]) + ["Privacidade"]
    tabs = dict(zip(abas, st.tabs(abas, default=st.session_state.pop('aba_perfil', None))))

    with tabs["Dados pessoais"]:
        nome = st.text_input("Nome completo", value=st.session_state.perfil_nome)
        col1, col2, col3, col4 = st.columns(4)
        idade = col1.number_input("Idade", min_value=1, max_value=120, value=st.session_state.perfil_idade)
        sexo = col2.selectbox("Sexo", ["Masculino", "Feminino"],
                              index=0 if st.session_state.perfil_sexo == "Masculino" else 1)
        altura = col3.number_input("Altura (cm)", min_value=50.0, max_value=250.0,
                                   value=st.session_state.perfil_altura, step=0.1)
        peso = col4.number_input("Peso (kg)", min_value=20.0, max_value=300.0,
                                 value=st.session_state.perfil_peso, step=0.1)

        imc = peso / ((altura / 100) ** 2) if altura > 0 and peso > 0 else 0
        imc_txt, imc_tipo = faixa_imc(imc)
        st.markdown(f"""
            <div class="card" style="flex-direction: row; align-items: center; flex-wrap: wrap; gap: 12px; padding: 12px 16px">
                <span style="color: var(--subtle)">IMC calculado</span>
                <span style="font-size: 20px; font-weight: 600; color: var(--heading)">{num(imc)}</span>
                {lozenge(imc_txt, imc_tipo)}
                <span class="card-note">Atualiza sozinho ao mudar altura ou peso.</span>
            </div>
        """, unsafe_allow_html=True)

        crm, crm_uf = st.session_state.perfil_crm, st.session_state.perfil_crm_uf
        if e_medico:
            st.markdown("##### Registro profissional")
            col_crm, col_uf = st.columns([2, 1])
            crm = col_crm.text_input("CRM", value=st.session_state.perfil_crm, max_chars=10).strip()
            crm_uf = col_uf.selectbox("UF do CRM", UFS, index=UFS.index(crm_uf) if crm_uf in UFS else UFS.index("SP"))

    with tabs["Saúde"]:
        hist_familiar = st.segmented_control(
            "Algum parente de primeiro grau (pais ou irmãos) tem diabetes?", ["Não", "Sim"],
            default=st.session_state.perfil_hist_familiar) or "Não"
        col1, col2 = st.columns(2)
        alergias = col1.text_area("Alergias", value=st.session_state.perfil_alergias,
                                  placeholder="Ex.: penicilina, frutos do mar")
        medicacoes = col2.text_area("Medicações em uso", value=st.session_state.perfil_medicacoes,
                                    placeholder="Ex.: metformina 500 mg")

    if not e_medico:
        with tabs["Médicos com acesso"]:
            medico.secao_compartilhamento(auth.get_user_id())

    with tabs["Privacidade"]:
        with st.expander("Termo de Consentimento e Política de Privacidade"):
            st.markdown(TERMO_PRIVACIDADE)
        secao_excluir_conta()

    if 'perfil_msg' in st.session_state:
        aviso_perfil.success(st.session_state.pop('perfil_msg'))

    if salvar and e_medico and not crm.isdigit():
        aviso_perfil.error("Informe o número do CRM (somente números)")
    elif salvar:
        sucesso, msg_bd = auth.salvar_perfil(nome, idade, sexo, altura, peso, imc, alergias, hist_familiar,
                                             medicacoes, st.session_state.perfil_tipo_conta, crm, crm_uf)
        st.session_state.perfil_nome = nome
        st.session_state.perfil_idade = idade
        st.session_state.perfil_sexo = sexo
        st.session_state.perfil_altura = altura
        st.session_state.perfil_peso = peso
        st.session_state.perfil_imc = imc
        st.session_state.perfil_alergias = alergias
        st.session_state.perfil_hist_familiar = hist_familiar
        st.session_state.perfil_medicacoes = medicacoes
        st.session_state.perfil_crm = crm
        st.session_state.perfil_crm_uf = crm_uf
        st.session_state.perfil_preenchido = True
        if sucesso:
            # Rerun para o card de perfil do menu lateral mostrar os dados novos
            st.session_state.perfil_msg = "Perfil salvo com sucesso!"
            st.rerun()
        aviso_perfil.warning(f"Perfil salvo só nesta sessão. Erro no banco: {msg_bd}")

# ============================================================================
# PÁGINA MODELO CLÍNICO
# ============================================================================

elif pagina == "Modelo Clínico":
    if e_medico:
        cabecalho("Calculadora com exames", "Estime o risco de um paciente durante a consulta. "
                  "O resultado não é salvo.", eyebrow="Ferramentas")
    else:
        voltar_para_avaliacoes()
        cabecalho("Exames laboratoriais", "Estimativa de risco a partir da curva glicêmica (TOTG) e de outros "
                  "exames. Mais precisa que o questionário, mas não é um diagnóstico.", eyebrow="Avaliações")

    analisar = False
    # O modelo usa a glicemia 2 horas após tomar glicose (TOTG); com a de jejum o resultado sai errado
    tem_totg = "Sim" if e_medico else st.segmented_control(
        "Você tem o resultado do TOTG (curva glicêmica)?", ["Sim", "Não"], key="clin_tem_totg",
        help="No TOTG você toma um líquido com glicose e a glicemia é medida 2 horas depois. "
             "É diferente da glicemia de jejum, o exame mais comum.")

    if tem_totg == "Não":
        with st.container(key="chamada_passo"):
            st.markdown('<div class="chamada"><span class="estado info">i</span><div><b>Sem o TOTG, use o questionário'
                        '</b>Este modelo precisa da glicemia medida 2 horas depois de tomar glicose; com a glicemia de '
                        'jejum o resultado sairia errado. Faça o questionário rápido e, se ele indicar risco, peça o '
                        'TOTG ao seu médico.</div></div>', unsafe_allow_html=True)
            st.button("Fazer o questionário rápido", key="clin_ir_questionario", type="primary",
                      icon=":material/arrow_forward:", icon_position="right",
                      on_click=ir_para, args=("Modelo Comportamental",))

    elif tem_totg == "Sim":
        with st.container(border=True, key="card_form_clinico"):
            # Idade, sexo e IMC: do perfil do paciente (resumo com opção de trocar) ou digitados pelo médico
            perfil_completo = (usar_perfil and st.session_state.perfil_preenchido and st.session_state.perfil_imc > 0
                               and st.session_state.perfil_idade >= 18)
            if e_medico:
                nome_relatorio = st.text_input("Nome do paciente (opcional, só aparece no PDF)")
            if perfil_completo:
                col_resumo, col_troca = st.columns([3, 1], vertical_alignment="center")
                col_resumo.markdown(
                    f'<div class="resumo-perfil"><span class="rotulo-secao">Do seu perfil</span>'
                    f'<span>{idade_inicial} anos · {st.session_state.perfil_sexo} · IMC {num(imc_inicial)}</span></div>',
                    unsafe_allow_html=True)
                outros_valores = col_troca.toggle("Usar outros valores", key="clin_outros_valores")
            else:
                st.markdown(f'<span class="rotulo-secao">{"Dados do paciente" if e_medico else "Sobre você"}</span>',
                            unsafe_allow_html=True)
                outros_valores = True
            if outros_valores:
                col1, col2, col3 = st.columns(3)
                age = col1.number_input("Idade (anos)", min_value=18, max_value=120, value=idade_inicial)
                sexo_clinico = col2.selectbox("Sexo", ["Masculino", "Feminino"], index=sexo_inicial)
                bmi = col3.number_input("IMC", min_value=10.0, max_value=70.0, value=imc_inicial, step=0.1)
            else:
                age, bmi, sexo_clinico = idade_inicial, imc_inicial, st.session_state.perfil_sexo

            st.markdown('<span class="rotulo-secao" style="display: block; padding-top: 8px">Exames</span>',
                        unsafe_allow_html=True)
            col1, col2, col3 = st.columns(3)
            glucose = col1.number_input("Glicemia do TOTG, 2 horas (mg/dL)", min_value=40, max_value=400, value=None,
                                        placeholder="Obrigatório", key="clin_glicose",
                                        help="Glicemia medida 2 horas depois de tomar glicose. Não é a de jejum.")
            insulin = col2.number_input("Insulina sérica (µU/ml)", min_value=1, max_value=900, value=None,
                                        placeholder="Opcional", key="clin_insulina",
                                        help="Deixe em branco se não tiver: o modelo usa um valor típico.")
            blood_pressure = col3.number_input("Pressão diastólica (mm Hg)", min_value=30, max_value=150, value=None,
                                               placeholder="Opcional", key="clin_pressao",
                                               help="O número de baixo da pressão: em 12 por 8 (120/80), informe 80.")
            if glucose is not None and glucose < 70:
                st.caption(":orange[Valor baixo para um TOTG. Confira se não é a glicemia de jejum.]")

            with st.expander("Outras medidas (opcionais)"):
                col1, col2, col3 = st.columns(3)
                skin_thickness = col1.number_input("Dobra cutânea do tríceps (mm)", min_value=1, max_value=100,
                                                   value=None, placeholder="Opcional", key="clin_dobra",
                                                   help="Medida com adipômetro na parte de trás do braço. "
                                                        "Deixe em branco se não tiver.")
                if sexo_clinico == "Feminino":
                    pregnancies = col2.number_input("Número de gestações", min_value=0, max_value=20, value=0,
                                                    key="clin_gestacoes")
                else:
                    pregnancies = 0
                diabetes_pedigree = col3.number_input(
                    "Função pedigree de diabetes", min_value=0.0, max_value=3.0, value=0.5, step=0.01,
                    key="clin_pedigree",
                    help="Índice do estudo original que resume quantos parentes têm diabetes e em que idade. "
                         "Sem esse cálculo, mantenha 0,5, um valor típico.")

            if sexo_clinico == "Masculino":
                st.markdown('<div class="significado"><b>Atenção:</b> este modelo foi treinado só com mulheres (base Pima, '
                            '768 pacientes). Para homens o resultado é uma aproximação; '
                            + ('considere também o questionário de triagem.' if e_medico else
                               'compare com o questionário rápido.') + '</div>', unsafe_allow_html=True)
            analisar = st.button("Analisar risco" if glucose is not None else "Informe a glicemia do TOTG para analisar",
                                 key="btn_clinico", type="primary", width="stretch", disabled=glucose is None)

        # Exame não informado vai como 0, que o modelo trata como "não medido" (usa a mediana da base de treino)
        glucose = glucose or 0
        insulin = insulin or 0
        blood_pressure = blood_pressure or 0
        skin_thickness = skin_thickness or 0

    if analisar:
        try:
            modelo, meta_clinico = carregar_modelo('modelo_clinico')

            probabilidade = prever_probabilidade(modelo, meta_clinico, {
                'Pregnancies': pregnancies,
                'Glucose': glucose,
                'BloodPressure': blood_pressure,
                'SkinThickness': skin_thickness,
                'Insulin': insulin,
                'BMI': bmi,
                'DiabetesPedigreeFunction': diabetes_pedigree,
                'Age': age,
            })
            predicao = 1 if probabilidade >= meta_clinico['threshold'] else 0

        except Exception as e:
            st.error(f"Não foi possível executar o modelo clínico: {e}")
            st.stop()

        # Salvar no banco (só a avaliação do próprio paciente)
        if not e_medico:
            try:
                supabase_db.salvar_predicao(
                    user_id=auth.get_user_id(),
                    tipo_modelo='clinico',
                    probabilidade=float(probabilidade),
                    resultado=int(predicao),
                    dados_input={
                        'glucose': glucose, 'bmi': bmi, 'age': age, 'sex': sexo_clinico,
                        'insulin': insulin, 'blood_pressure': blood_pressure, 'skin_thickness': skin_thickness,
                        'pregnancies': pregnancies, 'pedigree': diabetes_pedigree,
                    },
                    session_id=st.session_state.session_id,
                )
            except Exception as e:
                print(f"Erro ao salvar: {e}")

        # Limites do TOTG 2h: < 140 normal, 140-199 tolerância diminuída, >= 200 faixa de diabetes
        if glucose >= 200:
            fator_glicose = ("Faixa de diabetes", "danger")
        elif glucose >= 140:
            fator_glicose = ("Tolerância diminuída", "warning")
        else:
            fator_glicose = ("Normal", "success")
        imc_txt, imc_tipo = faixa_imc(bmi)
        if insulin == 0:
            fator_insulina = ("Não informado", "neutral")
        elif insulin > 200:
            fator_insulina = ("Elevada", "danger")
        elif insulin > 150:
            fator_insulina = ("Moderada", "warning")
        else:
            fator_insulina = ("Normal", "success")
        fator_pressao = ("Alta", "warning") if blood_pressure >= 90 else (
            ("Não informada", "neutral") if blood_pressure == 0 else ("Normal", "success"))
        fatores = [
            ("Glicemia após 2 horas (TOTG)", f"{glucose} mg/dL · o normal é abaixo de 140", *fator_glicose),
            ("IMC", f"{num(bmi)} · o normal vai de 18,5 a 24,9", imc_txt, imc_tipo),
            ("Insulina", f"{insulin} µU/ml · acima de 150 pode indicar resistência à insulina" if insulin
             else "sem exame: o modelo usa um valor típico", *fator_insulina),
            ("Pressão diastólica", f"{blood_pressure} mm Hg · o normal é abaixo de 90" if blood_pressure
             else "sem medida", *fator_pressao),
            ("Idade", f"{age} anos · o risco aumenta depois dos 45",
             *(("Fator de risco", "warning") if age > 45 else ("Sem impacto", "info"))),
        ]

        recomendacoes = []

        if predicao == 1:
            if glucose >= 200:
                recomendacoes.append("**Glicemia na faixa de diabetes:** Procure um endocrinologista o quanto antes para confirmar o diagnóstico")
            elif glucose >= 140:
                recomendacoes.append("**Tolerância à glicose diminuída:** Repita o exame e peça HbA1c ao seu médico")

            if insulin > 200:
                recomendacoes.append("**Insulina elevada:** Pode indicar resistência à insulina - avalie com um endocrinologista")

            if bmi >= 30:
                recomendacoes.append("**Obesidade:** Perder 5-10% do peso reduz risco em 58% - consulte nutricionista")
            elif bmi >= 25:
                recomendacoes.append("**Sobrepeso:** Objetivo IMC < 25 - dieta + exercícios")

            if hist_familiar_avaliado == "Sim":
                recomendacoes.append("**Histórico familiar:** Com exames alterados, faça acompanhamento médico mais frequente")

            if blood_pressure >= 90:
                recomendacoes.append("**Pressão diastólica alta:** Diabetes + hipertensão aumentam o risco cardiovascular")

            recomendacoes.append("**Protocolo completo:** Glicemia de jejum + HbA1c + curva glicêmica + insulina + peptídeo C")
            recomendacoes.append("**Exercício:** 30 min/dia de caminhada melhora a sensibilidade à insulina")

        else:
            if glucose >= 140:
                recomendacoes.append("**Glicemia acima do normal no TOTG:** Reduza açúcar e carboidratos refinados e repita o exame")

            if insulin > 150:
                recomendacoes.append("**Insulina moderada:** Evite resistência insulínica com exercício")

            if bmi >= 25:
                recomendacoes.append("**Sobrepeso:** Objetivo IMC < 25 - dieta + exercícios")
            elif bmi > 23:
                recomendacoes.append("**Peso no limite:** IMC saudável mas perto do sobrepeso - não ganhe mais peso")
            else:
                recomendacoes.append("**Peso ideal:** Continue assim! Peso saudável é sua melhor proteção")

            if hist_familiar_avaliado == "Sim":
                recomendacoes.append("**Histórico familiar:** Mesmo com exames normais, monitore a glicemia uma vez por ano")

            if age < 40:
                recomendacoes.append("**Idade jovem:** Ótimo momento para criar hábitos saudáveis que duram a vida toda")

            recomendacoes.append("**Mantenha o exercício:** 150 min/semana mantém a sensibilidade à insulina")
            recomendacoes.append("**Dieta preventiva:** Reduza açúcar, refrigerantes e carboidratos refinados")

        st.markdown("### Resultado")
        col_res, col_fat = st.columns(2)
        with col_res:
            if e_medico:
                significado = ("Os valores se parecem com os de pacientes com diabetes na base de treino. Não é "
                               "diagnóstico: confirme com glicemia de jejum, HbA1c ou TOTG." if predicao else
                               "Os valores informados ficam abaixo do limiar do modelo para risco elevado.")
            else:
                significado = ("Seus exames se parecem com os de pessoas que têm diabetes. Isso <b>não é um "
                               "diagnóstico</b>: procure um médico para confirmar com novos exames." if predicao else
                               "Seus exames não mostram sinais de risco elevado de diabetes. Continue se cuidando "
                               "e repita os exames uma vez por ano.")
            cartao_resultado(probabilidade, meta_clinico['threshold'], predicao, significado,
                             titulo="Resultado" if e_medico else "Seu resultado")
        with col_fat:
            lista_fatores(fatores)

        if e_medico:
            detalhes_tecnicos('modelo_clinico', meta_clinico, probabilidade, {
                'Pregnancies': pregnancies, 'Glucose': glucose, 'BloodPressure': blood_pressure,
                'SkinThickness': skin_thickness, 'Insulin': insulin, 'BMI': bmi,
                'DiabetesPedigreeFunction': diabetes_pedigree, 'Age': age,
            })

        with st.container(border=True, key="card_recomendacoes_clinico"):
            st.markdown('<span class="card-title">Recomendações</span>', unsafe_allow_html=True)
            lista_recomendacoes(recomendacoes)
            if usar_perfil and st.session_state.perfil_alergias:
                st.warning(f"**Alergias:** {st.session_state.perfil_alergias}. Informe ao médico antes de qualquer medicação.")

            try:
                pdf_path = gerar_relatorio_predicao(
                    nome_arquivo=os.path.join(tempfile.gettempdir(), f"relatorio_{uuid.uuid4().hex}.pdf"),
                    nome_paciente=(nome_relatorio.strip() if e_medico else st.session_state.perfil_nome) or "Paciente",
                    tipo_modelo="Clínico",
                    resultado=predicao,
                    probabilidade=probabilidade,
                    dados_paciente={
                        'Idade': age,
                        'Sexo': sexo_clinico,
                        'Glicemia TOTG 2h (mg/dL)': glucose,
                        'Insulina (µU/ml)': insulin or "Não informado",
                        'Pressão diastólica (mm Hg)': blood_pressure or "Não informado",
                        'Dobra cutânea (mm)': skin_thickness or "Não informado",
                        'IMC': bmi,
                        **({'Gestações': pregnancies} if sexo_clinico == "Feminino" else {}),
                        'Função Pedigree': diabetes_pedigree,
                    },
                    # reportlab usa <b>, não markdown
                    recomendacoes=[re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", r) for r in recomendacoes],
                )

                with open(pdf_path, 'rb') as f:
                    st.download_button(
                        label="Baixar relatório em PDF" + ("" if e_medico else " para levar ao médico"),
                        data=f,
                        file_name=f"relatorio_diabetes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        icon=":material/download:",
                    )

            except Exception as e:
                st.info(f"Geração de PDF: {e}")


# ============================================================================
# PÁGINA MODELO COMPORTAMENTAL  
# ============================================================================

elif pagina == "Modelo Comportamental":
    if e_medico:
        cabecalho("Questionário de triagem", "Estime o risco de um paciente sem exames, durante a consulta. "
                  "O resultado não é salvo.", eyebrow="Ferramentas")
    else:
        voltar_para_avaliacoes()
        cabecalho("Questionário rápido", "Cinco perguntas sobre sua saúde e seus hábitos. É uma triagem: indica se "
                  "vale fazer exames, não é um diagnóstico.", eyebrow="Avaliações")

    opcoes_saude = ["Excelente", "Muito boa", "Boa", "Razoável", "Ruim"]
    with st.container(border=True, key="card_form_comportamental"):
        # Idade, sexo e IMC: do perfil do paciente (resumo com opção de trocar) ou digitados pelo médico
        perfil_completo = (usar_perfil and st.session_state.perfil_preenchido and st.session_state.perfil_imc > 0
                           and st.session_state.perfil_idade >= 18)
        if perfil_completo:
            col_resumo, col_troca = st.columns([3, 1], vertical_alignment="center")
            col_resumo.markdown(
                f'<div class="resumo-perfil"><span class="rotulo-secao">Do seu perfil</span>'
                f'<span>{idade_inicial} anos · {st.session_state.perfil_sexo} · IMC {num(imc_inicial)}</span></div>',
                unsafe_allow_html=True)
            outros_valores = col_troca.toggle("Usar outros valores", key="comp_outros_valores")
        else:
            st.markdown(f'<span class="rotulo-secao">{"Dados do paciente" if e_medico else "Sobre você"}</span>',
                        unsafe_allow_html=True)
            outros_valores = True
        if outros_valores:
            col1, col2, col3 = st.columns(3)
            idade_brfss = col1.number_input("Idade (anos)", min_value=18, max_value=120, value=idade_inicial)
            sexo_brfss = col2.selectbox("Sexo", ["Masculino", "Feminino"], index=sexo_inicial)
            bmi_brfss = col3.number_input("IMC", min_value=10.0, max_value=70.0, value=imc_inicial, step=0.1)
        else:
            idade_brfss, bmi_brfss = idade_inicial, imc_inicial
            sexo_brfss = st.session_state.perfil_sexo

        # As perguntas seguem o texto do BRFSS, a pesquisa usada para treinar o modelo
        perguntas = [
            ("pressao", "Algum médico já disse que " + ("o paciente tem" if e_medico else "você tem") + " pressão alta?",
             "Não vale pressão alta só durante a gravidez.", ["Não", "Sim"]),
            ("colesterol", "Algum médico já disse que " + ("o paciente tem" if e_medico else "você tem")
             + " colesterol alto?", "", ["Não", "Sim"]),
            ("atividade", ("O paciente fez" if e_medico else "Você fez") + " alguma atividade física nos últimos 30 dias?",
             "Caminhada, esporte, academia ou outro exercício, sem contar o trabalho.", ["Não", "Sim"]),
            ("cigarro", ("O paciente já fumou" if e_medico else "Você já fumou") + " pelo menos 100 cigarros na vida?",
             "Cerca de 5 maços, somando a vida toda. Identifica quem é ou já foi fumante.", ["Não", "Sim"]),
            ("saude", "Em geral, como " + ("o paciente diz que é a saúde dele" if e_medico else "você diria que é sua saúde")
             + "?", "", opcoes_saude),
        ]
        st.markdown('<span class="rotulo-secao" style="display: block; padding-top: 8px">Perguntas</span>',
                    unsafe_allow_html=True)
        respostas = {}
        for i, (chave, texto, ajuda, opcoes) in enumerate(perguntas, start=1):
            with st.container(key=f"pergunta_{chave}"):
                col_texto, col_opcoes = st.columns([3, 2] if len(opcoes) == 2 else [2, 3], vertical_alignment="center")
                col_texto.markdown(
                    f'<div class="pergunta"><span class="numero">{i}</span><div><b>{texto}</b>'
                    + (f'<small>{ajuda}</small>' if ajuda else '') + '</div></div>', unsafe_allow_html=True)
                respostas[chave] = col_opcoes.segmented_control(texto, opcoes, key=f"comp_{chave}",
                                                                label_visibility="collapsed")
        high_bp, high_chol = respostas['pressao'], respostas['colesterol']
        phys_activity, smoker, gen_health = respostas['atividade'], respostas['cigarro'], respostas['saude']

        faltam = sum(1 for r in respostas.values() if r is None)
        if usar_perfil and hist_familiar_avaliado == "Sim":
            st.markdown('<div class="significado"><b>Diabetes na família:</b> este modelo não usa o histórico '
                        'familiar do seu perfil, porque a pesquisa em que ele foi treinado não tinha essa pergunta. '
                        'Mesmo assim é um fator de risco importante: faça glicemia de jejum ao menos uma vez por ano.'
                        '</div>', unsafe_allow_html=True)
        analisar = st.button("Analisar risco" if not faltam else
                             f"Responda {'a pergunta que falta' if faltam == 1 else f'as {faltam} perguntas que faltam'}",
                             key="btn_comportamental", type="primary", width="stretch", disabled=bool(faltam))
        st.markdown('<div class="card-note">Estima o risco de <b>pré-diabetes ou diabetes</b> (agrupados na base de '
                    'treino, o BRFSS 2015, com diagnóstico autorreferido). Detalhes em <i>Sobre os modelos</i>.</div>',
                    unsafe_allow_html=True)

    if analisar:
        modelo_comp, meta_comp = carregar_modelo('modelo_comportamental')
        faixa_idade = modelos.faixa_idade_brfss(idade_brfss)
        entrada = {
            'HighBP': int(high_bp == "Sim"),
            'HighChol': int(high_chol == "Sim"),
            'BMI': bmi_brfss,
            'Smoker': int(smoker == "Sim"),
            'PhysActivity': int(phys_activity == "Sim"),
            'GenHlth': opcoes_saude.index(gen_health) + 1,
            'Age': faixa_idade,
            'Sex': int(sexo_brfss == "Masculino"),
        }

        probabilidade = prever_probabilidade(modelo_comp, meta_comp, entrada)
        predicao = 1 if probabilidade >= meta_comp['threshold'] else 0

        # Salvar (só a avaliação do próprio paciente)
        if not e_medico:
            try:
                supabase_db.salvar_predicao(
                    user_id=auth.get_user_id(),
                    tipo_modelo='comportamental',
                    probabilidade=float(probabilidade),
                    resultado=int(predicao),
                    dados_input={
                        'age': idade_brfss, 'sex': sexo_brfss, 'bmi': bmi_brfss, 'gen_health': gen_health,
                        'high_bp': high_bp, 'high_chol': high_chol,
                        'phys_activity': phys_activity, 'smoker': smoker,
                    },
                    session_id=st.session_state.session_id,
                )
            except Exception as e:
                print(f"Erro: {e}")

        imc_txt, imc_tipo = faixa_imc(bmi_brfss)
        fatores = [
            ("Pressão alta", "aumenta o risco de diabetes" if high_bp == "Sim" else f"{quem} informou que não tem",
             *(("Fator de risco", "danger") if high_bp == "Sim" else ("Ok", "success"))),
            ("Colesterol alto", "aumenta o risco de diabetes" if high_chol == "Sim" else f"{quem} informou que não tem",
             *(("Fator de risco", "danger") if high_chol == "Sim" else ("Ok", "success"))),
            ("IMC", f"{num(bmi_brfss)} · o normal vai de 18,5 a 24,9", imc_txt, imc_tipo),
            ("Atividade física", "ajuda a controlar o açúcar no sangue" if phys_activity == "Sim"
             else "ficar parado aumenta o risco",
             *(("Ativo", "success") if phys_activity == "Sim" else ("Sedentário", "warning"))),
            ("Cigarro", "fumar aumenta o risco" if smoker == "Sim" else f"{quem} informou que não fuma",
             *(("Fumante ou ex", "warning") if smoker == "Sim" else ("Ok", "success"))),
            ("Saúde autoavaliada" if e_medico else "Como você avalia sua saúde", gen_health,
             *(("Fator de risco", "warning") if gen_health in ("Razoável", "Ruim") else ("Ok", "success"))),
        ]

        if e_medico:
            recomendacoes = (["**Solicitar** glicemia de jejum e HbA1c para confirmar",
                              "**Orientar** atividade física (150 min/semana) e redução de açúcar e refinados",
                              "Com exames em mãos, usar a **calculadora com exames**"] if predicao else
                             ["**Rastreamento** conforme a ADA: a partir dos 35 anos, repetir a cada 3 anos "
                              "se normal, ou antes na presença de fatores de risco",
                              "**Reforçar** hábitos: atividade física e alimentação"])
        elif predicao == 1:
            recomendacoes = ["**Procure um médico** e peça glicemia de jejum e HbA1c",
                             "**Atividade física:** 150 min por semana de caminhada ou equivalente",
                             "**Alimentação:** menos açúcar, refrigerantes e carboidratos refinados",
                             "Se já tiver exames, faça também a **avaliação com exames laboratoriais**"]
        else:
            recomendacoes = ["**Mantenha os bons hábitos** de alimentação e atividade física",
                             "**Check-up anual** com glicemia de jejum",
                             "Registre sua rotina no **diário** para acompanhar a evolução"]

        st.markdown("### Resultado")
        col_res, col_fat = st.columns(2)
        with col_res:
            if e_medico:
                significado = ("O perfil se parece com o de pessoas com pré-diabetes ou diabetes autorreferido no "
                               "BRFSS. Não é diagnóstico: indica solicitar glicemia." if predicao else
                               "As respostas ficam abaixo do limiar do modelo para risco elevado.")
            else:
                significado = ("Suas respostas se parecem com as de pessoas que têm pré-diabetes ou diabetes. "
                               "Isso <b>não é um diagnóstico</b>: peça ao médico um exame de glicemia." if predicao else
                               "Suas respostas não mostram sinais de risco elevado. Mantenha os bons hábitos "
                               "e faça um check-up uma vez por ano.")
            cartao_resultado(probabilidade, meta_comp['threshold'], predicao, significado,
                             titulo="Resultado" if e_medico else "Seu resultado")
            with st.container(border=True, key="card_recomendacoes_comportamental"):
                st.markdown('<span class="card-title">Recomendações</span>', unsafe_allow_html=True)
                lista_recomendacoes(recomendacoes)
        with col_fat:
            lista_fatores(fatores)

        if e_medico:
            detalhes_tecnicos('modelo_comportamental', meta_comp, probabilidade, entrada,
                              extra={'Age': f"{idade_brfss} anos → {faixa_idade}"})

# ============================================================================
# PÁGINA COMPARAÇÃO
# ============================================================================

elif pagina == "Comparação":
    cabecalho("Sobre os modelos", "Como cada avaliação funciona e quando usar cada uma.", eyebrow="Sobre")

    st.markdown(
        '<div class="passos">'
        '<div class="passo"><span class="numero">1</span><div><b>Triagem com o questionário</b>'
        'Sem custo e sem exames: identifica quem deve investigar mais.</div></div>'
        '<div class="passo"><span class="numero">2</span><div><b>Confirmação com exames</b>'
        'Com a curva glicêmica e a insulina, a estimativa fica mais precisa.</div></div>'
        '</div>', unsafe_allow_html=True)

    def card_modelo(titulo, etiqueta, metricas, vantagens, desvantagens):
        celulas = "".join(f'<div><span>{rotulo}</span><b>{valor}</b></div>' for rotulo, valor in metricas)
        itens = lambda lista: "".join(f"<li>{i}</li>" for i in lista)
        st.markdown(f"""<div class="card">
<div class="card-row"><span class="titulo-serifa">{titulo}</span>{etiqueta}</div>
<div class="tecnico">{celulas}</div>
<div class="pros-contras"><div><span class="rotulo-secao">Vantagens</span><ul>{itens(vantagens)}</ul></div>
<div><span class="rotulo-secao">Limitações</span><ul>{itens(desvantagens)}</ul></div></div>
</div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        card_modelo("Questionário rápido", lozenge("Sem exames", "info"),
                    [("Base de dados", "BRFSS (253 mil)"), ("F1-Score", "0,46"), ("Precisão", "36,7%"),
                     ("Recall", "61,1%")],
                    ["Sem custo (R$ 0)", "Triagem rápida, em 1 minuto"],
                    ["Menor precisão", "Agrupa pré-diabetes e diabetes"])
    with col2:
        card_modelo("Exames laboratoriais", lozenge("Mais preciso", "success"),
                    [("Base de dados", "Pima Indians (768)"), ("F1-Score", "0,69"), ("Precisão", "59,9%"),
                     ("Recall", "82,2%")],
                    ["Maior precisão", "Variáveis mais preditivas"],
                    ["Requer exames (R$ 50-100)"])

    st.markdown('<div class="significado"><b>Conclusão:</b> o sistema híbrido de duas fases (triagem gratuita '
                'pelo questionário e confirmação com exames) tem o melhor custo-benefício. Nenhum dos dois '
                'substitui o diagnóstico médico.</div>', unsafe_allow_html=True)


# ============================================================================
# PÁGINA HISTÓRICO & ESTATÍSTICAS
# ============================================================================

elif pagina == "Histórico & Estatísticas":
    col_titulo, col_acoes = st.columns([3, 2], vertical_alignment="bottom")
    with col_titulo:
        cabecalho("Avaliações", "Faça uma nova avaliação e acompanhe a evolução do seu risco.", eyebrow="Principal")
    with col_acoes:
        col_a, col_b = st.columns(2)
        col_a.button("Com exames", icon=":material/biotech:", width="stretch",
                     on_click=ir_para, args=("Modelo Clínico",))
        col_b.button("Questionário", icon=":material/add:", type="primary", width="stretch",
                     on_click=ir_para, args=("Modelo Comportamental",))

    try:
        predicoes_usuario = supabase_db.obter_ultimas_predicoes(limite=50, user_id=auth.get_user_id())
    except Exception:
        predicoes_usuario = []

    if predicoes_usuario:
        clinico_count = len([p for p in predicoes_usuario if p.get('tipo_modelo') == 'clinico'])
        comportamental_count = len([p for p in predicoes_usuario if p.get('tipo_modelo') == 'comportamental'])
        alto_risco = len([p for p in predicoes_usuario if p.get('resultado') == 1])
        st.markdown(
            f'<div class="kpis">'
            f'<div class="kpi"><span>Avaliações feitas</span><b>{len(predicoes_usuario)}</b></div>'
            f'<div class="kpi"><span>Questionário rápido</span><b>{comportamental_count}</b></div>'
            f'<div class="kpi"><span>Exames laboratoriais</span><b>{clinico_count}</b></div>'
            f'<div class="kpi{" alerta" if alto_risco else ""}"><span>Com risco elevado</span><b>{alto_risco}</b></div>'
            f'</div>', unsafe_allow_html=True)

        # Evolução e lista lado a lado; a lista rola sozinha para a página não esticar
        col_evolucao, col_lista = st.columns([3, 2], gap="large")
        with col_evolucao:
            stats, tipo_recente = secao_evolucao(
                predicoes_usuario, "Cada ponto é uma avaliação; o tracejado é o limiar de risco elevado de cada modelo.")
            if stats:
                if stats['estavel']:
                    leitura = "<b>Seu risco está estável.</b> Continue com os bons hábitos e acompanhe pelo diário."
                elif stats['melhorou']:
                    leitura = "<b>Seu risco diminuiu.</b> As mudanças na rotina estão fazendo efeito; continue assim."
                else:
                    leitura = "<b>Seu risco aumentou.</b> Vale conversar com um médico e levar o relatório em PDF."
                st.markdown(
                    f'<div class="significado">{leitura} A comparação usa a primeira e a última avaliação '
                    f'{"com exames" if tipo_recente == "clinico" else "pelo questionário"} '
                    f'({stats["total_predicoes"]} no total, em {stats["dias_decorridos"]} dias): os dois modelos '
                    f'têm escalas diferentes.</div>', unsafe_allow_html=True)
            else:
                st.caption("Faça mais uma avaliação do mesmo tipo para comparar a evolução do risco.")
        with col_lista:
            titulo_lista("Todas as avaliações", "Clique numa avaliação para ver as respostas.")
            with st.container(height=560, border=False, key="lista_rolagem"):
                lista_avaliacoes(predicoes_usuario)
    else:
        with st.container(key="chamada_passo"):
            st.markdown('<div class="chamada"><span class="estado info">i</span><div><b>Nenhuma avaliação ainda</b>'
                        'Faça o questionário rápido: leva um minuto e o resultado passa a aparecer aqui.</div></div>',
                        unsafe_allow_html=True)
            st.button("Começar questionário", key="hist_comecar", type="primary", icon=":material/arrow_forward:",
                      icon_position="right", on_click=ir_para, args=("Modelo Comportamental",))
