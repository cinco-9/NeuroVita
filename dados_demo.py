# -*- coding: utf-8 -*-
"""
DADOS DE DEMONSTRAÇÃO

Cria (ou recria) contas fictícias para testar e apresentar o app:
  - medico.demo@example.com   Dr. João Pereira, com acesso aos seis pacientes abaixo
  - seis pacientes com perfis diferentes (ver PACIENTES), com até 90 dias de diário e avaliações de risco

O diário é gerado com sorteio de semente fixa, então sai igual a cada execução; as datas são relativas ao
dia em que o script roda, para os painéis (7, 30 e 90 dias) sempre terem dados recentes. As probabilidades
das avaliações são calculadas pelos próprios modelos do app (modelos.py), a partir das entradas informadas.
Rodar de novo apaga os dados das contas demo e grava tudo outra vez; outras contas não são tocadas.

Uso (precisa da chave service_role, que ignora o RLS; nunca a coloque no app nem no Git):
    SUPABASE_URL=...  SUPABASE_SERVICE_ROLE_KEY=...  DEMO_SENHA=...  python dados_demo.py
    python dados_demo.py --simular     # só mostra o que seria gravado, sem conectar

As variáveis também podem ficar no .env. DEMO_SENHA define a senha de todas as contas demo. Sem ela, as
contas que já existem mantêm a senha atual e as novas recebem uma senha aleatória (dá para trocar depois
rodando de novo com DEMO_SENHA).
"""

import json
import logging
import os
import random
import secrets
import sys
from datetime import date, datetime, time, timedelta, timezone

import pandas as pd
from dotenv import load_dotenv

# alimentos.py usa cache do Streamlit, que avisa quando roda fora do app
import streamlit  # noqa: E402,F401  (configura os loggers do Streamlit antes do ajuste abaixo)
logging.getLogger('streamlit.runtime.caching.cache_data_api').setLevel(logging.ERROR)
import alimentos  # noqa: E402
import modelos  # noqa: E402
from privacidade import VERSAO_TERMO  # noqa: E402

FUSO_BR = timezone(timedelta(hours=-3))  # Brasília, sem horário de verão desde 2019
DIAS = 90                                # o maior período dos painéis

MEDICO = {
    'email': 'medico.demo@example.com',
    'meta': {'nome': 'Dr. João Pereira', 'tipo_conta': 'medico', 'crm': '123456', 'crm_uf': 'SP'},
    'perfil': {'nome': 'Dr. João Pereira', 'idade': 45, 'sexo': 'Masculino',
               'tipo_conta': 'medico', 'crm': '123456', 'crm_uf': 'SP'},
}

# ------------------------------------------------------------------ cardápio ----
# (alimento da TACO, medida, gramas); os nutrientes vêm da TACO, como no diário do app
CAFE = {
    'leve': [('Pão, trigo, forma, integral', '2 fatias', 50), ('Mamão, Formosa, cru', '1 fatia', 150),
             ('Café, infusão 10%', '1 xícara', 100)],
    'comum': [('Pão, trigo, francês', '1 unidade', 50), ('Café, infusão 10%', '1 xícara', 100),
              ('Leite, de vaca, integral', '1/2 copo', 100)],
    'pesado': [('Pão, trigo, francês', '2 unidades', 100), ('Bolo, pronto, chocolate', '1 fatia', 60),
               ('Café, infusão 10%', '1 xícara', 100)],
    'ativo': [('Iogurte, natural', '1 pote', 170), ('Banana, prata, crua', '1 unidade', 70),
              ('Ovo, de galinha, inteiro, cozido/10minutos', '2 unidades', 100)],
    'cuscuz': [('Cuscuz, de milho, cozido com sal', '1 prato raso', 150),
               ('Queijo, minas, frescal', '1 fatia', 30), ('Café, infusão 10%', '1 xícara', 100)],
}
ALMOCO = {
    'saudavel': [('Arroz, integral, cozido', '5 colheres de sopa', 120), ('Feijão, carioca, cozido', '1 concha', 140),
                 ('Frango, peito, sem pele, grelhado', '1 filé', 120), ('Alface, crespa, crua', '1 prato de sobremesa', 40),
                 ('Brócolis, cozido', '3 colheres de sopa', 60)],
    'comum': [('Arroz, tipo 1, cozido', '6 colheres de sopa', 150), ('Feijão, carioca, cozido', '1 concha', 140),
              ('Carne, bovina, patinho, sem gordura, grelhado', '1 bife', 100),
              ('Tomate, com semente, cru', '4 fatias', 60)],
    'frango': [('Arroz, tipo 1, cozido', '6 colheres de sopa', 150), ('Feijão, carioca, cozido', '1 concha', 140),
               ('Frango, peito, sem pele, grelhado', '1 filé', 120)],
    'pesado': [('Feijoada', '1 prato fundo', 300), ('Arroz, tipo 1, cozido', '8 colheres de sopa', 200),
               ('Refrigerante, tipo cola', '1 copo grande', 350)],
    'batata': [('Batata, inglesa, cozida', '2 unidades', 180), ('Carne, bovina, patinho, sem gordura, grelhado', '1 bife', 100),
               ('Abobrinha, italiana, refogada', '3 colheres de sopa', 80)],
}
LANCHE = {
    'fruta': [('Maçã, Fuji, com casca, crua', '1 unidade', 130)],
    'banana': [('Banana, prata, crua', '1 unidade', 70)],
    'doce': [('Biscoito, doce, recheado com chocolate', '6 unidades', 75), ('Refrigerante, tipo cola', '1 copo', 250)],
    'iogurte': [('Iogurte, natural', '1 pote', 170)],
}
JANTAR = {
    'leve': [('Arroz, tipo 1, cozido', '4 colheres de sopa', 100),
             ('Ovo, de galinha, inteiro, cozido/10minutos', '2 unidades', 100),
             ('Abobrinha, italiana, refogada', '3 colheres de sopa', 80)],
    'cuscuz': [('Cuscuz, de milho, cozido com sal', '1 prato raso', 150),
               ('Ovo, de galinha, inteiro, cozido/10minutos', '1 unidade', 50)],
    'pao': [('Pão, trigo, francês', '2 unidades', 100), ('Queijo, minas, frescal', '2 fatias', 60),
            ('Refrigerante, tipo cola', '1 copo', 250)],
    'frango': [('Arroz, integral, cozido', '4 colheres de sopa', 100),
               ('Frango, peito, sem pele, grelhado', '1 filé', 120), ('Brócolis, cozido', '3 colheres de sopa', 60)],
}

# --------------------------------------------------------------- pacientes ----
# Cada medida é sorteada por dia com probabilidade p; (início, fim) é a tendência ao longo dos 90 dias.
#   jejum / pos: glicemia de jejum e 2 h após refeição (início, fim, desvio, p)
#   pa:          pressão (sistólica início, fim, diastólica início, fim, desvio, p)
#   peso:        (início, fim, a cada n dias)
#   atividade:   (p no início, p no fim, atividades, minutos mín, máx, intensidades)
#   habitos:     (p, máx. doses de álcool, cigarros mín, máx, máx. copos de bebida açucarada)
#   refeicoes:   (p, cafés, almoços, lanches, jantares)  chaves dos cardápios acima
#   extras:      registros fixos (dias atrás, tipo, dados)
#   avaliacoes:  (dias atrás, modelo, entradas); a probabilidade é calculada pelo modelo
PACIENTES = [
    {   # Diabetes provável, melhorando com caminhadas; tem os 7 últimos dias escritos à mão (DIARIO_MARIA)
        'email': 'paciente.demo@example.com', 'semente': 1,
        'perfil': {'nome': 'Maria Silva', 'idade': 52, 'sexo': 'Feminino', 'altura': 162,
                   'alergias': 'Nenhuma conhecida', 'hist_familiar_diabetes': True,
                   'medicacoes': 'Losartana 50 mg (1x ao dia)'},
        'jejum': (142, 130, 5, 0.85), 'pos': (195, 170, 12, 0.2),
        'pa': (146, 136, 92, 86, 4, 0.35), 'peso': (85.0, 82.6, 7), 'sono': (6.5, 0.6, 0.8),
        'atividade': (0.15, 0.55, ['Caminhada'], 20, 40, ['Moderada']),
        'habitos': (0.15, 2, 0, 0, 2),
        'sintomas': (0.05, ['Muita sede', 'Cansaço / fraqueza', 'Urinar muitas vezes']),
        'refeicoes': (0.35, ['comum', 'leve'], ['comum', 'frango'], ['fruta', 'doce'], ['leve', 'pao']),
        'avaliacoes': [
            (85, 'comportamental', {'bmi': 32.4, 'gen_health': 'Razoável', 'high_bp': 'Sim', 'high_chol': 'Sim',
                                    'phys_activity': 'Não', 'smoker': 'Não'}),
            (62, 'clinico', {'glucose': 168, 'blood_pressure': 92, 'bmi': 32.0, 'insulin': 0,
                             'skin_thickness': 0, 'pregnancies': 2, 'pedigree': 0.6}),
            (19, 'comportamental', {'bmi': 31.6, 'gen_health': 'Razoável', 'high_bp': 'Sim', 'high_chol': 'Sim',
                                    'phys_activity': 'Sim', 'smoker': 'Não'}),
            (8, 'clinico', {'glucose': 138, 'blood_pressure': 86, 'bmi': 31.4, 'insulin': 0,
                            'skin_thickness': 0, 'pregnancies': 2, 'pedigree': 0.6}),
            (1, 'clinico', {'glucose': 126, 'blood_pressure': 84, 'bmi': 31.2, 'insulin': 0,
                            'skin_thickness': 0, 'pregnancies': 2, 'pedigree': 0.6}),
        ],
    },
    {   # Diabetes descompensado, hipertenso e fumante: o caso mais grave da lista
        'email': 'carlos.demo@example.com', 'semente': 2,
        'perfil': {'nome': 'Carlos Oliveira', 'idade': 61, 'sexo': 'Masculino', 'altura': 172,
                   'alergias': 'Dipirona', 'hist_familiar_diabetes': True,
                   'medicacoes': 'Metformina 850 mg (2x ao dia); Enalapril 10 mg (2x ao dia)'},
        'jejum': (164, 182, 14, 0.7), 'pos': (212, 238, 20, 0.25),
        'pa': (150, 156, 94, 98, 6, 0.4), 'peso': (96.8, 98.4, 10), 'sono': (5.8, 0.8, 0.6),
        'atividade': (0.08, 0.04, ['Caminhada'], 15, 25, ['Leve']),
        'habitos': (0.5, 4, 8, 15, 3),
        'sintomas': (0.15, ['Muita sede', 'Urinar muitas vezes', 'Visão embaçada', 'Formigamento nas mãos ou pés',
                            'Cansaço / fraqueza']),
        'refeicoes': (0.25, ['pesado', 'comum'], ['pesado', 'comum'], ['doce'], ['pao']),
        'extras': [(4, 'pressao', {'sistolica': 184, 'diastolica': 112})],
        'avaliacoes': [
            (60, 'comportamental', {'bmi': 32.7, 'gen_health': 'Ruim', 'high_bp': 'Sim', 'high_chol': 'Sim',
                                    'phys_activity': 'Não', 'smoker': 'Sim'}),
            (30, 'clinico', {'glucose': 204, 'blood_pressure': 96, 'bmi': 33.0, 'insulin': 0,
                             'skin_thickness': 0, 'pregnancies': 0, 'pedigree': 0.8}),
            (5, 'clinico', {'glucose': 218, 'blood_pressure': 98, 'bmi': 33.3, 'insulin': 0,
                            'skin_thickness': 0, 'pregnancies': 0, 'pedigree': 0.8}),
        ],
    },
    {   # Usa insulinossecretor e tem hipoglicemias; registra o diário de forma irregular
        'email': 'lucia.demo@example.com', 'semente': 3, 'p_dia': 0.55,
        'perfil': {'nome': 'Lúcia Ferreira', 'idade': 68, 'sexo': 'Feminino', 'altura': 155,
                   'alergias': 'Sulfa', 'hist_familiar_diabetes': True,
                   'medicacoes': 'Metformina 500 mg (2x ao dia); Glibenclamida 5 mg (antes do café)'},
        'jejum': (128, 116, 10, 0.8), 'pos': (172, 160, 18, 0.15),
        'pa': (138, 134, 82, 80, 6, 0.5), 'peso': (71.2, 70.1, 14), 'sono': (6.0, 1.0, 0.6),
        'atividade': (0.3, 0.3, ['Hidroginástica', 'Caminhada', 'Alongamento / ioga'], 30, 50, ['Leve', 'Moderada']),
        'sintomas': (0.1, ['Cansaço / fraqueza', 'Formigamento nas mãos ou pés', 'Visão embaçada']),
        'refeicoes': (0.2, ['cuscuz', 'comum'], ['batata', 'frango'], ['banana', 'iogurte'], ['cuscuz', 'leve']),
        'extras': [(3, 'glicemia', {'valor': 62, 'momento': 'Antes de dormir'}),
                   (3, 'sintomas', {'sintomas': ['Cansaço / fraqueza']}),
                   (17, 'glicemia', {'valor': 58, 'momento': 'Ao acaso'}),
                   (41, 'glicemia', {'valor': 66, 'momento': 'Antes de refeição'})],
        'avaliacoes': [
            (45, 'clinico', {'glucose': 168, 'blood_pressure': 80, 'bmi': 29.6, 'insulin': 0,
                             'skin_thickness': 0, 'pregnancies': 4, 'pedigree': 0.7}),
            (12, 'clinico', {'glucose': 158, 'blood_pressure': 78, 'bmi': 29.2, 'insulin': 0,
                             'skin_thickness': 0, 'pregnancies': 4, 'pedigree': 0.7}),
        ],
    },
    {   # Pré-diabetes com sobrepeso, começando a fazer exercício
        'email': 'roberto.demo@example.com', 'semente': 4,
        'perfil': {'nome': 'Roberto Santos', 'idade': 47, 'sexo': 'Masculino', 'altura': 178,
                   'alergias': None, 'hist_familiar_diabetes': True, 'medicacoes': None},
        'jejum': (113, 105, 5, 0.55), 'pos': (150, 138, 10, 0.2),
        'pa': (136, 130, 88, 84, 5, 0.3), 'peso': (92.6, 90.8, 7), 'sono': (6.8, 0.7, 0.7),
        'atividade': (0.25, 0.45, ['Bicicleta', 'Caminhada', 'Futebol / esportes'], 30, 60, ['Moderada']),
        'habitos': (0.35, 5, 0, 0, 2),
        'sintomas': (0.03, ['Cansaço / fraqueza', 'Muita fome']),
        'refeicoes': (0.3, ['comum', 'pesado'], ['comum', 'frango', 'pesado'], ['fruta', 'doce'], ['pao', 'leve']),
        'avaliacoes': [
            (75, 'comportamental', {'bmi': 29.2, 'gen_health': 'Boa', 'high_bp': 'Sim', 'high_chol': 'Não',
                                    'phys_activity': 'Não', 'smoker': 'Sim'}),
            (14, 'comportamental', {'bmi': 28.7, 'gen_health': 'Boa', 'high_bp': 'Sim', 'high_chol': 'Não',
                                    'phys_activity': 'Sim', 'smoker': 'Sim'}),
            (6, 'clinico', {'glucose': 148, 'blood_pressure': 86, 'bmi': 28.7, 'insulin': 0,
                            'skin_thickness': 0, 'pregnancies': 0, 'pedigree': 0.5}),
        ],
    },
    {   # Saudável e ativa: valores normais, sem achados
        'email': 'ana.demo@example.com', 'semente': 5,
        'perfil': {'nome': 'Ana Costa', 'idade': 34, 'sexo': 'Feminino', 'altura': 165,
                   'alergias': 'Lactose (intolerância)', 'hist_familiar_diabetes': False, 'medicacoes': None},
        'jejum': (86, 84, 5, 0.35), 'pos': (110, 108, 7, 0.1),
        'pa': (112, 110, 72, 70, 5, 0.2), 'peso': (62.4, 61.8, 14), 'sono': (7.5, 0.5, 0.7),
        'atividade': (0.6, 0.6, ['Corrida', 'Musculação', 'Bicicleta', 'Alongamento / ioga'], 30, 60,
                      ['Moderada', 'Intensa']),
        'habitos': (0.2, 3, 0, 0, 1),
        'refeicoes': (0.3, ['ativo', 'leve'], ['saudavel'], ['fruta', 'banana'], ['frango', 'leve']),
        'avaliacoes': [
            (40, 'comportamental', {'bmi': 22.9, 'gen_health': 'Muito boa', 'high_bp': 'Não', 'high_chol': 'Não',
                                    'phys_activity': 'Sim', 'smoker': 'Não'}),
            (10, 'clinico', {'glucose': 104, 'blood_pressure': 70, 'bmi': 22.7, 'insulin': 85,
                             'skin_thickness': 22, 'pregnancies': 1, 'pedigree': 0.3}),
        ],
    },
    {   # Compartilhou os dados, mas ainda não usa o diário
        'email': 'pedro.demo@example.com', 'semente': 6, 'sem_diario': True,
        'perfil': {'nome': 'Pedro Almeida', 'idade': 29, 'sexo': 'Masculino', 'altura': 180,
                   'peso': 76.0, 'alergias': None, 'hist_familiar_diabetes': False, 'medicacoes': None},
        'avaliacoes': [
            (3, 'comportamental', {'bmi': 23.5, 'gen_health': 'Muito boa', 'high_bp': 'Não', 'high_chol': 'Não',
                                   'phys_activity': 'Sim', 'smoker': 'Não'}),
        ],
    },
]

# Últimos 7 dias da Maria, escritos à mão (6 = seis dias atrás, 0 = hoje): a glicemia de jejum cai aos poucos
# com as caminhadas, mas segue acima de 100 mg/dL; há um dia com sede e cansaço e pressão alta no início.
CAMINHADA = {'atividade': 'Caminhada', 'intensidade': 'Moderada'}
DIARIO_MARIA = {
    6: [('glicemia', {'valor': 134, 'momento': 'Jejum'}), ('peso', {'peso_kg': 82.4}), ('sono', {'horas': 6}),
        ('pressao', {'sistolica': 142, 'diastolica': 90})],
    5: [('glicemia', {'valor': 128, 'momento': 'Jejum'}), ('sono', {'horas': 6.5}),
        ('atividade', {**CAMINHADA, 'minutos': 30}), ('glicemia', {'valor': 178, 'momento': '2 horas após refeição'})],
    4: [('glicemia', {'valor': 131, 'momento': 'Jejum'}), ('peso', {'peso_kg': 82.1}), ('sono', {'horas': 7}),
        ('sintomas', {'sintomas': ['Muita sede', 'Cansaço / fraqueza']})],
    3: [('glicemia', {'valor': 122, 'momento': 'Jejum'}), ('sono', {'horas': 5.5}),
        ('atividade', {**CAMINHADA, 'minutos': 35}), ('pressao', {'sistolica': 136, 'diastolica': 86})],
    2: [('glicemia', {'valor': 125, 'momento': 'Jejum'}), ('peso', {'peso_kg': 81.9}), ('sono', {'horas': 7}),
        ('atividade', {**CAMINHADA, 'minutos': 40}),
        ('habitos', {'cigarros': 0, 'alcool_doses': 2, 'bebidas_acucaradas_copos': 1})],
    1: [('glicemia', {'valor': 119, 'momento': 'Jejum'}), ('sono', {'horas': 7.5}),
        ('glicemia', {'valor': 152, 'momento': '2 horas após refeição'}),
        *[('refeicao', ('Café da manhã', *a)) for a in CAFE['comum'][:2]],
        *[('refeicao', ('Almoço', *a)) for a in ALMOCO['frango']],
        *[('refeicao', ('Jantar', *a)) for a in JANTAR['leve'][:2]]],
    0: [('glicemia', {'valor': 121, 'momento': 'Jejum'}), ('peso', {'peso_kg': 81.7}), ('sono', {'horas': 7}),
        ('atividade', {**CAMINHADA, 'minutos': 30}), ('pressao', {'sistolica': 130, 'diastolica': 84}),
        ('habitos', {'cigarros': 0, 'alcool_doses': 0, 'bebidas_acucaradas_copos': 0}),
        *[('refeicao', ('Café da manhã', *a)) for a in CAFE['leve'][:2]],
        *[('refeicao', ('Almoço', *a)) for a in ALMOCO['saudavel'][:4]]],
}


# ---------------------------------------------------------------- geração ----

_TACO = None


def _alimento(refeicao: str, nome: str, medida: str, gramas: float) -> dict:
    """Item de refeição no mesmo formato que o diário grava, com os nutrientes da TACO"""
    global _TACO
    if _TACO is None:
        _TACO = pd.read_csv(alimentos.ARQUIVO_TACO, encoding='utf-8').set_index('descricao')
    por_100g = alimentos.nutrientes_taco(_TACO.loc[nome])
    return {'refeicao': refeicao, 'alimento': nome, 'fonte': 'TACO', 'medida': medida, 'quantidade_g': gramas,
            **alimentos.calcular_porcao(por_100g, gramas),
            'incompleto': any(por_100g.get(k) is None for k in ('kcal', 'carboidratos_g'))}


def _tendencia(inicio: float, fim: float, dias_atras: int) -> float:
    return inicio + (fim - inicio) * (DIAS - 1 - dias_atras) / (DIAS - 1)


def _peso_em(p: dict, dias_atras: int) -> float:
    return round(_tendencia(p['peso'][0], p['peso'][1], dias_atras), 1)


def gerar_diario(p: dict) -> list:
    """Lista de (dias atrás, tipo, dados) do paciente, do mais antigo para hoje"""
    if p.get('sem_diario'):
        return []
    rng = random.Random(p['semente'])
    altura_m = p['perfil']['altura'] / 100
    escritos = DIARIO_MARIA if p['email'] == 'paciente.demo@example.com' else {}
    extras = {}
    for dias_atras, tipo, dados in p.get('extras', []):
        extras.setdefault(dias_atras, []).append((tipo, dados))

    registros = []
    for d in range(DIAS - 1, -1, -1):
        if d in escritos:
            dia = escritos[d]
        elif rng.random() > p.get('p_dia', 1.0):
            dia = []
        else:
            dia = []
            ini, fim, dp, prob = p['jejum']
            if rng.random() < prob:
                dia.append(('glicemia', {'valor': round(rng.gauss(_tendencia(ini, fim, d), dp)), 'momento': 'Jejum'}))
            ini, fim, dp, prob = p['pos']
            if rng.random() < prob:
                dia.append(('glicemia', {'valor': round(rng.gauss(_tendencia(ini, fim, d), dp)),
                                         'momento': '2 horas após refeição'}))
            if d % p['peso'][2] == 0:
                dia.append(('peso', {'peso_kg': round(_peso_em(p, d) + rng.gauss(0, 0.3), 1)}))
            sis_i, sis_f, dia_i, dia_f, dp, prob = p['pa']
            if rng.random() < prob:
                dia.append(('pressao', {'sistolica': round(rng.gauss(_tendencia(sis_i, sis_f, d), dp)),
                                        'diastolica': round(rng.gauss(_tendencia(dia_i, dia_f, d), dp * 0.7))}))
            media, dp, prob = p['sono']
            if rng.random() < prob:
                dia.append(('sono', {'horas': round(min(10, max(3.5, rng.gauss(media, dp))) * 2) / 2}))
            p_ini, p_fim, tipos, minimo, maximo, intensidades = p['atividade']
            if rng.random() < _tendencia(p_ini, p_fim, d):
                dia.append(('atividade', {'atividade': rng.choice(tipos), 'minutos': rng.randrange(minimo, maximo + 1, 5),
                                          'intensidade': rng.choice(intensidades)}))
            if 'habitos' in p and rng.random() < p['habitos'][0]:
                _, alcool, cig_min, cig_max, bebidas = p['habitos']
                dia.append(('habitos', {'cigarros': rng.randint(cig_min, cig_max), 'alcool_doses': rng.randint(0, alcool),
                                        'bebidas_acucaradas_copos': rng.randint(0, bebidas)}))
            if 'sintomas' in p and rng.random() < p['sintomas'][0]:
                lista = p['sintomas'][1]
                dia.append(('sintomas', {'sintomas': rng.sample(lista, rng.randint(1, min(3, len(lista))))}))
            prob, cafes, almocos, lanches, jantares = p['refeicoes']
            if rng.random() < prob:
                escolhas = [('Café da manhã', CAFE[rng.choice(cafes)]), ('Almoço', ALMOCO[rng.choice(almocos)])]
                if rng.random() < 0.5:
                    escolhas.append(('Lanche da tarde', LANCHE[rng.choice(lanches)]))
                escolhas.append(('Jantar', JANTAR[rng.choice(jantares)]))
                dia += [('refeicao', (refeicao, *item)) for refeicao, itens in escolhas for item in itens]
        for tipo, dados in dia + extras.get(d, []):
            if tipo == 'refeicao':
                dados = _alimento(*dados)
            elif tipo == 'peso':
                dados = {**dados, 'imc': round(dados['peso_kg'] / altura_m ** 2, 1)}
            registros.append((d, tipo, dados))
    return registros


_MODELOS = {}


def calcular_avaliacao(p: dict, modelo: str, entradas: dict) -> tuple:
    """(dados_input como o app grava, resultado, probabilidade) usando os modelos do app"""
    if modelo not in _MODELOS:
        _MODELOS[modelo] = modelos.carregar_modelo(f'modelo_{modelo}')
    m, meta = _MODELOS[modelo]
    idade, sexo = p['perfil']['idade'], p['perfil']['sexo']
    if modelo == 'clinico':
        prob = modelos.prever_probabilidade(m, meta, {
            'Pregnancies': entradas['pregnancies'], 'Glucose': entradas['glucose'],
            'BloodPressure': entradas['blood_pressure'], 'SkinThickness': entradas['skin_thickness'],
            'Insulin': entradas['insulin'], 'BMI': entradas['bmi'],
            'DiabetesPedigreeFunction': entradas['pedigree'], 'Age': idade})
        salvo = {'glucose': entradas['glucose'], 'bmi': entradas['bmi'], 'age': idade, 'sex': sexo,
                 'insulin': entradas['insulin'], 'blood_pressure': entradas['blood_pressure'],
                 'skin_thickness': entradas['skin_thickness'], 'pregnancies': entradas['pregnancies'],
                 'pedigree': entradas['pedigree']}
    else:
        saude = ["Excelente", "Muito boa", "Boa", "Razoável", "Ruim"]
        prob = modelos.prever_probabilidade(m, meta, {
            'HighBP': int(entradas['high_bp'] == 'Sim'), 'HighChol': int(entradas['high_chol'] == 'Sim'),
            'BMI': entradas['bmi'], 'Smoker': int(entradas['smoker'] == 'Sim'),
            'PhysActivity': int(entradas['phys_activity'] == 'Sim'),
            'GenHlth': saude.index(entradas['gen_health']) + 1,
            'Age': modelos.faixa_idade_brfss(idade), 'Sex': int(sexo == 'Masculino')})
        salvo = {'age': idade, 'sex': sexo, **entradas}
    return salvo, int(prob >= meta['threshold']), prob


def _momento(dia: date, hora: int, minuto: int = 0) -> str:
    return datetime.combine(dia, time(hora, minuto), FUSO_BR).isoformat()


# Horário de cada registro do diário demo, para a lista do dia ficar realista (café às 7h30, e não às 20h)
HORA_REFEICAO = {"Café da manhã": (7, 30), "Lanche da manhã": (10, 0), "Almoço": (12, 30),
                 "Lanche da tarde": (16, 0), "Jantar": (19, 30), "Ceia": (22, 0)}
HORA_TIPO = {'sono': (7, 0), 'peso': (7, 10), 'pressao': (8, 0), 'atividade': (18, 0),
             'sintomas': (15, 0), 'habitos': (21, 30)}


def _hora_registro(tipo: str, dados: dict) -> tuple:
    if tipo == 'refeicao':
        return HORA_REFEICAO.get(dados.get('refeicao'), (12, 0))
    if tipo == 'glicemia':
        return {'Jejum': (6, 50), 'Antes de refeição': (12, 15), '2 horas após refeição': (14, 30),
                'Antes de dormir': (22, 30)}.get(
            dados.get('momento'), (11, 0))
    return HORA_TIPO.get(tipo, (12, 0))


def montar_paciente(p: dict, paciente_id: str, hoje: date):
    """(perfil completo, linhas de predicoes, linhas de diario_registros)"""
    diario = gerar_diario(p)
    perfil = {'tipo_conta': 'paciente', 'crm': None, 'crm_uf': None, **p['perfil']}
    pesos = [dados['peso_kg'] for _, tipo, dados in diario if tipo == 'peso']
    if pesos:
        perfil['peso'] = pesos[-1]
    if perfil.get('peso'):
        perfil['imc'] = round(perfil['peso'] / (perfil['altura'] / 100) ** 2, 1)

    predicoes = []
    for dias, modelo, entradas in p['avaliacoes']:
        salvo, resultado, prob = calcular_avaliacao(p, modelo, entradas)
        predicoes.append({
            'user_id': paciente_id, 'tipo_modelo': modelo,
            # o app grava as entradas como texto JSON (json.dumps), então fazemos igual
            'dados_input': json.dumps(salvo, ensure_ascii=False), 'resultado': resultado,
            'probabilidade': prob, 'session_id': 'demo',
            'created_at': _momento(hoje - timedelta(days=dias), 10 + dias % 9, 30)})

    linhas = []
    usados = {}
    for d, tipo, dados in diario:
        hora, minuto = _hora_registro(tipo, dados)
        # itens do mesmo horário (os alimentos de uma refeição) ficam um minuto depois do outro, na ordem gerada
        chave = (d, hora, minuto)
        extra = usados.get(chave, 0)
        usados[chave] = extra + 1
        linhas.append({'user_id': paciente_id, 'data': (hoje - timedelta(days=d)).isoformat(), 'tipo': tipo,
                       'dados': dados, 'created_at': _momento(hoje - timedelta(days=d), hora, minuto + extra)})
    return perfil, predicoes, linhas


# ------------------------------------------------------------------ banco ----

def _achar_usuario(admin, email: str):
    pagina = 1
    while True:
        usuarios = admin.list_users(page=pagina, per_page=1000)
        for u in usuarios:
            if (u.email or '').lower() == email:
                return u
        if len(usuarios) < 1000:
            return None
        pagina += 1


def garantir_conta(admin, email: str, meta: dict, senha: str) -> str:
    """Cria a conta confirmada ou atualiza a existente; devolve o id"""
    # Contas fictícias já entram com o termo aceito, para a demonstração não parar na tela de privacidade
    meta = {**meta, 'consentimento_versao': VERSAO_TERMO,
            'consentimento_em': datetime.now(timezone.utc).isoformat()}
    atributos = {'user_metadata': meta, 'email_confirm': True}
    if senha:
        atributos['password'] = senha
    existente = _achar_usuario(admin, email)
    if existente:
        admin.update_user_by_id(existente.id, atributos)
        print(f"  conta existente: {email}")
        return existente.id
    atributos.setdefault('password', secrets.token_urlsafe(24))
    novo = admin.create_user({'email': email, **atributos})
    print(f"  conta criada:    {email}" + ("" if senha else " (senha aleatória: defina DEMO_SENHA para entrar com ela)"))
    return novo.user.id


def _meta_paciente(p: dict) -> dict:
    return {'nome': p['perfil']['nome'], 'tipo_conta': 'paciente', 'crm': '', 'crm_uf': ''}


def simular(hoje: date):
    print(f"Simulação (hoje = {hoje:%d/%m/%Y}), sem conectar ao banco:")
    for p in PACIENTES:
        perfil, predicoes, linhas = montar_paciente(p, '<id>', hoje)
        jejum = [l['dados']['valor'] for l in linhas if l['tipo'] == 'glicemia' and l['dados']['momento'] == 'Jejum']
        riscos = ", ".join(f"{x['tipo_modelo'][:5]} {x['probabilidade']:.0%}{'*' if x['resultado'] else ''}"
                           for x in predicoes)
        print(f"  {perfil['nome']:<36} {len(linhas):>3} registros  "
              f"jejum médio {sum(jejum) / len(jejum) if jejum else 0:>5.0f}  IMC {perfil.get('imc') or '-'}  "
              f"avaliações: {riscos}")
    print("  (* = risco elevado, acima do limiar do modelo)")


def main():
    load_dotenv()
    hoje = datetime.now(FUSO_BR).date()
    if '--simular' in sys.argv:
        simular(hoje)
        return

    url = os.getenv('SUPABASE_URL')
    chave = os.getenv('SUPABASE_SERVICE_ROLE_KEY')
    if not url or not chave:
        sys.exit('Defina SUPABASE_URL e SUPABASE_SERVICE_ROLE_KEY (Supabase > Project Settings > API Keys).')

    from supabase import create_client
    db = create_client(url.strip(), chave.strip())
    senha = (os.getenv('DEMO_SENHA') or '').strip()

    print('Contas:')
    medico_id = garantir_conta(db.auth.admin, MEDICO['email'], MEDICO['meta'], senha)
    ids = {p['email']: garantir_conta(db.auth.admin, p['email'], _meta_paciente(p), senha) for p in PACIENTES}
    todos = [medico_id, *ids.values()]

    print('Apagando dados antigos das contas demo...')
    for tabela in ('predicoes', 'diario_registros', 'produtos_usuario'):
        db.table(tabela).delete().in_('user_id', todos).execute()
    for coluna in ('paciente_id', 'medico_id'):
        db.table('compartilhamentos').delete().in_(coluna, todos).execute()

    # O perfil nasce pelo gatilho on_auth_user_created; upsert cobre o caso de ele não existir
    db.table('user_profiles').upsert({'id': medico_id, **MEDICO['perfil']}).execute()
    total_pred = total_diario = 0
    for p in PACIENTES:
        pid = ids[p['email']]
        perfil, predicoes, linhas = montar_paciente(p, pid, hoje)
        db.table('user_profiles').upsert({'id': pid, **perfil}).execute()
        if predicoes:
            db.table('predicoes').insert(predicoes).execute()
        for i in range(0, len(linhas), 500):
            db.table('diario_registros').insert(linhas[i:i + 500]).execute()
        db.table('compartilhamentos').insert({'paciente_id': pid, 'medico_id': medico_id}).execute()
        total_pred += len(predicoes)
        total_diario += len(linhas)

    print(f"Pronto: {len(PACIENTES)} pacientes compartilhados com o médico, {total_pred} avaliações e "
          f"{total_diario} registros no diário ({hoje - timedelta(days=DIAS - 1):%d/%m} a {hoje:%d/%m}).")


if __name__ == '__main__':
    main()
