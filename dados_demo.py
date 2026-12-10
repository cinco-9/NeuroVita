# -*- coding: utf-8 -*-
"""
DADOS DE DEMONSTRAÇÃO

Cria (ou recria) duas contas fictícias para testar e apresentar o app:
  - paciente.demo@example.com  Maria Silva, 52 anos, com avaliações de risco e 7 dias de diário
  - medico.demo@example.com    Dr. João Pereira, com acesso compartilhado à paciente

As datas são relativas ao dia em que o script roda: o diário cobre os últimos 7 dias e as
avaliações ficam a 19, 8 e 1 dia atrás, para o painel do médico sempre mostrar dados recentes.
Rodar de novo apaga os dados das duas contas demo e grava tudo outra vez; outras contas não são tocadas.

Uso (precisa da chave service_role, que ignora o RLS; nunca a coloque no app nem no Git):
    SUPABASE_URL=...  SUPABASE_SERVICE_ROLE_KEY=...  DEMO_SENHA=...  python dados_demo.py
    python dados_demo.py --simular     # só mostra o que seria gravado, sem conectar

As variáveis também podem ficar no .env. DEMO_SENHA define a senha das contas; se as contas já
existirem e DEMO_SENHA não for informada, a senha atual é mantida.
"""

import json
import os
import sys
from datetime import date, datetime, time, timedelta, timezone

from dotenv import load_dotenv

FUSO_BR = timezone(timedelta(hours=-3))  # Brasília, sem horário de verão desde 2019

PACIENTE = {
    'email': 'paciente.demo@example.com',
    'meta': {'nome': 'Maria Silva (demonstração)', 'tipo_conta': 'paciente', 'crm': '', 'crm_uf': ''},
    'perfil': {
        'nome': 'Maria Silva (demonstração)', 'idade': 52, 'sexo': 'Feminino',
        'altura': 162, 'peso': 81.7, 'imc': 31.1, 'alergias': 'Nenhuma conhecida',
        'hist_familiar_diabetes': True, 'medicacoes': 'Losartana 50 mg (1x ao dia)',
        'tipo_conta': 'paciente', 'crm': None, 'crm_uf': None,
    },
}

MEDICO = {
    'email': 'medico.demo@example.com',
    'meta': {'nome': 'Dr. João Pereira (demonstração)', 'tipo_conta': 'medico', 'crm': '123456', 'crm_uf': 'SP'},
    'perfil': {
        'nome': 'Dr. João Pereira (demonstração)', 'idade': 45, 'sexo': 'Masculino',
        'tipo_conta': 'medico', 'crm': '123456', 'crm_uf': 'SP',
    },
}

# (dias atrás, modelo, entradas, resultado, probabilidade)
# Valores copiados das avaliações demo que estavam no banco em 09/12/2026.
AVALIACOES = [
    (19, 'comportamental', {'age': 52, 'sex': 'Feminino', 'bmi': 31.6, 'gen_health': 'Razoável',
                            'high_bp': 'Sim', 'high_chol': 'Sim', 'phys_activity': 'Não', 'smoker': 'Não'},
     1, 0.42747950553894),
    (8, 'clinico', {'glucose': 138, 'bmi': 31.4, 'age': 52, 'insulin': 0, 'blood_pressure': 86},
     1, 0.548125256008679),
    (1, 'clinico', {'glucose': 126, 'bmi': 31.2, 'age': 52, 'insulin': 0, 'blood_pressure': 84},
     1, 0.471400336880864),
]


def _alimento(refeicao, alimento, medida, quantidade_g, kcal, carboidratos_g, proteinas_g,
              gorduras_g, fibra_g, sodio_mg):
    """Item de refeição no formato que o diário grava (valores da tabela TACO)."""
    return ('refeicao', {
        'refeicao': refeicao, 'alimento': alimento, 'fonte': 'TACO', 'medida': medida,
        'quantidade_g': quantidade_g, 'kcal': kcal, 'carboidratos_g': carboidratos_g,
        'acucares_g': 0, 'proteinas_g': proteinas_g, 'gorduras_g': gorduras_g,
        'fibra_g': fibra_g, 'sodio_mg': sodio_mg, 'incompleto': False,
    })


CAMINHADA = {'atividade': 'Caminhada', 'intensidade': 'Moderada'}

# Diário por dia: 6 = seis dias atrás, 0 = hoje. A glicemia de jejum cai aos poucos com as
# caminhadas, mas segue acima de 100 mg/dL; há um dia com sede e cansaço e pressão alta no início.
DIARIO = {
    6: [
        ('glicemia', {'valor': 134, 'momento': 'Jejum'}),
        ('peso', {'peso_kg': 82.4, 'imc': 31.4}),
        ('sono', {'horas': 6}),
        ('pressao', {'sistolica': 142, 'diastolica': 90}),
    ],
    5: [
        ('glicemia', {'valor': 128, 'momento': 'Jejum'}),
        ('sono', {'horas': 6.5}),
        ('atividade', {**CAMINHADA, 'minutos': 30}),
        ('glicemia', {'valor': 178, 'momento': '2 horas após refeição'}),
    ],
    4: [
        ('glicemia', {'valor': 131, 'momento': 'Jejum'}),
        ('peso', {'peso_kg': 82.1, 'imc': 31.3}),
        ('sono', {'horas': 7}),
        ('sintomas', {'sintomas': ['Muita sede', 'Cansaço / fraqueza']}),
    ],
    3: [
        ('glicemia', {'valor': 122, 'momento': 'Jejum'}),
        ('sono', {'horas': 5.5}),
        ('atividade', {**CAMINHADA, 'minutos': 35}),
        ('pressao', {'sistolica': 136, 'diastolica': 86}),
    ],
    2: [
        ('glicemia', {'valor': 125, 'momento': 'Jejum'}),
        ('peso', {'peso_kg': 81.9, 'imc': 31.2}),
        ('sono', {'horas': 7}),
        ('atividade', {**CAMINHADA, 'minutos': 40}),
        ('habitos', {'cigarros': 0, 'alcool_doses': 2, 'bebidas_acucaradas_copos': 1}),
    ],
    1: [
        ('glicemia', {'valor': 119, 'momento': 'Jejum'}),
        ('sono', {'horas': 7.5}),
        ('glicemia', {'valor': 152, 'momento': '2 horas após refeição'}),
        _alimento('Café da manhã', 'Pão, trigo, francês', '1 unidade', 50, 149.9, 29.3, 4, 1.6, 1.2, 323.8),
        _alimento('Café da manhã', 'Café, infusão 10%', '1 xícara', 100, 9.1, 1.5, 0.7, 0.1, 0, 1),
        _alimento('Almoço', 'Arroz, tipo 1, cozido', '6 colheres de sopa', 150, 192.4, 42.1, 3.8, 0.3, 2.3, 1.8),
        _alimento('Almoço', 'Feijão, carioca, cozido', '1 concha', 140, 107, 19, 6.7, 0.8, 11.9, 2.5),
        _alimento('Almoço', 'Frango, peito, sem pele, grelhado', '1 filé', 120, 191, 0, 38.4, 3, 0, 60.3),
        _alimento('Jantar', 'Arroz, tipo 1, cozido', '4 colheres de sopa', 100, 128.3, 28.1, 2.5, 0.2, 1.6, 1.2),
        _alimento('Jantar', 'Ovo, de galinha, inteiro, cozido/10minutos', '2 unidades', 100, 145.7, 0.6,
                  13.3, 9.5, 0, 145.9),
    ],
    0: [
        ('glicemia', {'valor': 121, 'momento': 'Jejum'}),
        ('peso', {'peso_kg': 81.7, 'imc': 31.1}),
        ('sono', {'horas': 7}),
        ('atividade', {**CAMINHADA, 'minutos': 30}),
        ('pressao', {'sistolica': 130, 'diastolica': 84}),
        ('habitos', {'cigarros': 0, 'alcool_doses': 0, 'bebidas_acucaradas_copos': 0}),
        _alimento('Café da manhã', 'Pão, trigo, forma, integral', '2 fatias', 50, 126.6, 25, 4.7, 1.8, 3.4, 253.1),
        _alimento('Café da manhã', 'Mamão, Formosa, cru', '1 fatia', 150, 68, 17.3, 1.2, 0.2, 2.7, 4.9),
        _alimento('Almoço', 'Arroz, integral, cozido', '5 colheres de sopa', 120, 148.2, 31, 3.1, 1.2, 3.3, 1.5),
        _alimento('Almoço', 'Feijão, carioca, cozido', '1 concha', 140, 107, 19, 6.7, 0.8, 11.9, 2.5),
        _alimento('Almoço', 'Alface, crespa, crua', '1 prato de sobremesa', 40, 4.3, 0.7, 0.5, 0.1, 0.7, 1.4),
        _alimento('Almoço', 'Frango, peito, sem pele, grelhado', '1 filé', 120, 191, 0, 38.4, 3, 0, 60.3),
    ],
}


def _momento(dia: date, hora: int, minuto: int = 0) -> str:
    return datetime.combine(dia, time(hora, minuto), FUSO_BR).isoformat()


def montar_registros(paciente_id: str, hoje: date):
    """Linhas de predicoes e diario_registros da paciente, com datas relativas a hoje."""
    predicoes = [{
        'user_id': paciente_id, 'tipo_modelo': modelo,
        # o app grava as entradas como texto JSON (json.dumps), então fazemos igual
        'dados_input': json.dumps(entradas, ensure_ascii=False),
        'resultado': resultado, 'probabilidade': prob, 'session_id': 'demo',
        'created_at': _momento(hoje - timedelta(days=dias), 14, 30),
    } for dias, modelo, entradas, resultado, prob in AVALIACOES]

    diario = []
    for dias, itens in sorted(DIARIO.items(), reverse=True):
        dia = hoje - timedelta(days=dias)
        for tipo, dados in itens:
            diario.append({'user_id': paciente_id, 'data': dia.isoformat(), 'tipo': tipo,
                           'dados': dados, 'created_at': _momento(dia, 20)})
    return predicoes, diario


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


def garantir_conta(admin, conta: dict, senha: str) -> str:
    """Cria a conta confirmada ou atualiza a existente; devolve o id."""
    atributos = {'user_metadata': conta['meta'], 'email_confirm': True}
    if senha:
        atributos['password'] = senha
    existente = _achar_usuario(admin, conta['email'])
    if existente:
        admin.update_user_by_id(existente.id, atributos)
        print(f"  conta existente: {conta['email']}")
        return existente.id
    if not senha:
        sys.exit(f"Defina DEMO_SENHA para criar a conta {conta['email']}.")
    novo = admin.create_user({'email': conta['email'], **atributos})
    print(f"  conta criada:    {conta['email']}")
    return novo.user.id


def main():
    load_dotenv()
    hoje = datetime.now(FUSO_BR).date()

    if '--simular' in sys.argv:
        predicoes, diario = montar_registros('<id da paciente>', hoje)
        print(f"Simulação (hoje = {hoje:%d/%m/%Y}): {len(predicoes)} avaliações, "
              f"{len(diario)} registros no diário de {diario[0]['data']} a {diario[-1]['data']}.")
        for p in predicoes:
            print(f"  {p['created_at'][:10]}  {p['tipo_modelo']:<15} {p['probabilidade']:.1%}")
        return

    url = os.getenv('SUPABASE_URL')
    chave = os.getenv('SUPABASE_SERVICE_ROLE_KEY')
    if not url or not chave:
        sys.exit('Defina SUPABASE_URL e SUPABASE_SERVICE_ROLE_KEY (Supabase > Project Settings > API Keys).')

    from supabase import create_client
    db = create_client(url.strip(), chave.strip())
    senha = (os.getenv('DEMO_SENHA') or '').strip()

    print('Contas:')
    paciente_id = garantir_conta(db.auth.admin, PACIENTE, senha)
    medico_id = garantir_conta(db.auth.admin, MEDICO, senha)

    # O perfil nasce pelo gatilho on_auth_user_created; upsert cobre o caso de ele não existir
    db.table('user_profiles').upsert({'id': paciente_id, **PACIENTE['perfil']}).execute()
    db.table('user_profiles').upsert({'id': medico_id, **MEDICO['perfil']}).execute()

    print('Apagando dados antigos das contas demo...')
    for tabela in ('predicoes', 'diario_registros', 'produtos_usuario'):
        db.table(tabela).delete().in_('user_id', [paciente_id, medico_id]).execute()
    for coluna in ('paciente_id', 'medico_id'):
        db.table('compartilhamentos').delete().in_(coluna, [paciente_id, medico_id]).execute()

    predicoes, diario = montar_registros(paciente_id, hoje)
    db.table('predicoes').insert(predicoes).execute()
    db.table('diario_registros').insert(diario).execute()
    db.table('compartilhamentos').insert({'paciente_id': paciente_id, 'medico_id': medico_id}).execute()

    print(f"Pronto: {len(predicoes)} avaliações, {len(diario)} registros no diário "
          f"({diario[0]['data']} a {diario[-1]['data']}) e a paciente compartilhada com o médico.")


if __name__ == '__main__':
    main()
