# -*- coding: utf-8 -*-
"""
MÓDULO SUPABASE - INTEGRAÇÃO COM BANCO DE DADOS
Gerencia conexão e operações com Supabase
"""

import os
from datetime import datetime
from typing import Dict, List, Optional
from dotenv import load_dotenv
from supabase import create_client, Client
import copy
import json
import time

# Carregar variáveis de ambiente
load_dotenv()

# Leituras guardadas na sessão: cada clique no Streamlit roda a página de novo, e sem isso cada rerun
# repetia as mesmas consultas (no painel do médico, três por paciente). Escritas da própria sessão
# invalidam o que mudou; o que outra pessoa grava aparece em até TTL_LEITURAS segundos.
TTL_LEITURAS = 60


def _cache_sessao():
    """Dicionário de cache da sessão, ou None fora do app (scripts como dados_demo.py)"""
    try:
        from streamlit import runtime
        if not runtime.exists():
            return None
        import streamlit as st
        return st.session_state.setdefault('_cache_leituras', {})
    except Exception:
        return None


def ler_em_cache(chave: tuple, consulta, ttl: int = TTL_LEITURAS):
    """Devolve o resultado de consulta(), reaproveitando o da mesma chave por até ttl segundos.

    Exceções não são guardadas: a próxima leitura tenta de novo. Devolve uma cópia, para quem
    chama poder alterar a lista sem estragar o cache.
    """
    cache = _cache_sessao()
    if cache is None:
        return consulta()
    guardado = cache.get(chave)
    if guardado is None or time.monotonic() - guardado[0] > ttl:
        guardado = (time.monotonic(), consulta())
        cache[chave] = guardado
    return copy.deepcopy(guardado[1])


def invalidar_cache(*tipos: str):
    """Esquece as leituras dos tipos dados (primeiro item da chave); sem argumentos, esquece todas"""
    cache = _cache_sessao()
    if cache is None:
        return
    for chave in [c for c in cache if not tipos or c[0] in tipos]:
        del cache[chave]


class SupabaseDB:
    """Classe para gerenciar operações com Supabase"""

    def __init__(self):
        self.url = os.getenv('SUPABASE_URL')
        self.key = os.getenv('SUPABASE_KEY')
        self.conectado = bool(self.url and self.key)
        if not self.conectado:
            print("Credenciais do Supabase não configuradas (.env)")

    @property
    def client(self) -> Optional[Client]:
        """Cliente próprio da sessão do Streamlit.

        O cliente do Supabase guarda o login do usuário; um cliente global seria
        compartilhado entre todos os visitantes e misturaria as sessões.
        """
        if not self.conectado:
            return None
        import streamlit as st
        if '_supabase_client' not in st.session_state:
            try:
                st.session_state._supabase_client = create_client(self.url, self.key)
            except Exception as e:
                print(f"Erro ao conectar Supabase: {e}")
                return None
        return st.session_state._supabase_client

    def salvar_predicao(
        self,
        tipo_modelo: str,
        dados_input: Dict,
        resultado: int,
        probabilidade: float,
        session_id: str = None,
        user_agent: str = None,
        user_id: str = None
    ) -> bool:
        """
        Salva uma predição no banco

        Args:
            tipo_modelo: 'clinico' ou 'comportamental'
            dados_input: Dicionário com os dados de entrada
            resultado: 0 (baixo risco) ou 1 (alto risco)
            probabilidade: Probabilidade de diabetes (0.0 a 1.0)
            session_id: ID da sessão do usuário
            user_agent: User agent do navegador
            user_id: ID do usuário logado (UUID); obrigatório

        Returns:
            True se salvou com sucesso, False caso contrário
        """
        if not self.conectado or not self.client:
            return False
        # Avaliação sem dono não é salva (e o banco também recusa, ver privacidade_lgpd.sql)
        if not user_id:
            return False

        try:
            data = {
                'tipo_modelo': tipo_modelo,
                'dados_input': json.dumps(dados_input),
                'resultado': resultado,
                'user_id': user_id,
                'probabilidade': probabilidade,
                'session_id': session_id,
                'user_agent': user_agent
            }

            self.client.table('predicoes').insert(data).execute()
            invalidar_cache('predicoes')
            return True

        except Exception as e:
            print(f"Erro ao salvar predição: {e}")
            return False

    def obter_ultimas_predicoes(
        self,
        limite: int = 10,
        tipo_modelo: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> List[Dict]:
        """
        Obtém as últimas predições do banco

        Args:
            limite: Número máximo de predições a retornar
            tipo_modelo: Filtrar por tipo ('clinico', 'comportamental' ou None para todos)
            user_id: Filtrar por usuário (opcional)

        Returns:
            Lista de predições
        """
        if not self.conectado or not self.client:
            return []

        def consultar():
            query = self.client.table('predicoes').select('*')
            if user_id:
                query = query.eq('user_id', user_id)
            if tipo_modelo:
                query = query.eq('tipo_modelo', tipo_modelo)
            response = query.order('created_at', desc=True).limit(limite).execute()
            # Converter JSON strings de volta para dicts
            return [{**item, 'dados_input': json.loads(item['dados_input'])} for item in response.data]

        try:
            return ler_em_cache(('predicoes', user_id, tipo_modelo, limite), consultar)

        except Exception as e:
            print(f"Erro ao obter predições: {e}")
            return []

    def obter_estatisticas(self) -> Dict:
        """
        Obtém estatísticas das predições

        Returns:
            Dicionário com estatísticas
        """
        if not self.conectado or not self.client:
            return {
                'total': 0,
                'alto_risco': 0,
                'baixo_risco': 0,
                'percent_alto_risco': 0,
                'media_probabilidade': 0,
                'por_tipo': {}
            }

        try:
            # Total de predições
            response = self.client.table('predicoes').select('*', count='exact').execute()
            total = response.count

            # Predições por resultado
            alto_risco = self.client.table('predicoes').select('*', count='exact').eq('resultado', 1).execute().count
            baixo_risco = total - alto_risco

            # Média de probabilidade
            all_data = self.client.table('predicoes').select('probabilidade').execute()
            if all_data.data:
                media_prob = sum(p['probabilidade'] for p in all_data.data) / len(all_data.data)
            else:
                media_prob = 0

            # Por tipo de modelo
            clinico = self.client.table('predicoes').select('*', count='exact').eq('tipo_modelo', 'clinico').execute().count
            comportamental = self.client.table('predicoes').select('*', count='exact').eq('tipo_modelo', 'comportamental').execute().count

            return {
                'total': total,
                'alto_risco': alto_risco,
                'baixo_risco': baixo_risco,
                'percent_alto_risco': (alto_risco / total * 100) if total > 0 else 0,
                'media_probabilidade': media_prob,
                'por_tipo': {
                    'clinico': clinico,
                    'comportamental': comportamental
                }
            }

        except Exception as e:
            print(f"Erro ao obter estatísticas: {e}")
            return {
                'total': 0,
                'alto_risco': 0,
                'baixo_risco': 0,
                'percent_alto_risco': 0,
                'media_probabilidade': 0,
                'por_tipo': {}
            }

    def obter_predicoes_por_data(self, dias: int = 7) -> Dict:
        """
        Obtém contagem de predições por data (últimos N dias)

        Args:
            dias: Número de dias para considerar

        Returns:
            Dicionário com datas e contagens
        """
        if not self.conectado or not self.client:
            return {}

        try:
            from datetime import timedelta
            data_inicio = datetime.now() - timedelta(days=dias)

            response = self.client.table('predicoes').select('created_at').gte('created_at', data_inicio.isoformat()).execute()

            # Agrupar por data
            por_data = {}
            for item in response.data:
                data = datetime.fromisoformat(item['created_at'].replace('Z', '+00:00')).date()
                data_str = data.isoformat()
                por_data[data_str] = por_data.get(data_str, 0) + 1

            return por_data

        except Exception as e:
            print(f"Erro ao obter predições por data: {e}")
            return {}

# Instância global
db = SupabaseDB()
