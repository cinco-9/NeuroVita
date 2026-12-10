-- =====================================================================
-- Ajustes de segurança e desempenho das regras de acesso (RLS)
-- Aplicado em 2026-12-09
--
-- 1. Funções de trigger SECURITY DEFINER deixam de ser chamáveis pela API
--    (/rest/v1/rpc/...). Os triggers continuam funcionando: o Postgres só
--    confere EXECUTE quando o trigger é criado, não quando dispara.
-- 2. Policies usam (select auth.uid()), avaliado uma vez por consulta em vez
--    de uma vez por linha, e valem só para o papel "authenticated".
-- 3. As duas policies de SELECT em predicoes e user_profiles (dono + médico)
--    viram uma só por tabela.
-- =====================================================================

-- 1. Funções de trigger fora da API ------------------------------------
REVOKE EXECUTE ON FUNCTION public.criar_perfil_novo_usuario() FROM PUBLIC, anon, authenticated;
REVOKE EXECUTE ON FUNCTION public.rls_auto_enable() FROM PUBLIC, anon, authenticated;

-- 2/3. user_profiles ----------------------------------------------------
DROP POLICY IF EXISTS "Users can view own profile" ON public.user_profiles;
DROP POLICY IF EXISTS "Doctors can view shared profiles" ON public.user_profiles;
DROP POLICY IF EXISTS "Users can update own profile" ON public.user_profiles;
DROP POLICY IF EXISTS "Users can insert own profile" ON public.user_profiles;
DROP POLICY IF EXISTS "Users can delete own profile" ON public.user_profiles;

CREATE POLICY "Owner or doctor can view profile" ON public.user_profiles
    FOR SELECT TO authenticated
    USING ((select auth.uid()) = id OR public.e_medico_do_paciente(id));
CREATE POLICY "Users can update own profile" ON public.user_profiles
    FOR UPDATE TO authenticated
    USING ((select auth.uid()) = id)
    WITH CHECK ((select auth.uid()) = id);
CREATE POLICY "Users can insert own profile" ON public.user_profiles
    FOR INSERT TO authenticated
    WITH CHECK ((select auth.uid()) = id);
CREATE POLICY "Users can delete own profile" ON public.user_profiles
    FOR DELETE TO authenticated
    USING ((select auth.uid()) = id);

-- predicoes -------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own predictions" ON public.predicoes;
DROP POLICY IF EXISTS "Doctors can view shared predictions" ON public.predicoes;
DROP POLICY IF EXISTS "Users can insert own predictions" ON public.predicoes;
DROP POLICY IF EXISTS "Users can delete own predictions" ON public.predicoes;

CREATE POLICY "Owner or doctor can view predictions" ON public.predicoes
    FOR SELECT TO authenticated
    USING ((select auth.uid()) = user_id OR public.e_medico_do_paciente(user_id));
CREATE POLICY "Users can insert own predictions" ON public.predicoes
    FOR INSERT TO authenticated
    WITH CHECK ((select auth.uid()) = user_id);
CREATE POLICY "Users can delete own predictions" ON public.predicoes
    FOR DELETE TO authenticated
    USING ((select auth.uid()) = user_id);

-- compartilhamentos -----------------------------------------------------
DROP POLICY IF EXISTS "Participants can view sharing" ON public.compartilhamentos;
DROP POLICY IF EXISTS "Participants can delete sharing" ON public.compartilhamentos;

CREATE POLICY "Participants can view sharing" ON public.compartilhamentos
    FOR SELECT TO authenticated
    USING ((select auth.uid()) = paciente_id OR (select auth.uid()) = medico_id);
CREATE POLICY "Participants can delete sharing" ON public.compartilhamentos
    FOR DELETE TO authenticated
    USING ((select auth.uid()) = paciente_id OR (select auth.uid()) = medico_id);

-- diario_registros ------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own diary" ON public.diario_registros;
DROP POLICY IF EXISTS "Users can insert own diary" ON public.diario_registros;
DROP POLICY IF EXISTS "Users can delete own diary" ON public.diario_registros;

CREATE POLICY "Users can view own diary" ON public.diario_registros
    FOR SELECT TO authenticated
    USING ((select auth.uid()) = user_id OR public.e_medico_do_paciente(user_id));
CREATE POLICY "Users can insert own diary" ON public.diario_registros
    FOR INSERT TO authenticated
    WITH CHECK ((select auth.uid()) = user_id);
CREATE POLICY "Users can delete own diary" ON public.diario_registros
    FOR DELETE TO authenticated
    USING ((select auth.uid()) = user_id);

-- produtos_usuario ------------------------------------------------------
DROP POLICY IF EXISTS "Users manage own products" ON public.produtos_usuario;

CREATE POLICY "Users manage own products" ON public.produtos_usuario
    FOR ALL TO authenticated
    USING ((select auth.uid()) = user_id)
    WITH CHECK ((select auth.uid()) = user_id);
