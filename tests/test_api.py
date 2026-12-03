import unittest
from unittest.mock import AsyncMock, patch
from fastapi import HTTPException
from fastapi.testclient import TestClient
from main import app
from app.security import get_current_user

class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
    def tearDown(self):
        app.dependency_overrides.clear()
        self.client.close()
    def authorize(self):
        app.dependency_overrides[get_current_user]=lambda:{'id':'test-user','token':'test-token','email':'test@example.com','user':{'id':'test-user'}}
    def test_health(self):
        self.assertEqual(self.client.get('/api/health').status_code,200)
    def test_frontend(self):
        r=self.client.get('/')
        self.assertEqual(r.status_code,200)
        self.assertIn('camera-module.js',r.text)
        self.assertEqual(self.client.get('/camera-module.js').status_code,200)
        self.assertEqual(self.client.get('/Logo.png').status_code,200)
    def test_protected(self):
        self.assertEqual(self.client.get('/api/profile/').status_code,401)
        self.assertEqual(self.client.get('/api/translations/').status_code,401)
    def test_missing_model(self):
        r=self.client.get('/api/recognition/health')
        self.assertEqual(r.status_code,200)
        if not r.json()['models']['words']['ready']:
            self.assertEqual(self.client.post('/api/recognition/predict',json={'mode':'words','frames':[{'hands':[]}]}).status_code,503)
    def test_invalid_landmarks(self):
        self.assertEqual(self.client.post('/api/recognition/predict',json={'mode':'words','frames':[{'hands':[{'landmarks':[]}]}]}).status_code,422)
    def test_resend_confirmation_uses_signup_and_configured_redirect(self):
        with patch('app.routes.auth.FRONTEND_URL', 'https://haven.example.com'), patch(
            'app.routes.auth.supabase_request', new_callable=AsyncMock
        ) as request:
            r = self.client.post('/api/auth/resend-confirmation', json={
                'email': 'aluno@example.com', 'redirect_to': 'https://ignored.example.com',
            })
            self.assertEqual(r.status_code, 200)
            self.assertIn('Se houver', r.json()['message'])
            request.assert_awaited_once_with(
                'POST',
                '/auth/v1/resend?redirect_to=https%3A%2F%2Fhaven.example.com%2F%3Fconfirmed%3D1',
                json={'type': 'signup', 'email': 'aluno@example.com'},
            )

    def test_resend_confirmation_handles_rate_limit(self):
        with patch('app.routes.auth.supabase_request', new=AsyncMock(
            side_effect=HTTPException(429, 'provider rate limit')
        )) as request:
            self.assertEqual(self.client.post(
                '/api/auth/resend-confirmation', json={'email': 'invalid'}
            ).status_code, 422)
            request.assert_not_awaited()
            r = self.client.post('/api/auth/resend-confirmation', json={'email': 'aluno@example.com'})
            self.assertEqual(r.status_code, 429)
            self.assertIn('Aguarde', r.json()['detail'])

    def test_auth_refresh(self):
        with patch('app.routes.auth.supabase_request',new=AsyncMock(return_value={'access_token':'test-access','refresh_token':'test-refresh'})) as request:
            response=self.client.post('/api/auth/refresh',json={'refresh_token':'old'})
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.json()['access_token'],'test-access')
            self.assertIn('grant_type=refresh_token',request.call_args.args[1])
    def test_history_payload(self):
        self.authorize()
        row={'id':'test-translation','tipo_traducao':'libras_para_portugues','texto_original':'BANHEIRO','texto_resultado':'BANHEIRO'}
        with patch('app.routes.translations.supabase_request',new=AsyncMock(return_value=[row])) as request:
            r=self.client.post('/api/translations/',json={'tipo':'sign_to_text','texto_entrada':'BANHEIRO','texto_saida':'BANHEIRO'})
            self.assertEqual(r.status_code,201)
            sent=request.call_args.kwargs['json']
            self.assertEqual(sent['tipo_traducao'],'libras_para_portugues')
            self.assertEqual(sent['texto_resultado'],'BANHEIRO')
            self.assertNotIn('texto_saida',sent)
            self.assertEqual(r.json()['translation']['tipo'],'sign_to_text')
    def test_dictionary(self):
        self.authorize()
        row={'id':'test','palavra':'Maçã','slug':'maca','fonte':'Fonte de teste','videos_sinais':[{'url_video':'https://example.com/test.mp4','status':'publicado','principal':True,'ordem':1}]}
        with patch('app.services.libras.supabase_request',new=AsyncMock(return_value=[row])):
            r=self.client.post('/api/translations/text-to-sign',json={'texto':'maçã, inexistente!'})
            self.assertEqual(r.status_code,200)
            words=r.json()['translation']['palavras']
            self.assertTrue(words[0]['sinal_disponivel'])
            self.assertFalse(words[1]['sinal_disponivel'])
    def test_preferences_columns(self):
        self.authorize()
        with patch('app.routes.preferences.supabase_request',new=AsyncMock(return_value=[{'idioma_interface':'pt-BR','notificacoes_ativas':True}])) as request:
            self.assertEqual(self.client.get('/api/preferences/').status_code,200)
            self.assertNotIn('tamanho_texto',request.call_args.kwargs['params']['select'])
    def test_progress_payload(self):
        self.authorize()
        with patch('app.routes.lessons.supabase_request',new=AsyncMock(side_effect=[[{'id':'lesson-test'}],[]])), patch('app.routes.progress.supabase_request',new=AsyncMock(return_value=[{'id':'p','concluida':True}])) as request:
            r=self.client.put('/api/progress/lesson-test',json={'concluida':True})
            self.assertEqual(r.status_code,200)
            self.assertEqual(request.call_args.kwargs['json']['percentual_concluido'],100)
            self.assertNotIn('pontuacao',request.call_args.kwargs['json'])
    def test_user_scope(self):
        self.authorize()
        with patch('app.routes.translations.supabase_request',new=AsyncMock(return_value=None)) as request:
            self.assertEqual(self.client.delete('/api/translations/item-id').status_code,200)
            self.assertEqual(request.call_args.kwargs['params']['usuario_id'],'eq.test-user')

    def test_activities_flow(self):
        self.authorize()
        lid='11111111-1111-4111-8111-111111111111'; eid='22222222-2222-4222-8222-222222222222'
        exercise={'id':eid,'titulo':'Teste','tipo':'multipla_escolha','pergunta':'Qual palavra?','conteudo':{'opcoes':['Casa','Roupa']},'resposta_correta':{'resposta':'Casa'},'pontos':10}
        with patch('app.routes.lessons.supabase_request',new=AsyncMock(side_effect=[[{'id':lid}],[exercise]])):
            response=self.client.get('/api/lessons/'+lid+'/activities')
            self.assertEqual(response.status_code,200)
            self.assertNotIn('resposta_correta',response.json()['exercises'][0])
        with patch('app.routes.lessons.supabase_request',new=AsyncMock(side_effect=[[{'id':lid}],[exercise],None,[],None])) as mock:
            response=self.client.post('/api/lessons/'+lid+'/activities',json={'answers':{eid:'Casa'}})
            self.assertEqual(response.status_code,200,response.text)
            self.assertTrue(response.json()['aprovado'])
            self.assertEqual(mock.call_args_list[2].kwargs['json'][0]['usuario_id'],'test-user')
            self.assertTrue(mock.call_args_list[4].kwargs['json']['concluida'])
        with patch('app.routes.lessons.supabase_request',new=AsyncMock(side_effect=[[{'id':lid}],[exercise],None,[],None])):
            response=self.client.post('/api/lessons/'+lid+'/activities',json={'answers':{eid:'Roupa'}})
            self.assertEqual(response.status_code,200)
            self.assertFalse(response.json()['aprovado'])
        with patch('app.routes.lessons.supabase_request',new=AsyncMock(side_effect=[[{'id':lid}],[exercise]])):
            self.assertEqual(self.client.put('/api/progress/'+lid,json={'concluida':True}).status_code,409)
    def test_phrase(self):
        self.authorize()
        row={'id':'test','palavra':'Bom dia','slug':'bom-dia','referencia_url':'https://example.com/sign','videos_sinais':[]}
        with patch('app.services.libras.supabase_request',new=AsyncMock(return_value=[row])):
            r=self.client.post('/api/translations/text-to-sign',json={'texto':'Bom dia!'})
            self.assertEqual(r.status_code,200)
            self.assertEqual(len(r.json()['translation']['palavras']),1)
            self.assertTrue(r.json()['translation']['palavras'][0]['sinal_disponivel'])
    def test_theme(self):
        self.authorize()
        with patch('app.routes.preferences.supabase_request',new=AsyncMock(return_value=[{'tema':'dark'}])) as mock:
            response=self.client.patch('/api/preferences/',json={'tema':'dark'})
            self.assertEqual(response.status_code,200)
            self.assertEqual(mock.call_args.kwargs['json']['tema'],'dark')
            self.assertEqual(self.client.patch('/api/preferences/',json={'tema':'bad'}).status_code,422)

if __name__=='__main__': unittest.main()
