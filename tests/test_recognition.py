import sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from app.services import libras_model as model
from app.services.libras_features import sequence_to_vector
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from download_minds import select_rows

class ControlledClassifier:
    classes_ = np.array(['Banheiro','Vacina'])
    def __init__(self,p): self.p=p
    def predict_proba(self,X): return np.array([self.p])

class RecognitionTests(unittest.TestCase):
    def test_balanced_selection(self):
        rows=[{'class':c,'user_id':s,'video_id':f'{c}-{s}-{i}.mp4'} for c in ['Banheiro','Vacina'] for s in ['1','2','3'] for i in range(3)]
        result=select_rows(rows,['Banheiro','Vacina'],3,2)
        self.assertEqual(len(result),12)
        self.assertEqual(len({x['user_id'] for x in result}),3)
    def test_features_shape(self):
        self.assertEqual(sequence_to_vector([{'hands':[]}]*10).shape,(32*134,))
    def test_model_contract(self):
        # Artificial landmarks + controlled classifier test the decision path only, not recognition accuracy.
        frames=[{'hands':[{'handedness':'Right','landmarks':[{'x':i*.01,'y':i*.02,'z':0} for i in range(21)]}]} for _ in range(20)]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'words.joblib').touch()
            with patch.object(model,'MODEL_DIR',root),patch.object(model,'load_model',return_value={'model':ControlledClassifier([.9,.1]),'frames':32}):
                self.assertEqual(model.predict('words',frames)['label'],'Banheiro')
                self.assertFalse(model.predict('words',[{'hands':[]}]*20)['accepted'])
            with patch.object(model,'MODEL_DIR',root),patch.object(model,'load_model',return_value={'model':ControlledClassifier([.51,.49]),'frames':32}):
                self.assertFalse(model.predict('words',frames)['accepted'])

    def test_bundled_word_vocabulary(self):
        path = Path(__file__).resolve().parents[1] / 'models' / 'words.joblib'
        payload = model.load_model(str(path), path.stat().st_mtime_ns)
        self.assertEqual(set(payload['model'].classes_), {
            'Acontecer', 'Aluno', 'Amarelo', 'América', 'Aproveitar',
            'Bala', 'Banco', 'Banheiro', 'Barulho', 'Cinco', 'Conhecer',
            'Espelho', 'Esquina', 'Filho', 'Maçã', 'Medo', 'Ruim',
            'Sapo', 'Vacina', 'Vontade',
        })
        self.assertEqual(payload['model'].n_features_in_, 32 * 134)
        self.assertGreater(payload['threshold'], 0)
        self.assertLessEqual(payload['threshold'], 1)


if __name__=='__main__':unittest.main()
