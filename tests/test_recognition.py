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

    def test_letter_consensus_and_temporal_input(self):
        frames=[{'hands':[{'handedness':'Right','landmarks':[{'x':i*.01,'y':i*.02,'z':0} for i in range(21)]}]} for _ in range(12)]
        class LetterClassifier:
            classes_ = np.array(['A','J'])
            def __init__(self, width, ambiguous=False):
                self.width=width
                self.ambiguous=ambiguous
            def predict_proba(self,X):
                assert X.shape[1] == self.width
                if self.ambiguous:
                    return np.array([[.95,.05] if i%2 else [.05,.95] for i in range(len(X))])
                return np.tile([.05,.95],(len(X),1))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'letters.joblib').touch()
            with patch.object(model,'MODEL_DIR',root),patch.object(model,'load_model',return_value={'model':LetterClassifier(134,True)}):
                self.assertFalse(model.predict('letters',frames)['accepted'])
            with patch.object(model,'MODEL_DIR',root),patch.object(model,'load_model',return_value={'model':LetterClassifier(32*134),'sequence_model':True,'frames':32}):
                self.assertEqual(model.predict('letters',frames)['label'],'J')
                self.assertFalse(model.predict('letters',frames[:4])['accepted'])

if __name__=='__main__':unittest.main()
