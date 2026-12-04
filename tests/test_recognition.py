import sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from app.services import libras_model as model
from app.services.libras_features import WORD_FEATURE_COUNTS, frame_to_vector, sequence_to_vector
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from download_minds import select_rows

class ControlledClassifier:
    def __init__(self, classes, probabilities, features):
        self.classes_ = np.array(classes)
        self.probabilities = np.atleast_2d(probabilities)
        self.n_features_in_ = features

    def predict_proba(self, X):
        return np.broadcast_to(self.probabilities, (len(X), len(self.classes_)))


def make_frames(moving=False, side="Right"):
    return [
        {"hands": [{
            "handedness": side,
            "landmarks": [
                {"x": point * 0.01 + (frame * 0.02 if moving else 0),
                 "y": point * 0.02, "z": 0}
                for point in range(21)
            ],
        }]}
        for frame in range(20)
    ]


class RecognitionTests(unittest.TestCase):
    def test_balanced_selection(self):
        rows=[{'class':c,'user_id':s,'video_id':f'{c}-{s}-{i}.mp4'} for c in ['Banheiro','Vacina'] for s in ['1','2','3'] for i in range(3)]
        result=select_rows(rows,['Banheiro','Vacina'],3,2)
        self.assertEqual(len(result),12)
        self.assertEqual(len({x['user_id'] for x in result}),3)
    def test_features_shape(self):
        self.assertEqual(sequence_to_vector([{'hands':[]}]*10).shape,(32*134,))

    def test_words_require_motion_and_margin(self):
        classifier = ControlledClassifier(["Banheiro", "Vacina"], [.9, .1], 32 * 134)
        payload = {"model": classifier, "mode": "words", "feature_version": 1, "frames": 32}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "words.joblib").touch()
            with patch.object(model, "MODEL_DIR", root), patch.object(model, "load_model", return_value=payload):
                for side in ("Left", "Right"):
                    self.assertEqual(model.predict("words", make_frames(True, side))["label"], "Banheiro")
                for frames, reason in (
                    (make_frames(), "insufficient_motion"),
                    ([{"hands": []}] * 20, "insufficient_landmarks"),
                    (make_frames(True)[:7], "insufficient_landmarks"),
                ):
                    result = model.predict("words", frames)
                    self.assertEqual(result["reason"], reason)
                    self.assertFalse(result["accepted"])
                    self.assertIsNone(result["candidate"])
                    self.assertEqual(result["message"], model.UNKNOWN_MESSAGE)
                classifier.probabilities = np.array([[.54, .46]])
                payload["threshold"] = .52
                with patch.dict(model.os.environ, {"HAVEN_RECOGNITION_THRESHOLD": ".52"}):
                    self.assertFalse(model.predict("words", make_frames(True))["accepted"])

    def test_letters_require_agreement_and_compatible_classes(self):
        classifier = ControlledClassifier(["A", "B"], [[.97, .03]] * 15 + [[.2, .8]] * 5, 134)
        payload = {"model": classifier, "mode": "letters", "feature_version": 1}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "letters.joblib").touch()
            with patch.object(model, "MODEL_DIR", root), patch.object(model, "load_model", return_value=payload):
                self.assertFalse(model.predict("letters", make_frames())["accepted"])
                classifier.probabilities = np.array([[.97, .03]])
                self.assertEqual(model.predict("letters", make_frames())["label"], "A")
                payload["classes"] = ["B", "A"]
                with self.assertRaises(model.IncompatibleModelError):
                    model.predict("letters", make_frames())

    def test_v2_word_features_preserve_orientation_and_remove_global_scale(self):
        frames = make_frames(True)
        for frame in frames:
            other = make_frames(side="Left")[0]["hands"][0]
            frame["hands"].insert(0, other)

        def vector(frames):
            values = np.stack([frame_to_vector(frame["hands"]) for frame in frames])
            return model.word_features(values, 2)

        original, eligible = vector(frames)
        self.assertTrue(eligible)
        self.assertTrue(np.any(original.reshape(32, 2, 67)[:, 0]))
        self.assertTrue(np.any(original.reshape(32, 2, 67)[:, 1]))
        # Same geometry translated and viewed at a different scale.
        for frame in frames:
            for hand in frame["hands"]:
                for point in hand["landmarks"]:
                    point["x"] = point["x"] * .5 + .25
                    point["y"] = point["y"] * .5 + .15
        transformed, eligible = vector(frames)
        self.assertTrue(eligible)
        np.testing.assert_allclose(original, transformed, atol=3e-6)

    def test_camera_policy_requires_motion_and_does_not_change_direct_calls(self):
        classifier = ControlledClassifier(["Banheiro", "Vacina"], [.3, .7], WORD_FEATURE_COUNTS[3])
        camera_classifier = ControlledClassifier(["Banheiro", "Vacina"], [.7, .3], WORD_FEATURE_COUNTS[3])
        payload = {
            "model": classifier, "mode": "words", "feature_version": 3, "frames": 32,
            "threshold": .8, "camera_policy": {"threshold": .65, "min_margin": .15},
            "camera_model": camera_classifier,
        }
        with patch.object(model, "model_for_mode", return_value=(None, None, payload)):
            self.assertFalse(model.predict("words", make_frames(True))["accepted"])
            self.assertEqual(model.predict("words", make_frames(True), motion_capture=True)["label"], "Banheiro")
            self.assertFalse(model.predict("words", make_frames(), motion_capture=True)["accepted"])

    def test_bundled_word_vocabulary(self):
        path = Path(__file__).resolve().parents[1] / 'models' / 'words.joblib'
        payload = model.load_model(str(path), path.stat().st_mtime_ns)
        self.assertEqual(set(payload['model'].classes_), {
            'Acontecer', 'Aluno', 'Amarelo', 'América', 'Aproveitar',
            'Bala', 'Banco', 'Banheiro', 'Barulho', 'Cinco', 'Conhecer',
            'Espelho', 'Esquina', 'Filho', 'Maçã', 'Medo', 'Ruim',
            'Sapo', 'Vacina', 'Vontade',
        })
        self.assertEqual(payload['model'].n_features_in_, WORD_FEATURE_COUNTS[payload['feature_version']])
        self.assertGreater(payload['threshold'], 0)
        self.assertLessEqual(payload['threshold'], 1)


if __name__=='__main__':unittest.main()
