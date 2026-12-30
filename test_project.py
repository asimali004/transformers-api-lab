import tempfile, unittest
from pathlib import Path
from project import LABELS, make_dataset, train_model, evaluate, predict, encode, save_bundle, load_bundle, keyword_baseline

class IncidentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.tok,cls.train,cls.test,cls.loss=train_model(epochs=8,seed=23)
    def test_split(self):
        a,b=make_dataset()
        self.assertEqual((len(a),len(b)),(144,96))
        self.assertTrue(set(x["text"] for x in a).isdisjoint(x["text"] for x in b))
        self.assertTrue(set(x["group"] for x in a).isdisjoint(x["group"] for x in b))
        self.assertEqual([sum(x["label"]==i for x in a) for i in range(3)],[48]*3)
    def test_tokenizer_and_truncation(self):
        tensors=encode(self.tok,["hi","urgent "*200])
        self.assertEqual(tensors["input_ids"].shape[1],28)
        self.assertEqual(int(tensors["input_ids"][0,0]),self.tok.cls_token_id)
        self.assertEqual(int(tensors["attention_mask"][0,-1]),0)
    def test_loss_and_evaluation(self):
        self.assertLess(self.loss[-1],self.loss[0])
        result=evaluate(self.model,self.tok,self.test)
        self.assertEqual(sum(map(sum,result["confusion_matrix_rows_true"])),96)
        self.assertTrue(0<=result["accuracy"]<=1)
    def test_generator_rule_abstains(self):
        self.assertEqual(keyword_baseline("planned inspection"),"routine")
        self.assertIsNone(keyword_baseline("no known cue"))
        self.assertIsNone(keyword_baseline("planned inspection and service outage"))
        self.assertEqual(evaluate(self.model,self.tok,self.test)["generator_cue_rule_accuracy"],1.0)
    def test_contract(self):
        p=predict(self.model,self.tok,["service outage"])[0]
        self.assertIn(p["priority"],LABELS);self.assertAlmostEqual(sum(p["probabilities"].values()),1,places=5)
        for bad in ([],[""],[" "]):
            with self.assertRaises(ValueError):predict(self.model,self.tok,bad)
    def test_local_serialization(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"bundle"; save_bundle(self.model,self.tok,path)
            model,tok=load_bundle(path)
            expected=predict(self.model,self.tok,["partial failure"])
            actual=predict(model,tok,["partial failure"])
            self.assertEqual(expected,actual)
            with self.assertRaises(FileExistsError):save_bundle(model,tok,path)

if __name__=="__main__":unittest.main()
