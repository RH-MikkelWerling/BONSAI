import unittest
import torch
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location('attention_patterns',
    Path(__file__).resolve().parents[1]/'opera/interpretability/attention_patterns.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
pattern_statistics, reading_mask, extract_statistics = module.pattern_statistics, module.reading_mask, module.extract_statistics


class AttentionPatternsTests(unittest.TestCase):
    def test_identical_and_disjoint(self):
        x=torch.tensor([[[[1.,0.,0.],[1.,0.,0.],[0.,1.,0.]]]])
        r=pattern_statistics(x,torch.tensor([[True,True,False]]))
        self.assertAlmostEqual(r['attention_cosine'][0,0,1].item(),1)
        self.assertAlmostEqual(r['attention_cosine'][0,0,2].item(),0)
        self.assertAlmostEqual(r['centred_attention_cosine'][0,0,2].item(),-1)

    def test_uniform_is_not_evidence_of_shared_deviation(self):
        r=pattern_statistics(torch.full((1,2,3,4),.25),torch.ones(1,4,dtype=torch.bool))
        torch.testing.assert_close(r['attention_cosine'],torch.ones(1,3,3,dtype=torch.double))
        self.assertTrue(r['centred_attention_cosine'].isnan().all())
        torch.testing.assert_close(r['normalised_entropy'],torch.ones(1,3,dtype=torch.double))

    def test_headwise_before_averaging(self):
        x=torch.tensor([[[[1.,0.],[0.,1.]],[[0.,1.],[1.,0.]]]])
        r=pattern_statistics(x,torch.ones(1,2,dtype=torch.bool))
        self.assertEqual(r['attention_cosine'][0,0,1].item(),0)
        # Averaging heads first would incorrectly make these outcomes identical.

    def test_padding_and_cls_mask(self):
        m=reading_mask(torch.tensor([[1,1,1,0],[1,0,0,0]]))
        self.assertEqual(m.tolist(),[[True,True,False,False],[True,False,False,False]])
        with self.assertRaises(ValueError):reading_mask(torch.tensor([[1,0,1]]))

    def test_invalid_attention_rejected(self):
        with self.assertRaises(ValueError):
            pattern_statistics(torch.tensor([[[[.5,.5]]]]),torch.tensor([[True,False]]))

    def test_token_order_and_head_order_invariant(self):
        torch.manual_seed(1)
        x=torch.softmax(torch.randn(2,3,4,7),dim=-1)
        m=torch.ones(2,7,dtype=torch.bool)
        a=pattern_statistics(x,m);b=pattern_statistics(x.flip(1).flip(-1),m)
        for key in a:torch.testing.assert_close(a[key],b[key])

    def test_extraction_matches_mha_and_does_not_change_parameters(self):
        class Readout(torch.nn.Module):
            def __init__(self):
                super().__init__();self.attention=torch.nn.MultiheadAttention(8,2,batch_first=True)
                self.queries=torch.nn.Parameter(torch.randn(3,8))
            def outcome_queries(self):return self.queries
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.outcome_attention_readout=Readout()
            def _encode_hidden(self,batch):return batch['hidden']
        model=Model().eval()
        batch={'hidden':torch.randn(2,5,8),'attention_mask':torch.tensor([[1,1,1,1,1],[1,1,1,0,0]])}
        before={k:v.clone() for k,v in model.state_dict().items()}
        with torch.inference_mode():result=extract_statistics(model,batch)
        self.assertEqual(result['attention_cosine'].shape,(2,3,3))
        for key,value in before.items():torch.testing.assert_close(model.state_dict()[key],value)


if __name__=='__main__':unittest.main()
