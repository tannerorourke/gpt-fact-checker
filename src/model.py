import torch
import gc
from typing import List


class EntailmentModel(object):
    def __init__(self, model, tokenizer, cuda=False):
        
        self.model = model
        self.tokenizer = tokenizer
        self.cuda = cuda

    def check_entailment(self, premise: str, hypothesis: str):
        with torch.no_grad():
            # Tokenize the premise and hypothesis
            inputs = self.tokenizer(premise, hypothesis, 
                return_tensors='pt', truncation=True, padding=True, max_length=128
            )
            if self.cuda:
                inputs = {key: value.to('cuda') for key, value in inputs.items()}
            # Get the model's prediction
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            probs = probs.detach().cpu().tolist()[0]
            entail_p = float(probs[0])
            neutrl_p = float(probs[1])
            contra_p = float(probs[2])

        # Note that the labels are ["entailment", "neutral", "contradiction"]. There are a number of ways to map
        # these logits or probabilities to classification decisions; you'll have to decide how you want to do this.
        # To prevent out-of-memory (OOM) issues during autograding, we explicitly delete
        # objects inputs, outputs, logits, and any results that are no longer needed after the computation.
        del inputs, outputs, probs
        gc.collect()

        return { "entail": entail_p, "neutral": neutrl_p, "contradict": contra_p }
    
    def batch_check_entailment(self, premises: List[str], hypothesis: str):
        """ Return list of dicts with keys for each premise. """
        with torch.no_grad():
            inputs = self.tokenizer(premises, [hypothesis] * len(premises),
                return_tensors="pt", truncation=True, padding=True, max_length=128
            )
            if self.cuda:
                inputs = {key: value.to('cuda') for key, value in inputs.items()}
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
        del inputs, logits
        gc.collect()
        return [{ "entail": float(r[0]), "neutral": float(r[1]), "contradict": float(r[2]) } for r in probs]