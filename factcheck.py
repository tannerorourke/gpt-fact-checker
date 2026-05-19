# factcheck.py

import torch
from typing import List
import numpy as np
import spacy
import gc
import re
import unicodedata
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize
from typing import List

ECW_SM = spacy.load("en_core_web_sm", exclude=["ner", "parser", "textcat"])
NLTK_STOPWORDS = set(stopwords.words("english"))

# Run once --------------------
# nltk.download("punkt")
# nltk.download("stopwords")
# -----------------------------

""" Organizing functions for text normalization """
class TextNormalizer:
    def __init__(self):
        self.ecw_sm = ECW_SM
          
    def _strip_diacritics(self, s: str):
        nfkd = unicodedata.normalize("NFKD", s)
        return "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    
    def _clean_lemmatized_token(self, token, clean_stop_words=True, check_alnum=True) -> str:
        if token.is_space or token.is_punct:
            return ""
        s = (token.lemma_ or token.text)
        s = s.replace("’", "'").replace("–", "-").replace("—", "-")
        s = s.casefold().strip()
        if not s or len(s) <= 1:
            return ""
        if clean_stop_words and s in NLTK_STOPWORDS:
            return ""
        if not any(ch.isalnum() for ch in s):
            return ""
        return s
    
    def norm(self, text):
        # text = bytes(text, "utf-8").decode("unicode_escape")
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("<s>", " ").replace("</s>", " ")
        text = self._strip_diacritics(text)
        text = text.replace("\t", " ").replace("\r", " ").replace("\n", " ")
        text = re.sub(r"\s+", " ", text).strip()
        return " ".join(text.split())
    
    def norm_split(self, passage_text: str):
        return [s for s in sent_tokenize(self.norm(passage_text))]
    
    def _lemmatize_fact(self, passage_txt: str, clean_stop_words=True, check_alnum=True) -> List[str]:
        """ normalize and lemmatize fact (window is norm'd in pipe call) """
        doc = self.ecw_sm(self.norm(passage_txt))
        tokens = []
        for token in doc:
            token_clean = self._clean_lemmatized_token(token, clean_stop_words=clean_stop_words, check_alnum=check_alnum)
            if len(token_clean):
                tokens.append(token_clean)
        return tokens
    
class FactExample(object):
    """
    :param fact: A string representing the fact to make a prediction on
    :param passages: List[dict], where each dict has keys "title" and "text". "title" denotes the title of the
    Wikipedia page it was taken from; you generally don't need to use this. "text" is a chunk of text, which may or
    may not align with sensible paragraph or sentence boundaries
    :param label: S, NS, or IR for Supported, Not Supported, or Irrelevant. Note that we will ignore the Irrelevant
    label for prediction, so your model should just predict S or NS, but we leave it here so you can look at the
    raw data.
    """
    def __init__(self, fact: str, passages: List[dict], label: str):
        self.fact = fact
        self.passages = passages
        self.label = label

    def __repr__(self):
        return repr("fact=" + repr(self.fact) + "; label=" + repr(self.label) + "; passages=" + repr(self.passages))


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


class FactChecker(object):
    """
    Fact checker base type
    """
    
    def _recall(self, fact_tokens: set, sent_tokens: set) -> float:
        return len(fact_tokens & sent_tokens) / len(fact_tokens) if fact_tokens else 0.0

    def predict(self, fact: str, passages: List[dict]) -> str:
        """
        Makes a prediction on the given sentence
        :param fact: same as FactExample
        :param passages: same as FactExample
        :return: "S" (supported) or "NS" (not supported)
        """
        raise Exception("Don't call me, call my subclasses")


class RandomGuessFactChecker(FactChecker):
    def predict(self, fact: str, passages: List[dict]) -> str:
        prediction = np.random.choice(["S", "NS"])
        return prediction


class AlwaysEntailedFactChecker(FactChecker):
    def predict(self, fact: str, passages: List[dict]) -> str:
        return "S"


class WordRecallThresholdFactChecker(FactChecker):
    def __init__(self,
        recall_threshold = 0.70,
        recall_floor = 0.08,
        cosine_threshold = 0.30,
        cosine_floor = 0.1,
        batch_size = 16,
        max_window_len: int = 600
    ):
        self.recall_threshold = recall_threshold
        self.recall_floor = recall_floor
        self.cosine_threshold = cosine_threshold
        self.cosine_floor = cosine_floor
        
        self.normalizer = TextNormalizer()
        self.ecw_sm = ECW_SM
        # Memory optimizations
        self.BATCH_SIZE = batch_size
        self.MAX_WINDOW_LEN = max_window_len
        
    def _cos_similarity(self, a, b, fact_norm):
        # dot(a, b) / (sqrt(sum a_i^2) * sqrt(sum b_i^2))
        if len(a) < len(b):
            dot_ab = sum(a[t] * b.get(t, 0.0) for t in a)
        else:
            dot_ab = sum(b[t] * a.get(t, 0.0) for t in b)
        norm_b = np.sqrt(sum(i*i for i in b.values()))
        denom = fact_norm * norm_b
        return float(dot_ab / denom) if denom else 0.0
        
    def _sparse_tfidf_from_counts(self, tf_counts: dict, idf: dict) -> dict:
        # tf = log1p(count); weight = tf * idf
        return {t: (np.log1p(c) * idf.get(t, 0.0)) for t, c in tf_counts.items() if t in idf}
    
    def _generate_windows(self, passages: List[dict]):
        """
        Yield windows over the sentences, select the index
        where we beat the cosine OR recall threshold
        """
        for psg in passages:
            title = self.normalizer.norm(psg.get("title",""))
            sents = self.normalizer.norm_split(psg.get("text",  ""))
            
            # single sentences
            for s in sents:
                if s:
                    yield (f"{title} {s}")
            
            # S+S pairs 
            for i in range(len(sents) - 1):
                s1s2 = f"{sents[i].strip()} {sents[i+1].strip()}"
                if s1s2 and len(s1s2) <= self.MAX_WINDOW_LEN:
                    yield (f"{title} {s1s2}")
    
    def predict(self, fact: str, passages: List[dict]) -> str:
        fact_tokens = self.normalizer._lemmatize_fact(fact)
        fact_tokens_set = set(fact_tokens)
        global_vocab = set()
        
        # --- Build df from fact and passage ----------------------------------------------------
        global_df = {}
        for t in fact_tokens_set:
            global_df[t] = global_df.get(t, 0) + 1
        
        n_docs = 1
        for window_doc in self.ecw_sm.pipe(self._generate_windows(passages), batch_size=self.BATCH_SIZE, n_process=1):
            win_tok_set = set()
            local_tf = {}
            for tk in window_doc:
                token = self.normalizer._clean_lemmatized_token(tk)
                win_tok_set.add(token)
                if token in fact_tokens_set:
                    local_tf[token] = local_tf.get(token, 0) + 1
            
            n_docs += 1
            global_vocab.update(win_tok_set)
            
            # fact and window tokens -- doc freq
            for t in (fact_tokens_set & win_tok_set):
                global_df[t] = global_df.get(t, 0) + 1
        
        idf = { 
            t: np.log((n_docs + 1) / (df_t + 1.0)) + 1.0
               for t, df_t in global_df.items() 
        }
        
        # Precompute sparse TF-IDF for the fact
        fact_tf = {}
        for t in fact_tokens:
            fact_tf[t] = fact_tf.get(t, 0) + 1
        fact_vec = self._sparse_tfidf_from_counts(fact_tf, idf)
        fact_norm_val = np.sqrt(sum(v*v for v in fact_vec.values()))
        del fact_tf
        gc.collect()
        
        
        global_vec = {
            t: np.log1p(1.0) * idf.get(t, 0.0)
               for t in (global_vocab & fact_tokens_set)
        }
        global_rec = self._recall(fact_tokens_set, global_vocab)
        global_cos = self._cos_similarity(fact_vec, global_vec, fact_norm_val)
        
        # ---------------------------------------------------------------------------------------
        # --- Stream again and score/predict ----------------------------------------------------
        max_cosim, max_rec = 0.0, 0.0
        for window_doc in self.ecw_sm.pipe(self._generate_windows(passages), batch_size=self.BATCH_SIZE, n_process=1):
            tokens = [self.normalizer._clean_lemmatized_token(tk) for tk in window_doc]

            overlap = set(tokens) & fact_tokens_set
            rec = self._recall(fact_tokens_set, set(tokens))

            window_tf = {}
            for token in tokens:
                if token in fact_tokens_set:
                    window_tf[token] = window_tf.get(token, 0) + 1
            window_vec = {
                t: np.log1p((tf_c) * idf.get(t, 0.0))
                   for t, tf_c in window_tf.items() 
                   if t in idf
            }
            cos = self._cos_similarity(fact_vec, window_vec, fact_norm_val)
            
            if rec > max_rec:
                max_rec = rec
            if cos > max_cosim:
                max_cosim = cos
            if (
                cos >= self.cosine_threshold and 
                rec >= self.recall_threshold and 
                len(overlap) >= (2 if len(fact_tokens_set) <= 5 else 3)
            ):
                return "S"
            
        max_rec = max(global_rec, max_rec)
        max_cosim = max(global_cos, max_cosim)
        
        # ---------------------------------------------------------------------------------------
        del fact_tokens, fact_tokens_set, fact_vec, fact_norm_val, global_vocab, global_df, global_vec, global_rec, global_cos
        gc.collect()
        
        return "S" if (
            (max_cosim >= self.cosine_threshold and max_rec >= self.recall_threshold)
        ) else "NS"


class EntailmentFactChecker(FactChecker):
    def __init__(
        self, ent_model, 
        entail_threshold = 0.55,
        entail_wingap = 0.15,
        recall_prune_min = 0.12,
        jaccard_floor: float = 0.08,
        bigram_floor: float = 0.04,
        top_k: int = 24,
        batch_size: int = 2,
        max_window_len: int = 480
    ):
        self.ent_model = ent_model
        self.normalizer = TextNormalizer()
        self.ecw_sm = ECW_SM
        
        self.entail_threshold = entail_threshold
        self.entail_wingap = entail_wingap
        self.recall_prune_min = recall_prune_min
        self.jaccard_floor = jaccard_floor
        self.bigram_floor = bigram_floor
        self.top_k = top_k
        # OOM optimizations
        self.BATCH_SIZE = batch_size
        self.MAX_WINDOW_LEN = max_window_len
        self.CHUNK_SPLIT_THRESHOLD = 400
        self.CHUNK_LEN = 300
        self.CHUNK_STRIDE = 80

    def _generate_windows(self, passages: List[dict]):
        """Yield normalized windows lazily (with chunking + short adjacent pairs)."""
        def _chunk_window(s: str, max_len: int, stride: int):
            out: List[str] = []
            i = 0
            n = len(s)
            while i < n:
                out.append(s[i: i + max_len])
                if i + max_len >= n: break
                i += stride
            return out
        for psg in passages:
            title = self.normalizer.norm(psg.get("title",""))
            sents = self.normalizer.norm_split(psg.get("text", ""))
            
            for s in sents:
                if len(s) > self.CHUNK_SPLIT_THRESHOLD:
                    for ch in _chunk_window(s, self.CHUNK_LEN, self.CHUNK_STRIDE):
                        yield self.normalizer.norm(f"{title} {ch}")
                else:
                    yield self.normalizer.norm(f"{title} {s}")
            # # single sentences (+ chunk long ones)
            # for s in sents:
            #     if s:
            #         yield (f"{title} {s}")
            # adjacent short pairs only
            for i in range(len(sents) - 1):
                s1, s2 = sents[i].strip(), sents[i + 1].strip()
                if s1 and s2 and len(s1) <= 240 and len(s2) <= 240:
                    yield self.normalizer.norm(f"{title} {s1} {s2}")
    
    def _set_bigrams(self, tokens: List[str]):
        """ Enforces order on facts """
        if len(tokens) >= 2:
            return set(zip(tokens, tokens[1:]))
        return set()
    def _jaccard(self, facts: set, vocab: set) -> float:
        """ penalize long noisy facts and short trivial facts """
        denom = len(facts | vocab)
        return len(facts & vocab) / denom if denom != 0.0 else 0.0
                
    def predict(self, fact: str, passages: List[dict], debug = False) -> str | dict:
        # --- Scoring Functions -----------------------------------------------------------------
        
        # ----------------------------------------------------------------------------------------
        
        # Normalize & lemma-tizestrings
        fact_norm = self.normalizer.norm(fact)
        fact_lemmas = self.normalizer._lemmatize_fact(fact_norm, clean_stop_words=False, check_alnum=False)
        fact_set = set(fact_lemmas)
        fact_bigrams  = self._set_bigrams(fact_lemmas)
        len_fact_bigrams = len(fact_bigrams)

        # --- Pruning ----------------------------------------------------------------------------
        def _update_topk(buf: list, k: int, item: tuple[float, str]):
            # buf holds (score, window_string)
            if len(buf) < k:
                buf.append(item)
                return
            # find current min; replace if better
            min_i = 0
            min_s = buf[0][0]
            for i in range(1, len(buf)):
                if buf[i][0] < min_s:
                    min_i = i
                    min_s = buf[i][0]
            if item[0] > min_s:
                buf[min_i] = item
                
        top_k: list[tuple[float, str]] = []
        for window_doc in self.ecw_sm.pipe(self._generate_windows(passages), batch_size=self.BATCH_SIZE, n_process=1):
            tokens = []
            for tk in window_doc:
                token = self.normalizer._clean_lemmatized_token(tk, clean_stop_words=False, check_alnum=False)
                if token:
                    tokens.append(token)
                    
            w_set = set(tokens)
            rec = self._recall(fact_set, w_set)
            if rec < self.recall_prune_min:
                continue
            
            jac = self._jaccard(fact_set, w_set)
            if len_fact_bigrams:
                w_bi = self._set_bigrams(tokens)
                bi = len(fact_bigrams & w_bi) / len_fact_bigrams
            else:
                bi = 0.0
            if jac < self.jaccard_floor and bi < self.bigram_floor:
                continue
            
            score = (0.6 * rec) + (0.3 * jac) + (0.1 * bi)
            _update_topk(top_k, self.top_k, (score, window_doc.text))
                
        if not top_k:
            return "NS" if not debug else { 'pred': 'NS', 'reason': '\"NS\" -- pruned all windows' }
        
        # keep top k
        top_k.sort(key=lambda x: x[0], reverse=True)
        premises = [w for _, w in top_k]
        del top_k
        gc.collect()
        # ----------------------------------------------------------------------------------------
        # ---- batched entailment ----------------------------------------------------------------
        best_e = 0.0
        best_gap = -1.0
        i = 0
        while i < len(premises):
            batch = premises[i : i + self.BATCH_SIZE]
            results = self.ent_model.batch_check_entailment(batch, fact_norm)
            
            for r in results:
                e, n, c = r["entail"], r["neutral"], r["contradict"]
                gap = e - max(n, c)
                
                # early exit on high entailment
                if e > self.entail_threshold and gap > self.entail_wingap:
                    return "S" if not debug else {
                        "pred": "S",
                        "reason": f'\"S\" -- e={e} > {self.entail_threshold} AND gap={gap} > {self.entail_wingap}'
                    }
                if e > best_e:
                    best_e = e
                    best_gap = gap
            i += self.BATCH_SIZE
            del results, batch
            gc.collect()

        return (
            ("S" if (best_e >= self.entail_threshold and best_gap >= self.entail_wingap) else "NS")
            if not debug else (
                {   'pred': 'NS', 
                    'reason': f"\"NS\" -- e={best_e} <= e threshold={self.entail_threshold}"
                }
                if (best_e < self.entail_threshold) else
                {   'pred': 'NS', 
                    'reason': f"\"NS\" -- best gap={best_gap} <= gap={self.entail_wingap}" 
                }
            )
        )


# OPTIONAL
class DependencyRecallThresholdFactChecker(FactChecker):
    def __init__(self):
        self.nlp = spacy.load('en_core_web_sm', exclude=["ner", "parser", "textcat"])

    def predict(self, fact: str, passages: List[dict]) -> str:
        raise Exception("Implement me")

    def get_dependencies(self, sent: str):
        """
        Returns a set of relevant dependencies from sent
        :param sent: The sentence to extract dependencies from
        :param nlp: The spaCy model to run
        :return: A set of dependency relations as tuples (head, label, child) where the head and child are lemmatized
        if they are verbs. This is filtered from the entire set of dependencies to reflect ones that are most
        semantically meaningful for this kind of fact-checking
        """
        # Runs the spaCy tagger
        processed_sent = self.nlp(sent)
        relations = set()
        for token in processed_sent:
            ignore_dep = ['punct', 'ROOT', 'root', 'det', 'case', 'aux', 'auxpass', 'dep', 'cop', 'mark']
            if token.is_punct or token.dep_ in ignore_dep:
                continue
            # Simplify the relation to its basic form (root verb form for verbs)
            head = token.head.lemma_ if token.head.pos_ == 'VERB' else token.head.text
            dependent = token.lemma_ if token.pos_ == 'VERB' else token.text
            relation = (head, token.dep_, dependent)
            relations.add(relation)
        return relations
