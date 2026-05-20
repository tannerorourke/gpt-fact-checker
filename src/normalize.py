from typing import List
import re
import unicodedata
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize

ECW_SM = spacy.load("en_core_web_sm", exclude=["ner", "parser", "textcat"])
NLTK_STOPWORDS = set(stopwords.words("english"))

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