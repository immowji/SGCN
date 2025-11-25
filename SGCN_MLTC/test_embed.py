import torch
import json
from lstm_encoder import lstm_encode

# لود وزن‌ها
checkpoint = torch.load("C:/Users/SkySystem/Downloads/Compressed/SGCN-main/SGCN/LSTM/output/best_embeding_aapd")
info = {
    'embeding': checkpoint['embeding'],
    'lstm': checkpoint['lstm']
}

# لود دیکشنری و توکنایزر
wordid_map = json.load(open("C:/Users/SkySystem/Downloads/Compressed/SGCN-main/SGCN/LSTM/output/dict_aapd.json", 'r', encoding='utf-8'))
class Tokenizier:
    def __init__(self, wordid_map):
        self.wordid_map = wordid_map
    def encode(self, sentences):
        input_ids = []
        for sent in sentences:
            words = sent.split()
            ids = [self.wordid_map.get(word, 0) for word in words]
            input_ids.append(ids)
        return {'input_ids': input_ids}
tokenizer = Tokenizier(wordid_map)

# تست امبدینگ
text = "example text for testing"
emb = lstm_encode(text, info, tokenizer)
print("Embedding shape:", emb.shape)