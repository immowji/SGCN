import torch
import pickle as pkl
import numpy as np
import json
import os
from lstm_encoder import lstm_encode
from build_dataset import get_dataset
from argparse import ArgumentParser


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

def generate_embeddings(args):

    sentences, labels, train_size, val_size, test_size = get_dataset(args)
    train_sentences = sentences[:train_size]
    val_sentences = sentences[train_size:train_size+val_size]
    test_sentences = sentences[train_size+val_size:]

    # لود مدل LSTM و دیکشنری
    checkpoint = torch.load("E:\\test\\SGCN-main\\SGCN\\LSTM\\output\\best_embeding_cfdna")
    wordid_map = json.load(open("E:\\test\\SGCN-main\\SGCN\\LSTM\\output\\dict_cfdna.json", 'r', encoding='utf-8'))
    info = {
        'embeding': checkpoint['embeding'],
        'lstm': checkpoint['lstm']
    }
    tokenizer = Tokenizier(wordid_map)

    # تولید 
    def encode_sentences(sentences):
        embeddings = []
        for i, sent in enumerate(sentences):
            try:
                emb = lstm_encode(sent, info, tokenizer)
                embeddings.append(emb.cpu().numpy())
                if i % 100 == 0:
                    print(f"Processed {i}/{len(sentences)} sentences")
            except Exception as e:
                print(f"Error processing sentence {i}: {sent}, Error: {e}")
                embeddings.append(np.zeros(128))  # در صورت خطا، بردار صفر
        return np.array(embeddings)

    train_emb = encode_sentences(train_sentences)
    val_emb = encode_sentences(val_sentences)
    test_emb = encode_sentences(test_sentences)

    
    emb_root = args.emb_path
    os.makedirs(emb_root, exist_ok=True)
    pkl.dump(train_emb, open(f"{emb_root}/train", "wb"))
    pkl.dump(val_emb, open(f"{emb_root}/val", "wb"))
    pkl.dump(test_emb, open(f"{emb_root}/test", "wb"))
    print(f"Embeddings saved to {emb_root}")

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--dataset_type', type=str, default='cfdna')
    parser.add_argument('--train_size', type=float, default=1.0)
    parser.add_argument('--test_size', type=float, default=1.0)
    parser.add_argument('--emb_path', type=str, default='E:\\test\\SGCN-main\\SGCN\\SGCN_MLTC\\embeddings\\cfdna')
    args = parser.parse_args()
    generate_embeddings(args)






    