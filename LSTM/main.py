import torch
from transformers import BertConfig,BertModel,BertTokenizer
import os
from torch.utils.data import Dataset,DataLoader
import torch.nn as nn
from tqdm import tqdm 
import pandas as pd
from data import *
from train import *
from model import *
import json
train_file = 'new_train.tsv'
val_file = 'new_val.tsv'
save_path = 'output/best_embeding_cfdna'
dict_file = "output/dict_cfdna.json"
n_class = 2 #aapd:54 rmsc:22 #reuters:90

if __name__ == '__main__':
    devices = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sentences,labels = load_tsv(train_file)
    sentences = [sentence[:-5] for sentence in sentences]
    wordid_map = build_dict(sentences)
    tokenizier = Tokenizier(wordid_map)
    with open(dict_file,'w',encoding='utf-8') as f:
        json.dump(wordid_map,f,indent=4,ensure_ascii=False)
    # print(len(wordid_map)
    train_dataset = LSTMDataset(train_file,tokenizier,rate=1.0)
    train_dataloader = DataLoader(train_dataset,collate_fn=train_dataset.collate_fn,batch_size=64,shuffle=True)
    test_dataset = LSTMDataset(val_file,tokenizier,rate=1.0)
    test_dataloader = DataLoader(test_dataset,collate_fn=test_dataset.collate_fn,batch_size=64)
    embeding_dim = 300
    hidden_dim = 64
    dropout = 0.3
    # model = LSTM(len(wordid_map)+1,embeding_dim // 2,n_class,dropout).to(devices)
    model = LSTM(len(wordid_map)+1, embeding_dim, n_class, dropout).to(devices)


    optim = torch.optim.AdamW(model.parameters(),lr = 1e-3,weight_decay=0.01)
    # criterian = nn.BCELoss()
    pos_weight = torch.tensor([38095/46933]).to(devices)  # برای handle imbalance
    criterian = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best = 0

    for i in range(1000):
        print("="*50)
        print(f"Epoch {i+1}/1000")

        train_epoch(model,train_dataloader,criterian,optim,n_class,embeding_dim,devices)
        train_f1 = evaluate(model,train_dataloader,n_class,embeding_dim,devices)
        print("Train F1 Score:",train_f1)
        test_f1 = evaluate(model,test_dataloader,n_class,embeding_dim,devices)
        print("test F1 Score:",test_f1,best)
        if test_f1 > best:
            print("New best model found! Saving checkpoint...")
            torch.save({"embeding":model.embeding,"lstm":model.lstm},save_path)
            model.to(devices)
        best = test_f1 if test_f1 > best else best
        # stop training to avoid overfitting
        if train_f1 > 0.95:
            print(" Training stopped early due to high train F1.")
            break
        

        