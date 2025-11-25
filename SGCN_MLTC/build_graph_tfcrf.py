from tqdm.auto import tqdm
import scipy.sparse as sp
from math import log
import numpy as np
import torch
import json
import pickle as pkl
import time 

def ordered_word_pair(a, b):
    if a > b:
        return b, a
    else:
        return a, b

def get_label_nums(label_item, base):
    ans = []
    for i, f in enumerate(label_item):
        if f == 1:
            ans.append(base + i)
    return ans

def get_adj(ori_sentences, tokenize_sentences, labels, train_size, test_size, word_id_map, word_list, tf_pr_matrix, word_to_feature_idx, args):
    window_size = 20
    total_W = 0
    word_occurrence = {}
    word_pair_occurrence = {}
    start_time = time.time()
    
    vocab_length = len(word_list)
    label_length = len(labels[0])
    node_size = train_size + len(word_list) + label_length + test_size
    w_get = {'pmi': [], 'idf': [], 'tfpr': []}
    
    def update_word_and_word_pair_occurrence(q):
        unique_q = list(set(q))
        for i in unique_q:
            try:
                word_occurrence[i] += 1
            except:
                word_occurrence[i] = 1
        for i in range(len(unique_q)):
            for j in range(i + 1, len(unique_q)):
                word1 = unique_q[i]
                word2 = unique_q[j]
                word1, word2 = ordered_word_pair(word1, word2)
                try:
                    word_pair_occurrence[(word1, word2)] += 1
                except:
                    word_pair_occurrence[(word1, word2)] = 1
    
    if not args.easy_copy:
        print("Calculating PMI for word-word edges")
    
    for ind in range(train_size):
        words = tokenize_sentences[ind]
        
        q = []
        # push the first (window_size) words into a queue
        for i in range(min(window_size, len(words))):
            q += [word_id_map[words[i]]]
        # update the total number of the sliding windows
        total_W += 1
        # update the number of sliding windows that contain each word and word pair
        update_word_and_word_pair_occurrence(q)

        now_next_word_index = window_size
        # pop the first word out and let the next word in, keep doing this until the end of the document
        while now_next_word_index < len(words):
            q.pop(0)
            q += [word_id_map[words[now_next_word_index]]]
            now_next_word_index += 1
            # update the total number of the sliding windows
            total_W += 1
            # update the number of sliding windows that contain each word and word pair
            update_word_and_word_pair_occurrence(q)

    # calculate PMI for word-word edges only
    row = []
    col = []
    weight = []
    
    for word_pair in word_pair_occurrence:
        i = word_pair[0]
        j = word_pair[1]
        count = word_pair_occurrence[word_pair]
        word_freq_i = word_occurrence[i]
        word_freq_j = word_occurrence[j]
        pmi = log((count * total_W) / (word_freq_i * word_freq_j)) 
        if pmi <= 0:
            continue
        row.append(train_size + test_size + i)
        col.append(train_size + test_size + j)
        weight.append(pmi)
        row.append(train_size + test_size + j)
        col.append(train_size + test_size + i)
        weight.append(pmi)
    
    if not args.easy_copy:
        print("PMI for word-word finished.")

    array_weight = np.array(weight)
    split_num = len(weight)
    if split_num > 0:
        m = np.min(array_weight)
        s = np.max(array_weight) - np.min(array_weight)
        for i in range(split_num):
            w_get['pmi'].append(weight[i])

    if not args.easy_copy:
        print("Adding word-label edges using TF-PR")

    feature_idx_to_word = {idx: w for w, idx in word_to_feature_idx.items()}

    for doc_id in range(train_size):
        label_indices = get_label_nums(labels[doc_id], vocab_length)
        words_in_doc = tokenize_sentences[doc_id]
        for feature_idx in range(tf_pr_matrix.shape[1]):
            word = feature_idx_to_word[feature_idx]
            if word not in words_in_doc:
                continue
            tf_pr_value = tf_pr_matrix[doc_id, feature_idx]
            if tf_pr_value == 0:
                continue

            real_word_id = word_id_map[word]

            # if tf_pr_value != 0:
            for label_node in label_indices:
                row.append(train_size + test_size + real_word_id)
                col.append(train_size + test_size + label_node)
                weight.append(tf_pr_value)
                w_get['tfpr'].append(tf_pr_value)

                row.append(train_size + test_size + label_node)
                col.append(train_size + test_size + real_word_id)
                weight.append(tf_pr_value)
                w_get['tfpr'].append(tf_pr_value)
    
    if not args.easy_copy:
        print("TF-PR word-label edges added.")

    # get each word appears in which document
    word_doc_list = {}
    for word in word_list:
        word_doc_list[word] = []

    for i in range(train_size):
        doc_words = tokenize_sentences[i]
        unique_words = set(doc_words)
        for word in unique_words:
            exsit_list = word_doc_list[word]
            exsit_list.append(i)
            word_doc_list[word] = exsit_list

    # document frequency
    word_doc_freq = {}
    for word, doc_list in word_doc_list.items():
        word_doc_freq[word] = len(doc_list)

    # term frequency
    doc_word_freq = {}

    for doc_id in range(train_size + test_size):
        words = tokenize_sentences[doc_id]
        for word in words:
            word_id = word_id_map[word]
            doc_word_str = str(doc_id) + ',' + str(word_id)
            if doc_word_str in doc_word_freq:
                doc_word_freq[doc_word_str] += 1
            else:
                doc_word_freq[doc_word_str] = 1

    doc_emb = []

    for i in range(train_size + test_size):
        words = tokenize_sentences[i]
        text = " ".join(words)
        doc_word_set = set()
        for word in words:
            if word in doc_word_set:
                continue
            j = word_id_map[word]
            key = str(i) + ',' + str(j)
            freq = doc_word_freq[key]
            row.append(i)
            col.append(train_size + test_size + j)
            idf = log(1.0 * train_size / (word_doc_freq[word_list[j]] + 1))
            w = idf
            if args.norm_edge == 1:
                w = idf * freq 
            weight.append(w)
            doc_word_set.add(word)
    
    array_weight = np.array(weight[split_num:])
    if len(array_weight) > 0:
        m = np.min(array_weight)
        s = np.max(array_weight) - np.min(array_weight)
        for i in range(split_num, len(weight)):
            w_get['idf'].append(weight[i])
    
    adj = sp.csr_matrix((weight, (row, col)), shape=(node_size, node_size))

    # build symmetric adjacency matrix
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)    
    end_time = time.time()
    print("graph construct time : ", end_time - start_time)
    return adj, word_doc_freq