import numpy as np

def create_tf_matrix(sentences, word_id_map):
    N = len(sentences)
    
    valid_words = [w for w in word_id_map.keys() 
                   if (len(w) == 4 and all(c in 'ACGT' for c in w)) or 
                      (len(w) == 8 and w.startswith('Q'))]
    
    vocab_size = len(valid_words)

    word_to_feature_idx = {word: idx for idx, word in enumerate(valid_words)}

    tf_matrix = np.zeros((N, vocab_size), dtype=float)
    
    for doc_idx, line in enumerate(sentences):
        parts = line.split()

        kmers = parts[:-2]
        for kmer in kmers:
            if kmer in word_to_feature_idx:
                feature_idx = word_to_feature_idx[kmer]
                tf_matrix[doc_idx, feature_idx] += 1

        q_sequence = parts[-2]
        if q_sequence in word_to_feature_idx:
            feature_idx = word_to_feature_idx[q_sequence]
            tf_matrix[doc_idx, feature_idx] = 1
    
    return tf_matrix, word_to_feature_idx

def create_pr_matrix(sentences, labels, word_id_map):
    if isinstance(labels[0], list):
        labels = [''.join(map(str, label)) for label in labels]

    valid_words = [w for w in word_id_map.keys() 
                   if (len(w) == 4 and all(c in 'ACGT' for c in w)) or 
                      (len(w) == 8 and w.startswith('Q'))]
    
    vocab_size = len(valid_words)
    word_to_feature_idx = {word: idx for idx, word in enumerate(valid_words)}
    
    unique_labels = sorted(list(set(labels)))
    C = len(unique_labels)

    pr_matrix = np.zeros((C, vocab_size), dtype=float)

    for ci, target_class in enumerate(unique_labels):
        positive_counts = np.zeros(vocab_size)
        negative_counts = np.zeros(vocab_size)
        
        for doc_idx, line in enumerate(sentences):
            parts = line.split()
            label = labels[doc_idx]
            kmers = parts[:-2]
            q_sequence = parts[-2]
            
            is_positive = (label == target_class)

            for kmer in kmers:
                if kmer in word_to_feature_idx:
                    feature_idx = word_to_feature_idx[kmer]
                    if is_positive:
                        positive_counts[feature_idx] += 1
                    else:
                        negative_counts[feature_idx] += 1

            if q_sequence in word_to_feature_idx:
                feature_idx = word_to_feature_idx[q_sequence]
                if is_positive:
                    positive_counts[feature_idx] += 1
                else:
                    negative_counts[feature_idx] += 1

        pr_matrix[ci] = (positive_counts + 1e-10) / (negative_counts + 1e-10)
    
    return pr_matrix, word_to_feature_idx

def create_tf_pr_matrix(sentences, labels, train_size, word_id_map):
    if isinstance(labels[0], list):
        labels = [''.join(map(str, label)) for label in labels]

    train_sentences = sentences[:train_size]
    train_labels = labels[:train_size]
    
    tf_matrix, word_to_feature_idx = create_tf_matrix(sentences, word_id_map)
    pr_matrix, _ = create_pr_matrix(train_sentences, labels, word_id_map)

    unique_labels = sorted(list(set(labels)))
    class_to_idx = {cls: abs(i-1) for i, cls in enumerate(unique_labels)}

    N = len(sentences)
    vocab_size = len(word_to_feature_idx)
    tf_pr_matrix = np.zeros((len(train_sentences), vocab_size), dtype=float)
    
    for i, label in enumerate(train_labels):
        class_idx = class_to_idx[label]
        tf_pr_matrix[i] = tf_matrix[i] * pr_matrix[class_idx]
    
    tf_pr_matrix_final = np.concatenate((tf_pr_matrix, tf_matrix[train_size:]), axis=0)
    
    
    
    
    
    
    # for i, label in enumerate(labels):
    #     class_idx = class_to_idx[label]
    #     tf_crf = tf_matrix[i] * pr_matrix[class_idx]
    #     log_tf_crf = np.log(tf_crf + 1e-10)
    #     exp_v = np.exp(log_tf_crf - np.max(log_tf_crf))
    #     # denominator = np.sqrt(np.sum(log_tf_crf ** 2))
    #     denominator = np.sum(exp_v)
    #     if denominator > 0:
    #         # tf_pr_matrix[i] = log_tf_crf / denominator
    #         tf_pr_matrix[i] = exp_v / denominator
    #     else:
    #         tf_pr_matrix[i] = 0

    
    return tf_pr_matrix_final, word_to_feature_idx





if __name__ == "__main__":
    word_id_map = {
        "ACCT": 0,
        "GTGA": 1,
        "AGCG": 2,
        "AGGG": 3,
        "CCCC": 4,
        "GGGA": 5,
        "TTCA": 6,
        "Q1Q2Q3Q4": 7,
        "Q2Q1Q3Q4": 8,
        "Q3Q4Q1Q2": 9,
        "0.90": 10,
        "0.75": 11
    }
    
    sentences = [
        "10 ACCT GTGA AGCG Q1Q2Q3Q4 0.90",
        "01 AGGG ACCT CCCC Q2Q1Q3Q4 0.75",
        "10 GGGA ACCT TTCA Q3Q4Q1Q2 0.89"
    ]
    
    labels = [[1, 0], [0, 1], [1, 0]]
    
    print("Testing TF-PR Matrix (Dynamic):")
    tf_pr, word_to_idx = create_tf_pr_matrix(sentences, labels, word_id_map)
    print(f"TF-PR Shape: {tf_pr.shape}")
    print(f"Vocab size (without floats): {len(word_to_idx)}")
    print(f"TF-PR non-zero elements: {np.count_nonzero(tf_pr)}")
    print(f"\nWord to Feature mapping sample:")
    for word, idx in list(word_to_idx.items())[:5]:
        print(f"  {word} -> feature_idx {idx}")