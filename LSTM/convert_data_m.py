import json
import random
import re

def extract_features(input_text):
    """استخراج ویژگی‌های مورد نیاز از input"""
    motif_match = re.search(r'End-motif sentence: ([ATCG\s\.]+)', input_text)
    motif = motif_match.group(1).replace('.', '').strip() if motif_match else ""
    
    frag_match = re.search(r'Fragmentation profile: ([Q0-9\s]+)', input_text)
    frag = frag_match.group(1).strip().replace(" ", "") if frag_match else ""
    
    score_match = re.search(r'Motif diversity score: ([\d\.]+)', input_text)
    score = score_match.group(1).strip() if score_match else ""
    
    features = f"{motif} {frag} {score}".strip()
    return features

def load_all_data(filenames):
    """بارگذاری همه داده‌ها از فایل‌های مختلف"""
    all_sentences = []
    all_labels = []
    
    for filename in filenames:
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            if isinstance(data, list):
                items = data
            else:
                items = [data]
            
            for item in items:
                if "is_cancer" in item:  # فقط نمونه‌های ژنی
                    features = extract_features(item["input"])
                    
                    # تبدیل به one-hot
                    is_cancer = item["is_cancer"]
                    one_hot_label = "10" if is_cancer == 0 else "01"
                    
                    all_sentences.append(features)
                    all_labels.append(one_hot_label)
    
    return all_sentences, all_labels

def split_data(sentences, labels, train_ratio=0.8):
    """تقسیم داده‌ها به train و test"""
    # ترکیب داده‌ها و shuffle
    combined = list(zip(sentences, labels))
    random.shuffle(combined)
    
    # تقسیم
    split_index = int(len(combined) * train_ratio)
    
    train_data = combined[:split_index]
    test_data = combined[split_index:]
    
    train_sentences, train_labels = zip(*train_data)
    test_sentences, test_labels = zip(*test_data)
    
    return list(train_sentences), list(train_labels), list(test_sentences), list(test_labels)

def save_to_tsv(sentences, labels, output_file):
    """ذخیره داده‌ها به فرمت TSV"""
    with open(output_file, 'w', encoding='utf-8') as f:
        for label, sentence in zip(labels, sentences):
            f.write(f"{label}\t{sentence}\n")

# استفاده از توابع
if __name__ == "__main__":
    # فایل‌های ورودی
    input_files = ["train_data_points-v2.1-16.json", "test_data_points-v2.1-16.json"]
    
    # بارگذاری همه داده‌ها
    all_sentences, all_labels = load_all_data(input_files)
    all_sentences = [' '.join(sentence.split(' ')[:-1]) for sentence in all_sentences]
    print(f"کل نمونه‌ها: {len(all_sentences)}")
    
    # تقسیم به نسبت 80/20
    train_sentences, train_labels, test_sentences, test_labels = split_data(all_sentences, all_labels, 0.85)
    train_sentences_1, train_labels_1, validation_sentences, validation_labels = split_data(train_sentences, train_labels, 0.85)
    # ذخیره فایل‌های جدید
    save_to_tsv(train_sentences_1, train_labels_1, "new_train.tsv")
    save_to_tsv(test_sentences, test_labels, "new_test.tsv")
    save_to_tsv(validation_sentences, validation_labels, "new_val.tsv")
    
    print(f"تعداد نمونه‌های آموزش جدید: {len(train_sentences)}")
    print(f"تعداد نمونه‌های اعتبارسنجی جدید: {len(validation_sentences)}")
    print(f"تعداد نمونه‌های آزمایش جدید: {len(test_sentences)}")
    print(f"نسبت تقسیم: {len(train_sentences)/len(all_sentences):.1%} / {len(test_sentences)/len(all_sentences):.1%}")











































# import json
# import random
# import re

# def extract_features(input_text):
#     """استخراج ویژگی‌های مورد نیاز از input"""
#     # استخراج End-motif sentence
#     motif_match = re.search(r'End-motif sentence: ([ATCG\s\.]+)', input_text)
#     motif = motif_match.group(1).replace('.', '').strip() if motif_match else ""
    
#     # استخراج Fragmentation profile
#     frag_match = re.search(r'Fragmentation profile: ([Q0-9\s]+)', input_text)
#     frag = frag_match.group(1).strip() if frag_match else ""
    
#     # استخراج Motif diversity score
#     score_match = re.search(r'Motif diversity score: ([\d\.]+)', input_text)
#     score = score_match.group(1).strip() if score_match else ""
    
#     # ترکیب همه ویژگی‌ها
#     features = f"{motif} {frag} {score}".strip()
#     return features


# def load_json(filename, rate=1.0):
#     sentences = []
#     labels = []
    
#     with open(filename, 'r', encoding='utf-8') as f:
#         data = json.load(f)
        
#         if isinstance(data, list):
#             items = data
#         else:
#             items = [data]
        
#         random.shuffle(items)
#         length = int(rate * len(items))
        
#         for item in items[:length]:
#             if "is_cancer" in item:
#                 features = extract_features(item["input"])
                
#                 # تبدیل به one-hot با فرمت مورد نظر شما
#                 is_cancer = item["is_cancer"]
#                 if is_cancer == 0:
#                     one_hot_label = "10"
#                 elif is_cancer == 1:
#                     one_hot_label = "01"
#                 else:
#                     one_hot_label = "10"  # مقدار پیش‌فرض
                
#                 sentences.append(features)
#                 labels.append(one_hot_label)
    
#     return sentences, labels



# # def load_json(filename, rate=1.0):
# #     sentences = []
# #     labels = []
    
# #     with open(filename, 'r', encoding='utf-8') as f:
# #         data = json.load(f)  # بارگذاری کل فایل JSON
        
# #         # اگر داده لیست است
# #         if isinstance(data, list):
# #             items = data
# #         else:
# #             items = [data]
        
# #         random.shuffle(items)
# #         length = int(rate * len(items))
        
# #         for item in items[:length]:
# #             if "is_cancer" in item:  # فقط نمونه‌های ژنی
# #                 # استخراج ویژگی‌های مورد نیاز
# #                 features = extract_features(item["input"])
                
# #                 # تبدیل به فرمت one-hot
# #                 is_cancer = item["is_cancer"]
# #                 one_hot_label = "1" if is_cancer == 1 else "0"
                
# #                 sentences.append(features)
# #                 labels.append(one_hot_label)
    
# #     return sentences, labels

# def save_to_tsv(sentences, labels, output_file):
#     """ذخیره داده‌ها به فرمت TSV"""
#     with open(output_file, 'w', encoding='utf-8') as f:
#         for label, sentence in zip(labels, sentences):
#             # فرمت: one-hot_label\tsentence
#             f.write(f"{label}\t{sentence}\n")

# # استفاده از توابع
# if __name__ == "__main__":
#     sentences, labels = load_json("train_data_points-v2.1-16.json")
#     save_to_tsv(sentences, labels, "train.tsv")
#     print(f"تعداد نمونه‌های پردازش شده: {len(sentences)}")