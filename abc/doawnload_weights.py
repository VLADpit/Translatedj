import os
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "facebook/nllb-200-distilled-1.3B"
SAVE_DIR = "weights"

def main():
    print(f"Скачивание модели {MODEL_NAME} в {SAVE_DIR}...")
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.save_pretrained(SAVE_DIR)
    
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.save_pretrained(SAVE_DIR)
    

if __name__ == "__main__":
    main()