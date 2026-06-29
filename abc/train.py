import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM, 
    AutoTokenizer, 
    Seq2SeqTrainer, 
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType
import torch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {device}")
if device.type == "cuda":
    print(f"Видеокарта: {torch.cuda.get_device_name(0)}")
else:
    print("ВНИМАНИЕ: Видеокарта не найдена! Обучение пойдет на CPU и будет очень медленным.")


def main():
    model_id = "facebook/nllb-200-distilled-600M"
    
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, 
        src_lang="rus_Cyrl", 
        tgt_lang="abk_Cyrl"  
    )
    
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id, 
        dtype=torch.float16, 
    )
    model = model.to(device)
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,               
        lora_alpha=16,     
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"]
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters() 
    print(f"Загрузка данных...")
    dataset = load_dataset("csv", data_files={"train": "ab-ru-parallel.csv"})
    def preprocess_function(examples):
        model_inputs = tokenizer(
            examples["ru"], 
            text_target=examples["ab"], 
            max_length=128, 
            truncation=True,
            padding="max_length" 
        )
        return model_inputs
    print("Токенизация...")
    tokenized_datasets = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names, num_proc=1)
    training_args = Seq2SeqTrainingArguments(
        output_dir="./nllb-abkhaz-lora-600m",
        learning_rate=3e-4,
        per_device_train_batch_size=4, 
        gradient_accumulation_steps=4,
        num_train_epochs=5,
        save_strategy="epoch",
        fp16=True,
        optim="adamw_torch", 
        gradient_checkpointing=False,
        dataloader_num_workers=0, 
        logging_steps=1000,
        report_to="none",
        dataloader_pin_memory=False, 
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    print("Начало обучения...")
    trainer.train()
    print("Сохранение адаптера...")
    trainer.save_model("./nllb-abkhaz-lora-600m")
    print("Готово! Папка nllb-abkhaz-lora-600m весит всего ~15-20 МБ.")


if __name__ == "__main__":
    main()