## 1.Англо-русский перевод (Gemma)

В этой папке находится решение для перевода с английского на русский. Используется модель `gemma-4-E2B-it`

### 📥 Подготовка весов

```bash
cd eng
pip install -U "transformers>=5.5.0" huggingface_hub
python3 download_weights.py
```


### Запуск инференса
```bash
python3 solution.py
```
**Вход:** `input.pickle`
**Выход:** `output.json`

---