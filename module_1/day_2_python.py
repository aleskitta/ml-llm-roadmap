import time as t

def log_execution(func):
    def wrapper(*args, **kwargs):
        print('[LOG] Запуск функции', func.__name__)
        start_time = t.time()
        result = func(*args, **kwargs)
        end_time = t.time()
        print(f'[LOG] Функция {func.__name__} завершена за {end_time - start_time} сек.')
        return result
    return wrapper       

raw_texts = [
    "  Отличный фильм, очень понравился! ",
    "Ужасно скучно и затянуто...",
    "   ",  # Пустой отзыв из пробелов
    "Неплохо, но концовка слабая",
    ""      # Совершенно пустой отзыв
]

@log_execution
def clean_corpus(texts: list[str]) -> list[str]:
    processed = [text.strip().lower() for text in texts if text.strip()]
    return processed

def build_vocab(cleaned_texts: list[str]) -> dict[str, int]:
    word_lists = [text.split() for text in cleaned_texts]
    words = [word for sublist in word_lists for word in sublist]
    unique_words = set(words)
    words_dict = {word: idx for idx, word in enumerate(unique_words)}
    return words_dict

clean_reviews = clean_corpus(raw_texts)
print(build_vocab(clean_reviews))

y_true = [1, 0, 1, 1, 0, 1, 0, 0]
y_pred = [1, 0, 0, 1, 0, 1, 1, 0]

accuracy = sum(tr == pr for tr, pr in zip(y_true, y_pred)) / len(y_true)
print(accuracy)

experiments = [("exp_1", 0.78), ("exp_2", 0.92), ("exp_3", 0.85)]
experiments.sort(key=lambda item: item[1], reverse=True)
print(experiments)
