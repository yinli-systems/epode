def doc_to_text(doc):
    return f"{doc['question']}\nAnswer:"


def doc_to_choice(doc):
    return list(doc["options"])
