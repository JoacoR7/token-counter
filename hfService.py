from transformers import AutoTokenizer

def num_tokens_from_string(string: str, model_name: str, add_special_tokens: bool) -> int:
    """Returns the number of tokens in a text string."""
    return len(get_tokens_from_string(string, model_name, add_special_tokens))

def get_tokens_from_string(string: str, model_name: str, add_special_tokens: bool) -> list[int]:
    """Returns tokens from text."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer.encode(string, add_special_tokens=add_special_tokens)