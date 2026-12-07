import tiktokenService, hfService


def count_tokens(text: str, encoding_name: str = "o200k_base") -> int:
    return tiktokenService.num_tokens_from_string(text, encoding_name)

def count_tokens_hf(text: str, model_name: str = "bert-base-uncased", add_special_tokens: bool = False) -> int:
    return hfService.num_tokens_from_string(text, model_name, add_special_tokens)
