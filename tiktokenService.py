import tiktoken

def num_tokens_from_string(string: str, encoding_name: str) -> int:
    """Returns the number of tokens in a text string."""
    return len(get_tokens_from_string(string, encoding_name))

def get_tokens_from_string(string: str, encoding_name: str) -> list[int]:
    """Returns tokens from text."""
    encoding = tiktoken.get_encoding(encoding_name)
    return encoding.encode(string)