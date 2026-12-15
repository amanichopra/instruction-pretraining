"""Exact user-supplied ChatML rendering for complete instruction/answer pairs."""

CHAT_TEMPLATE = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"


def render_chat(prompt, answer):
    # Equivalent to apply_chat_template(..., add_generation_prompt=False).
    return (f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n{answer}<|im_end|>\n")


def configure_chat_tokenizer(tokenizer):
    """Use existing special-token IDs; never change the model vocabulary."""
    for marker in ("<|im_start|>", "<|im_end|>"):
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(ids) != 1 or marker not in tokenizer.all_special_tokens:
            raise ValueError(f"Tokenizer must already contain special token {marker}")
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer
