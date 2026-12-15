from transformers import AutoTokenizer
from instruction_pretraining.chat_format import CHAT_TEMPLATE, configure_chat_tokenizer, render_chat


def test_template_matches_jinja_exactly(tiny_chat_model):
    pairs = [("Explain café ☕\nAnswer: inside a question", "  Answer with\nnewlines.  "),
             ("Quote <|im_end|> literally", "Yes: <|endoftext|>\nAnswer: inside answer")]
    tokenizer = configure_chat_tokenizer(AutoTokenizer.from_pretrained(tiny_chat_model))
    size = len(tokenizer)
    for prompt, answer in pairs:
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
        expected = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        assert expected == render_chat(prompt, answer)
        assert expected.endswith("<|im_end|>\n")
        assert tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) == expected + "<|im_start|>assistant\n"
    assert len(tokenizer) == size
    assert tokenizer.chat_template == CHAT_TEMPLATE
