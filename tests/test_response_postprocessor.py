import pytest

from hiori.models import DummyProvider
from hiori.persona import ResponsePostprocessor, continues_a_plain_prompt


def test_complete_think_blocks_are_extracted_ephemerally() -> None:
    postprocessor = ResponsePostprocessor()

    processed = postprocessor.process("<think>internal plan</think>Visible answer")

    assert processed.hidden_thought == "internal plan"
    assert processed.visible_response == "Visible answer"


def test_visible_response_removes_complete_think_blocks() -> None:
    postprocessor = ResponsePostprocessor()

    processed = postprocessor.process("A <think>secret</think> B <think>more</think> C")

    assert processed.visible_response == "A  B  C"
    assert processed.hidden_thought == "secret\nmore"


def test_unterminated_think_block_fails_closed() -> None:
    postprocessor = ResponsePostprocessor()

    processed = postprocessor.process("Visible <think>private unfinished thought")

    assert processed.visible_response == "Visible"
    assert processed.hidden_thought == "private unfinished thought"
    assert "<think>" not in processed.visible_response


def test_orphan_closing_think_tag_drops_ambiguous_prefix() -> None:
    postprocessor = ResponsePostprocessor()

    processed = postprocessor.process("private prefix</think>Visible answer")

    assert processed.visible_response == "Visible answer"
    assert "</think>" not in processed.visible_response


KEPT = [
    "x<y かつ z>0 のとき",
    "こう書くよ。\nList<String> xs = new ArrayList<>();\n終わり",
    "<table><tr><td>A</td></tr></table>",
    "例:\nUser: こんにちは\nAssistant: やあ\nこの形だよ。",
    "まとめ\nQuestion: 何を作る?\nAnswer: カレー\nContext: 夕飯\nInstruction: 弱火で",
    "Answer: から始まる文も残す",
    "はい, はい, はい,",
    "very, very, very good,",
    "PROJECT-KAGAYA は昔の名前だよ。",
    "今日は<3 って感じ、でも a>b だよ",
    "Option<Eos> と Vec<Pad>",
    "\"User:\"\nAssistant という単語の行",
]


@pytest.mark.parametrize("text", KEPT)
def test_a_reply_keeps_its_own_text(text: str) -> None:
    assert ResponsePostprocessor().process(text).visible_response == text


@pytest.mark.parametrize("text", KEPT)
def test_a_reply_after_a_thought_keeps_its_own_text(text: str) -> None:
    processed = ResponsePostprocessor().process(f"<think>private\nUser: x</think>{text}")
    assert processed.visible_response == text
    assert "private" in processed.hidden_thought


@pytest.mark.parametrize(
    ("text", "visible"),
    [
        ("<start_of_turn>model\nこんにちは<end_of_turn>", "こんにちは"),
        ("こんにちは<end_of_turn>\n<start_of_turn>model", "こんにちは"),
        ("<bos>こんにちは<eos>", "こんにちは"),
        ("<think lang='ja'>やあ", "やあ"),
        ("<thinking>やあ</thinking>", "やあ"),
        ("こんにちは<turn|>\n<|turn>model\n", "こんにちは"),
        ("<|think|>やあ<|channel><channel|><tool_call|>", "やあ"),
        ("<think\nsecret>やあ", "やあ"),
        ("<thought: a\nb>やあ", "やあ"),
        ("<think\n>secret</think >やあ", "やあ"),
        ("やあ<think >secret", "やあ"),
        ("<think><think>a</think>b</think>やあ", "やあ"),
    ],
)
def test_control_markup_is_still_removed(text: str, visible: str) -> None:
    assert ResponsePostprocessor().process(text).visible_response == visible


def test_only_a_checkpoint_without_chat_roles_continues_a_plain_prompt() -> None:
    class Chat:
        def uses_chat_roles(self) -> bool:
            return True

    class Plain:
        def uses_chat_roles(self) -> bool:
            return False

    assert continues_a_plain_prompt(Plain())
    assert not continues_a_plain_prompt(Chat())
    assert not continues_a_plain_prompt(DummyProvider())
    assert not continues_a_plain_prompt(None)


def test_plain_completion_truncates_generated_prompt_label_echoes() -> None:
    postprocessor = ResponsePostprocessor()

    processed = postprocessor.process(
        "A concise answer.\nQuestion: repeated prompt\nAnswer: repeated answer",
        plain_completion=True,
    )

    assert processed.visible_response == "A concise answer."


def test_plain_completion_removes_leading_answer_label() -> None:
    postprocessor = ResponsePostprocessor()

    processed = postprocessor.process("Answer: A concise answer.", plain_completion=True)

    assert processed.visible_response == "A concise answer."


def test_plain_completion_truncates_assistant_self_echo_lines() -> None:
    postprocessor = ResponsePostprocessor()

    processed = postprocessor.process("A concise answer.\nAssistant is a repeated label.", plain_completion=True)

    assert processed.visible_response == "A concise answer."


def test_plain_completion_normalizes_common_project_name_variants() -> None:
    postprocessor = ResponsePostprocessor()

    processed = postprocessor.process("PROJECT-KAGAYA helps locally.", plain_completion=True)

    assert processed.visible_response == "PROJECT-HIORI helps locally."


def test_plain_completion_collapses_repeated_comma_word_tails() -> None:
    postprocessor = ResponsePostprocessor()

    processed = postprocessor.process("It writes guide, guide, guide, guide,", plain_completion=True)

    assert processed.visible_response == "It writes guide"
