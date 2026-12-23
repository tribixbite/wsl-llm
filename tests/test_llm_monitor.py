import importlib.util
import json
import pathlib
import unittest


SCRIPT = pathlib.Path(__file__).parents[1] / "scripts" / "llm-monitor.py"
SPEC = importlib.util.spec_from_file_location("llm_monitor", SCRIPT)
MONITOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MONITOR)


class ReasoningCompatibilityTests(unittest.TestCase):
    def test_full_chat_message_uses_reasoning_content(self):
        source = {
            "choices": [{"message": {
                "role": "assistant",
                "reasoning": "think separately",
                "content": "final answer",
            }}]
        }
        result = json.loads(MONITOR._compat_json_bytes(json.dumps(source).encode()))
        message = result["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "think separately")
        self.assertEqual(message["content"], "final answer")
        self.assertNotIn("reasoning", message)

    def test_streaming_delta_uses_reasoning_content(self):
        source = {"choices": [{"delta": {"reasoning": "thinking"}}]}
        line = b"data: " + json.dumps(source).encode() + b"\n"
        result = MONITOR._compat_sse_line(line)
        payload = json.loads(result.decode().removeprefix("data: "))
        delta = payload["choices"][0]["delta"]
        self.assertEqual(delta, {"reasoning_content": "thinking"})

    def test_content_delta_and_done_are_unchanged(self):
        source = {"choices": [{"delta": {"content": "answer"}}]}
        line = b"data: " + json.dumps(source).encode() + b"\n"
        payload = json.loads(MONITOR._compat_sse_line(line).decode().removeprefix("data: "))
        self.assertEqual(payload["choices"][0]["delta"], {"content": "answer"})
        self.assertEqual(MONITOR._compat_sse_line(b"data: [DONE]\n"), b"data: [DONE]\n")

    def test_existing_reasoning_content_wins(self):
        source = {"choices": [{"message": {
            "reasoning": "new",
            "reasoning_content": "existing",
            "content": "answer",
        }}]}
        result = MONITOR._openai_reasoning_compat(source)
        self.assertEqual(result["choices"][0]["message"]["reasoning_content"], "existing")
        self.assertNotIn("reasoning", result["choices"][0]["message"])


class AgentTrafficTests(unittest.TestCase):
    """Tool calls, usage and images in the three API formats coding agents use."""

    def feed(self, *events):
        sniff = MONITOR.StreamSniffer()
        for event in events:
            sniff.feed(event)
        return sniff

    def test_chat_stream_tool_call(self):
        call = lambda **f: {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": f}]}}]}
        sniff = self.feed(call(name="read"), call(arguments='{"path":'), call(arguments='"a"}'))
        self.assertEqual(sniff.reply_text(), '[tool call] read({"path":"a"})')
        self.assertEqual(sniff.ntok, 3)

    def test_anthropic_stream(self):
        sniff = self.feed(
            {"type": "message_start", "message": {"usage": {
                "input_tokens": 5, "cache_read_input_tokens": 95, "output_tokens": 0}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "name": "ls"}},
            {"type": "content_block_delta", "index": 2, "delta": {"partial_json": "{}"}},
            {"type": "message_delta", "usage": {"output_tokens": 7}})
        self.assertEqual(sniff.reply_text(), "ok\n[tool call] ls({})")
        self.assertEqual("".join(sniff.reason), "hm")
        self.assertEqual((sniff.usage["prompt_tokens"], sniff.usage["completion_tokens"]), (100, 7))
        self.assertEqual(sniff.usage["prompt_tokens_details"]["cached_tokens"], 95)

    def test_responses_stream(self):
        sniff = self.feed(
            {"type": "response.output_text.delta", "output_index": 0, "delta": "hi"},
            {"type": "response.output_item.added", "output_index": 1,
             "item": {"type": "function_call", "name": "shell"}},
            {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": "{}"},
            {"type": "response.completed", "response": {"usage": {
                "input_tokens": 10, "output_tokens": 3, "input_tokens_details": {"cached_tokens": 8}}}})
        self.assertEqual(sniff.reply_text(), "hi\n[tool call] shell({})")
        self.assertEqual(sniff.usage["prompt_tokens"], 10)
        self.assertEqual(sniff.usage["prompt_tokens_details"]["cached_tokens"], 8)

    def test_resent_image_is_stored_once(self):
        uri = "data:image/png;base64,aGVsbG8="
        saved, MONITOR._img_save = MONITOR._img_save, lambda *a: None
        try:
            chat = MONITOR._harvest({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": uri}}]}]})
            anthropic = MONITOR._harvest({"system": "s", "messages": [{"role": "user", "content": [
                {"type": "tool_result", "content": [{"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": "aGVsbG8="}}]}]}]})
            responses = MONITOR._harvest({"input": [{"role": "user", "content": [
                {"type": "input_image", "image_url": uri}]}]})
        finally:
            MONITOR._img_save = saved
        self.assertEqual(chat[0], "user: look")
        ids = {imgs[0]["id"] for _, imgs in (chat, anthropic, responses)}
        self.assertEqual(len(ids), 1)

    def test_tool_history_is_readable(self):
        text, _ = MONITOR._harvest({"messages": [
            {"role": "assistant", "content": None,
             "tool_calls": [{"function": {"name": "ls", "arguments": "{}"}}]},
            {"role": "tool", "content": "a.txt"}]})
        self.assertEqual(text, "assistant: [tool call] ls({})\ntool: a.txt")


if __name__ == "__main__":
    unittest.main()
