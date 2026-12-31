# Bridges and front ends

A chat app or an editor of your own needs the agent's replies, its questions, and the original bytes of a file, and the text of a terminal does not carry them safely.

## A bridge

localharness gives a bridge all three over the Agent Client Protocol (ACP).

1. A bridge drives `localharness acp`: `initialize`, `session/new`, `session/prompt`, and the reply arrives as `agent_message_chunk` updates.
2. Questions arrive as `session/request_permission`.
3. An exported artifact arrives as a resource link on the call's `tool_call_update`; a bridge uploads the bytes it hashed against `_meta` `localharness.digest`, under the link's name, and never posts the URI or a result's text, which hold your home path. When core refuses, the text item `artifact {id} could not be delivered: {why}` stands in place of the link; it holds no path, so a bridge posts it.

   It is never the first text item of a result that has output; do not recognise it by its words alone.
4. An ACP client is counted as the person at the machine unless the harness's own agent launched it.
5. Not yet: `session/load` is not offered (resume is separate work), one process serves one folder and one conversation, and only images you send in are read.

## A fork

localharness leaves a new chat app or channel to a fork.

6. A fork that adds a chat app implements `ChatAdapter`, `send_file` included; a channel of its own reads `artifact_roots`, calls `locate` and `read`, and says `ARTIFACT_FAILED_LINE` with `ArtifactRefused.why`. Today a second chat platform shares the `dispatch.discord.*` settings.
