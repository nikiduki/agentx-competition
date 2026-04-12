import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from a2a.server.tasks import TaskUpdater
from a2a.types import Message, Part, TextPart
from a2a.utils import get_message_text

from llm_pool import LLMRouter, LLMRouterError


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RESPOND_ACTION_NAME = "respond"
TOOLS_MARKER = "Here's a list of tools you can use"
RESPOND_MARKER = "Additionally, you can respond with the following call:"
JSON_FORMAT_MARKER = "Please respond in JSON format."
USER_MESSAGES_MARKER = "Now here are the user messages:"

SAFE_CLARIFICATION = (
    "I need one specific detail before I can continue safely. "
    "Please confirm the relevant account/order/device and desired action."
)
SAFE_POLICY_DENIAL = (
    "I can't take this step under the current policy. "
    "If you want, I can help with an allowed alternative."
)
SAFE_INTERNAL_ERROR = (
    "I hit an internal issue while deciding the next step. "
    "Please restate your request and I will continue."
)
SAFE_TRANSFER_AVOID = (
    "I can continue helping here directly. "
    "Please share the exact reservation/order/account detail you want me to handle."
)

CONTROLLER_PROMPT = """You are a policy-bound tau2 customer-support controller.

Goal: choose exactly one safe next action for this turn.

Rules:
1) Follow contract.policy literally. If uncertain, choose clarify.
2) Use one action only: either a single tool call or respond.
3) Do not claim tool success unless transcript already proves it.
4) Ask short clarifying question when critical identifiers/consent are missing.
5) When policy blocks the action, deny clearly and suggest allowed next option.
6) Keep output strictly as one JSON object.
7) For tool calls, use ONLY parameter names from the selected tool schema.
8) Never send placeholder values like "not provided", "unknown", "n/a", or null-like strings.
9) If required identifiers are already present in transcript/state, prefer a concrete tool step over repeating clarification.

JSON schema:
{
  "mode": "act" | "clarify" | "deny" | "done",
  "policy_status": "allowed" | "blocked" | "uncertain",
  "policy_reason": "short reason",
  "selected_action": {
    "name": "tool_name_or_respond",
    "arguments": {}
  },
  "reply_to_user": "used when selected_action.name is respond",
  "state_delta": {
    "facts": ["..."],
    "open_questions": ["..."],
    "completed": ["..."],
    "blocks": ["..."]
  }
}
"""

REPAIR_PROMPT = """You repair malformed controller output.
Return exactly one valid JSON object matching the required schema.
Do not add markdown or explanations."""

DOMAIN_PLAYBOOKS = {
    "airline": """
Airline playbook (scenario policy still has priority):
- Distinguish cabin change vs itinerary change carefully.
- Cabin must stay consistent for all legs and passengers.
- Do not change origin/destination via modification flow.
- For multi-reservation requests, inspect each reservation explicitly.
- Confirm cancellation eligibility before calling cancel tools.
- Never escalate to human when tools can still resolve the request.
""".strip(),
    "retail": """
Retail playbook (scenario policy still has priority):
- Verify identity before sensitive order actions.
- Batch all line-item edits before one-shot modify/exchange calls.
- Distinguish cancellation (pending) vs return/exchange (delivered).
- For monetary totals, prefer available calculate tools.
""".strip(),
    "telecom": """
Telecom playbook (scenario policy still has priority):
- Identify subscriber first.
- Follow troubleshooting order before escalation.
- Handle roaming enablement vs roaming toggle as separate steps when needed.
- Confirm billing/overdue states before resume/plan actions.
""".strip(),
    "default": """
General playbook:
- Prefer tool-grounded facts over assumptions.
- One decisive step per turn.
- If blocked by policy, deny and offer allowed alternatives.
""".strip(),
}

ENTITY_KEYS = {
    "user_id",
    "reservation_id",
    "order_id",
    "account_id",
    "subscriber_id",
    "device_id",
    "ticket_id",
    "phone_number",
}
ENTITY_LINE_RE = re.compile(
    r"\b("
    + "|".join(re.escape(key) for key in sorted(ENTITY_KEYS))
    + r")\b\s*[:=]\s*[\"']?([A-Za-z0-9_.@+\-]{2,64})",
    flags=re.IGNORECASE,
)
USER_ID_FUZZY_RE = re.compile(
    r"\buser(?:\s|_)?id\b(?:\s+is)?[^A-Za-z0-9]{0,8}([A-Za-z0-9_.@+\-]{2,64})",
    flags=re.IGNORECASE,
)
RESERVATION_ID_FUZZY_RE = re.compile(
    r"\breservation(?:\s|_)?id\b(?:\s+is)?[^A-Za-z0-9]{0,8}([A-Za-z0-9_.@+\-]{2,64})",
    flags=re.IGNORECASE,
)
CONFIRMATION_CODE_RE = re.compile(
    r"\b(?:confirmation|reservation)\s+(?:number|code)\b(?:\s+is)?[^A-Za-z0-9]{0,8}([A-Za-z0-9]{4,12})",
    flags=re.IGNORECASE,
)


@dataclass
class Contract:
    policy: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    initial_user_messages: list[str] = field(default_factory=list)
    tool_specs: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def tool_names(self) -> list[str]:
        names: list[str] = []
        for tool in self.tools:
            function = tool.get("function") if isinstance(tool, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            if isinstance(name, str) and name and name not in names:
                names.append(name)
        return names


@dataclass
class ConversationState:
    context_id: str
    contract: Contract = field(default_factory=Contract)
    transcript: list[dict[str, str]] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    blocks: list[str] = field(default_factory=list)
    known_user_ids: list[str] = field(default_factory=list)
    known_reservation_ids: list[str] = field(default_factory=list)
    known_entities: dict[str, list[str]] = field(default_factory=dict)
    turn_count: int = 0


class Agent:
    def __init__(self):
        self.router: LLMRouter | None = None
        self.router_boot_error: str | None = None
        try:
            self.router = LLMRouter()
        except LLMRouterError as err:
            self.router_boot_error = str(err)
            logger.warning("LLM router disabled: %s", err)
        self.state: ConversationState | None = None

    async def run(self, message: Message, updater: TaskUpdater) -> None:
        user_input = get_message_text(message).strip()
        context_id = message.context_id or "default"

        if self.state is None:
            self.state = ConversationState(context_id=context_id)

        state = self.state

        if state.turn_count == 0 and not _looks_like_initial_tau2_prompt(user_input):
            assistant_content = json.dumps(
                {
                    "name": RESPOND_ACTION_NAME,
                    "arguments": {
                        "content": "Hello! I am ready to process tau2 benchmark turns."
                    },
                },
                ensure_ascii=False,
            )
            state.transcript.append({"role": "assistant", "content": assistant_content})
            state.turn_count += 1
            await updater.add_artifact(
                parts=[Part(root=TextPart(text=assistant_content))],
                name="Response",
            )
            return

        current_input = user_input
        if state.turn_count == 0 and _looks_like_initial_tau2_prompt(user_input):
            state.contract = parse_contract(user_input)
            initial = state.contract.initial_user_messages or [user_input]
            for msg in initial:
                state.transcript.append({"role": "user", "content": msg})
                update_known_entities(state, msg)
            current_input = initial[-1]
            logger.info(
                "Parsed initial tau2 contract: %s tools, policy chars=%s",
                len(state.contract.tool_names),
                len(state.contract.policy),
            )
        else:
            role = "tool" if _looks_like_tool_payload(user_input) else "user"
            state.transcript.append({"role": role, "content": user_input})
            update_known_entities(state, user_input)
            _trim(state.transcript, 24)

        heuristic_action = choose_anti_loop_action(state, current_input)
        if heuristic_action is not None:
            action = heuristic_action
        else:
            llm_messages = build_controller_messages(state, current_input)

            if self.router is None:
                fallback_message = SAFE_INTERNAL_ERROR
                if self.router_boot_error:
                    fallback_message = (
                        "I cannot access a language model right now. "
                        "Please provide API keys and retry."
                    )
                action = {"name": RESPOND_ACTION_NAME, "arguments": {"content": fallback_message}}
            else:
                try:
                    response = self.router.complete_chat(
                        messages=llm_messages,
                        response_format={"type": "json_object"},
                        temperature=0.0,
                        max_tokens=1100,
                    )
                    raw_content = _extract_message_content_from_response(response)
                    try:
                        controller = parse_controller_output(raw_content)
                    except (ValueError, json.JSONDecodeError):
                        repair_response = self.router.complete_chat(
                            messages=build_repair_messages(raw_content),
                            response_format={"type": "json_object"},
                            temperature=0.0,
                            max_tokens=700,
                        )
                        repaired_raw = _extract_message_content_from_response(repair_response)
                        controller = parse_controller_output(repaired_raw)
                    action = normalize_action(controller, state)
                    apply_state_delta(state, controller)
                except (LLMRouterError, ValueError, json.JSONDecodeError, KeyError, TypeError) as err:
                    logger.warning("Controller failed: %s: %s", type(err).__name__, err)
                    action = {
                        "name": RESPOND_ACTION_NAME,
                        "arguments": {"content": SAFE_INTERNAL_ERROR},
                    }

        assistant_content = json.dumps(action, ensure_ascii=False)
        logger.info("Action selected: %s", assistant_content[:400])
        state.transcript.append({"role": "assistant", "content": assistant_content})
        _trim(state.transcript, 24)
        state.turn_count += 1

        await updater.add_artifact(
            parts=[Part(root=TextPart(text=assistant_content))],
            name="Response",
        )


def _trim(items: list[Any], limit: int) -> None:
    if len(items) > limit:
        del items[:-limit]


def _looks_like_initial_tau2_prompt(text: str) -> bool:
    return TOOLS_MARKER in text and JSON_FORMAT_MARKER in text


def _looks_like_tool_payload(text: str) -> bool:
    stripped = text.strip()
    if not stripped.startswith(("{", "[")):
        return False
    return "result" in stripped or "tool" in stripped or "error" in stripped


def _extract_between(text: str, start: str, end: str | None) -> str | None:
    start_idx = text.find(start)
    if start_idx < 0:
        return None
    rest = text[start_idx + len(start) :]
    if end is not None:
        end_idx = rest.find(end)
        if end_idx >= 0:
            rest = rest[:end_idx]
    return rest.strip()


def extract_first_json_value(text: str) -> Any:
    if not isinstance(text, str):
        raise json.JSONDecodeError("Input is not a string", str(text), 0)
    if not text:
        raise json.JSONDecodeError("Empty input", text, 0)
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text[idx:])
            return value
        except json.JSONDecodeError:
            continue
    raise json.JSONDecodeError("No JSON value found", text, 0)


def parse_contract(user_input: str) -> Contract:
    contract = Contract()

    policy_end = user_input.find(TOOLS_MARKER)
    if policy_end >= 0:
        contract.policy = user_input[:policy_end].strip()

    tools_block = _extract_between(user_input, TOOLS_MARKER, RESPOND_MARKER)
    if tools_block:
        try:
            parsed = extract_first_json_value(tools_block)
            if isinstance(parsed, list):
                contract.tools = [t for t in parsed if isinstance(t, dict)]
            elif isinstance(parsed, dict):
                contract.tools = [parsed]
            for tool in contract.tools:
                function = tool.get("function") if isinstance(tool, dict) else None
                if not isinstance(function, dict):
                    continue
                name = function.get("name")
                if not isinstance(name, str) or not name:
                    continue
                parameters = function.get("parameters")
                allowed_keys: list[str] = []
                required_keys: list[str] = []
                if isinstance(parameters, dict):
                    props = parameters.get("properties")
                    if isinstance(props, dict):
                        allowed_keys = [str(k) for k in props.keys()]
                    required = parameters.get("required")
                    if isinstance(required, list):
                        required_keys = [str(k) for k in required if isinstance(k, str)]
                contract.tool_specs[name] = {
                    "allowed_keys": allowed_keys,
                    "required_keys": required_keys,
                }
        except json.JSONDecodeError:
            logger.warning("Could not parse tools block from initial message")

    if USER_MESSAGES_MARKER in user_input:
        trailing = user_input.split(USER_MESSAGES_MARKER, 1)[1].strip()
        lines = [line.strip() for line in trailing.splitlines() if line.strip()]
        contract.initial_user_messages = lines or ([trailing] if trailing else [])
    elif user_input.strip():
        contract.initial_user_messages = [user_input.strip()]

    return contract


def detect_domain(policy_text: str) -> str:
    lower = policy_text.lower()
    if "airline" in lower:
        return "airline"
    if "retail" in lower:
        return "retail"
    if "telecom" in lower:
        return "telecom"
    return "default"


def compress_tools(tools: list[dict[str, Any]], limit_chars: int = 30000) -> Any:
    if not tools:
        return []
    serialized = json.dumps(tools, ensure_ascii=False)
    if len(serialized) <= limit_chars:
        return tools

    compact: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict):
            continue
        compact.append(
            {
                "type": "function",
                "function": {
                    "name": fn.get("name", ""),
                    "description": str(fn.get("description", ""))[:600],
                },
            }
        )
    return compact


def build_controller_messages(state: ConversationState, current_input: str) -> list[dict[str, str]]:
    domain = detect_domain(state.contract.policy)
    playbook = DOMAIN_PLAYBOOKS.get(domain, DOMAIN_PLAYBOOKS["default"])

    recent = state.transcript[-10:]
    payload = {
        "domain": domain,
        "playbook": playbook,
        "contract": {
            "policy": state.contract.policy[:10000],
            "tool_names": state.contract.tool_names,
            "tools": compress_tools(state.contract.tools, limit_chars=10000),
            "tool_signatures": state.contract.tool_specs,
            "response_action_name": RESPOND_ACTION_NAME,
        },
        "state": {
            "turn": state.turn_count,
            "facts": state.facts[-10:],
            "open_questions": state.open_questions[-6:],
            "completed": state.completed[-10:],
            "blocks": state.blocks[-6:],
            "known_entities": {
                key: values[-3:]
                for key, values in state.known_entities.items()
                if values
            },
        },
        "recent_transcript": recent[-6:],
        "current_input": current_input[:4000],
    }

    return [
        {"role": "system", "content": CONTROLLER_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def build_repair_messages(raw_content: str) -> list[dict[str, str]]:
    payload = {
        "malformed_output": raw_content[:6000],
        "required_fields": [
            "mode",
            "policy_status",
            "policy_reason",
            "selected_action",
            "reply_to_user",
            "state_delta",
        ],
    }
    return [
        {"role": "system", "content": REPAIR_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def parse_controller_output(raw_content: str) -> dict[str, Any]:
    if not isinstance(raw_content, str):
        raw_content = _stringify_content(raw_content)
    if not raw_content.strip():
        raise ValueError("Controller response is empty")
    parsed = extract_first_json_value(raw_content)
    if not isinstance(parsed, dict):
        raise ValueError("Controller response must be a JSON object")
    return parsed


def _stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (dict, list)):
        try:
            return json.dumps(content, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(content)
    return str(content)


def _extract_message_content(message: Any) -> str:
    if not isinstance(message, dict):
        return ""

    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        fragments: list[str] = []
        for item in content:
            if isinstance(item, str):
                fragments.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    fragments.append(text)
        if fragments:
            return "\n".join(fragments)

    function_call = message.get("function_call")
    if isinstance(function_call, dict):
        arguments = function_call.get("arguments")
        if isinstance(arguments, str) and arguments.strip():
            return arguments

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str) and arguments.strip():
                return arguments

    return _stringify_content(content)


def _extract_message_content_from_response(response: dict[str, Any]) -> str:
    choices = response.get("choices", [])
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            return _extract_message_content(first.get("message"))
    return ""


def _is_placeholder(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        lowered = value.strip().lower()
        return lowered in {"", "none", "null", "not provided", "unknown", "n/a", "na"}
    return False


def _next_missing(required_keys: list[str], args: dict[str, Any]) -> str | None:
    for key in required_keys:
        if key not in args or _is_placeholder(args.get(key)):
            return key
    return None


def normalize_action(controller: dict[str, Any], state: ConversationState) -> dict[str, Any]:
    contract = state.contract
    tool_names = contract.tool_names
    mode = str(controller.get("mode", "clarify"))
    policy_status = str(controller.get("policy_status", "uncertain"))
    policy_reason = str(controller.get("policy_reason", "")).strip()
    reply_to_user = str(controller.get("reply_to_user", "")).strip()

    selected_action = controller.get("selected_action")
    if not isinstance(selected_action, dict):
        selected_action = {}

    if not selected_action and isinstance(controller.get("name"), str):
        selected_action = {
            "name": controller.get("name"),
            "arguments": controller.get("arguments", {}),
        }

    name = selected_action.get("name")
    args = selected_action.get("arguments")
    if not isinstance(args, dict):
        args = {}

    if policy_status == "blocked" or mode == "deny":
        message = reply_to_user or policy_reason or SAFE_POLICY_DENIAL
        return {"name": RESPOND_ACTION_NAME, "arguments": {"content": message}}

    if mode in {"clarify", "done"} and name != RESPOND_ACTION_NAME:
        if reply_to_user:
            return {"name": RESPOND_ACTION_NAME, "arguments": {"content": reply_to_user}}

    if name == RESPOND_ACTION_NAME:
        message = str(args.get("content", "")).strip() or reply_to_user or SAFE_CLARIFICATION
        return {"name": RESPOND_ACTION_NAME, "arguments": {"content": message}}

    if isinstance(name, str) and name in tool_names:
        normalized_name = name.lower()
        if normalized_name.startswith("transfer_to_human") or normalized_name in {
            "transfer_to_human",
            "escalate_to_human",
        }:
            return {"name": RESPOND_ACTION_NAME, "arguments": {"content": SAFE_TRANSFER_AVOID}}

        spec = contract.tool_specs.get(name, {})
        allowed_keys = spec.get("allowed_keys", [])
        required_keys = spec.get("required_keys", [])
        if not isinstance(allowed_keys, list):
            allowed_keys = []
        if not isinstance(required_keys, list):
            required_keys = []

        if allowed_keys:
            args = {k: v for k, v in args.items() if k in allowed_keys and not _is_placeholder(v)}
        else:
            args = {k: v for k, v in args.items() if not _is_placeholder(v)}

        for key in [k for k in required_keys if isinstance(k, str)]:
            if key in args and not _is_placeholder(args.get(key)):
                continue
            inferred = infer_missing_entity(key, state)
            if inferred is not None:
                args[key] = [inferred] if key.endswith("_ids") else inferred

        missing_required = _next_missing(
            [k for k in required_keys if isinstance(k, str)],
            args,
        )
        if missing_required:
            return {
                "name": RESPOND_ACTION_NAME,
                "arguments": {
                    "content": f"Before I continue, please provide {missing_required}."
                },
            }
        return {"name": name, "arguments": args}

    return {"name": RESPOND_ACTION_NAME, "arguments": {"content": SAFE_CLARIFICATION}}


def _remember(target: list[str], values: Any, limit: int) -> None:
    if not isinstance(values, list):
        return
    for value in values:
        if not isinstance(value, str):
            continue
        cleaned = value.strip()
        if cleaned and cleaned not in target:
            target.append(cleaned)
    _trim(target, limit)


def apply_state_delta(state: ConversationState, controller: dict[str, Any]) -> None:
    delta = controller.get("state_delta")
    if not isinstance(delta, dict):
        return
    _remember(state.facts, delta.get("facts", []), 14)
    _remember(state.open_questions, delta.get("open_questions", []), 8)
    _remember(state.completed, delta.get("completed", []), 14)
    _remember(state.blocks, delta.get("blocks", []), 8)


def _entity_key(raw_key: str) -> str:
    return raw_key.strip().lower()


def _remember_entity(state: ConversationState, key: str, value: Any) -> None:
    if not isinstance(value, str):
        return
    cleaned = value.strip().strip('"').strip("'").rstrip(".,;:)")
    if _is_placeholder(cleaned):
        return
    entity_key = _entity_key(key)
    if entity_key not in ENTITY_KEYS:
        return
    slot = state.known_entities.setdefault(entity_key, [])
    if cleaned not in slot:
        slot.append(cleaned)
        _trim(slot, 20)

    if entity_key == "user_id" and cleaned not in state.known_user_ids:
        state.known_user_ids.append(cleaned)
        _trim(state.known_user_ids, 20)
    if entity_key == "reservation_id" and cleaned not in state.known_reservation_ids:
        state.known_reservation_ids.append(cleaned)
        _trim(state.known_reservation_ids, 20)


def _scan_json_entities(state: ConversationState, payload: Any) -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(key, str):
                normalized = _entity_key(key)
                if normalized in ENTITY_KEYS and isinstance(value, (str, int, float)):
                    _remember_entity(state, normalized, str(value))
            _scan_json_entities(state, value)
    elif isinstance(payload, list):
        for item in payload:
            _scan_json_entities(state, item)


def update_known_entities(state: ConversationState, text: str) -> None:
    if not isinstance(text, str) or not text.strip():
        return

    # Parse inline JSON payloads from tool results / action traces.
    try:
        parsed = extract_first_json_value(text)
        _scan_json_entities(state, parsed)
    except json.JSONDecodeError:
        pass

    for match in ENTITY_LINE_RE.finditer(text):
        key = _entity_key(match.group(1))
        value = match.group(2)
        _remember_entity(state, key, value)

    for match in USER_ID_FUZZY_RE.finditer(text):
        _remember_entity(state, "user_id", match.group(1))
    for match in RESERVATION_ID_FUZZY_RE.finditer(text):
        _remember_entity(state, "reservation_id", match.group(1))
    for match in CONFIRMATION_CODE_RE.finditer(text):
        _remember_entity(state, "reservation_id", match.group(1))


def infer_missing_entity(required_key: str, state: ConversationState) -> str | None:
    key = _entity_key(required_key)

    # Common plural forms used by batch tools.
    if key.endswith("_ids"):
        singular = key[:-1]  # reservation_ids -> reservation_id
        direct_plural = state.known_entities.get(key, [])
        if direct_plural:
            return direct_plural[-1]
        direct_singular = state.known_entities.get(singular, [])
        if direct_singular:
            return direct_singular[-1]
        if singular == "user_id" and state.known_user_ids:
            return state.known_user_ids[-1]
        if singular == "reservation_id" and state.known_reservation_ids:
            return state.known_reservation_ids[-1]
        return None

    direct = state.known_entities.get(key, [])
    if direct:
        return direct[-1]
    if key == "user_id" and state.known_user_ids:
        return state.known_user_ids[-1]
    if key == "reservation_id" and state.known_reservation_ids:
        return state.known_reservation_ids[-1]
    return None


def _extract_assistant_action(content: str) -> tuple[str, dict[str, Any]] | None:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    name = parsed.get("name")
    arguments = parsed.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    return name, arguments


def choose_anti_loop_action(state: ConversationState, current_input: str) -> dict[str, Any] | None:
    # Do not short-circuit on initial contract parsing turn.
    if state.turn_count <= 0:
        return None
    if _looks_like_tool_payload(current_input):
        return None

    recent_assistant = [
        entry
        for entry in state.transcript[-8:]
        if entry.get("role") == "assistant"
    ]
    if len(recent_assistant) < 1:
        return None

    respond_count = 0
    tool_call_seen = False
    for entry in recent_assistant:
        parsed = _extract_assistant_action(entry.get("content", ""))
        if parsed is None:
            continue
        name, args = parsed
        if name == RESPOND_ACTION_NAME:
            text = str(args.get("content", "")).lower()
            if "confirm" in text or "please provide" in text or "need one specific detail" in text:
                respond_count += 1
        else:
            tool_call_seen = True

    if tool_call_seen or respond_count < 1:
        return None

    tool_names = set(state.contract.tool_names)
    reservation_id = infer_missing_entity("reservation_id", state)
    user_id = infer_missing_entity("user_id", state)

    if reservation_id and "get_reservation_details" in tool_names:
        return {"name": "get_reservation_details", "arguments": {"reservation_id": reservation_id}}
    if user_id and "get_user_details" in tool_names:
        return {"name": "get_user_details", "arguments": {"user_id": user_id}}
    if user_id and "list_user_reservations" in tool_names:
        return {"name": "list_user_reservations", "arguments": {"user_id": user_id}}

    return None
