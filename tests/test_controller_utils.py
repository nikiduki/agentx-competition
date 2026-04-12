import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import (  # noqa: E402
    Contract,
    ConversationState,
    RESPOND_ACTION_NAME,
    choose_anti_loop_action,
    extract_first_json_value,
    normalize_action,
    parse_controller_output,
    parse_contract,
    update_known_entities,
)


def test_parse_contract_extracts_policy_tools_and_user_lines():
    prompt = """AIRLINE AGENT POLICY\nRule A\n
Here's a list of tools you can use (you can use at most one tool at a time):
[
  {"type":"function","function":{"name":"find_user","description":"Find user","parameters":{"type":"object"}}},
  {"type":"function","function":{"name":"update_reservation","description":"Update reservation","parameters":{"type":"object"}}}
]

Additionally, you can respond with the following call:
{\"type\":\"function\",\"function\":{\"name\":\"respond\"}}

Please respond in JSON format.
Now here are the user messages:
User: help me
"""
    contract = parse_contract(prompt)
    assert "AIRLINE AGENT POLICY" in contract.policy
    assert set(contract.tool_names) == {"find_user", "update_reservation"}
    assert contract.initial_user_messages[-1] == "User: help me"


def _state_with_tools(*tool_names: str) -> ConversationState:
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "parameters": {
                    "type": "object",
                    "properties": {"user_id": {"type": "string"}, "reservation_id": {"type": "string"}, "x": {"type": "string"}},
                    "required": ["user_id"],
                },
            },
        }
        for name in tool_names
    ]
    contract = Contract(tools=tools)
    # parse_contract normally populates tool_specs; tests can set manually.
    for name in tool_names:
        contract.tool_specs[name] = {
            "allowed_keys": ["user_id", "reservation_id", "x"],
            "required_keys": ["user_id"],
        }
    return ConversationState(context_id="ctx", contract=contract)


def test_normalize_action_blocks_on_policy_blocked():
    state = _state_with_tools("update_reservation")
    controller = {
        "mode": "deny",
        "policy_status": "blocked",
        "policy_reason": "not eligible",
        "selected_action": {"name": "update_reservation", "arguments": {"id": "1"}},
    }
    action = normalize_action(controller, state)
    assert action["name"] == RESPOND_ACTION_NAME
    assert "not eligible" in action["arguments"]["content"]


def test_normalize_action_falls_back_for_unknown_tool():
    state = _state_with_tools("known_tool")
    controller = {
        "mode": "act",
        "policy_status": "allowed",
        "selected_action": {"name": "unknown_tool", "arguments": {"a": 1}},
    }
    action = normalize_action(controller, state)
    assert action["name"] == RESPOND_ACTION_NAME


def test_normalize_action_accepts_known_tool():
    state = _state_with_tools("known_tool")
    controller = {
        "mode": "act",
        "policy_status": "allowed",
        "selected_action": {"name": "known_tool", "arguments": {"x": "y"}},
    }
    action = normalize_action(controller, state)
    assert action == {"name": RESPOND_ACTION_NAME, "arguments": {"content": "Before I continue, please provide user_id."}}


def test_normalize_action_autofills_required_id_from_known_entities():
    state = _state_with_tools("known_tool")
    update_known_entities(state, '{"user_id":"user_123"}')
    controller = {
        "mode": "act",
        "policy_status": "allowed",
        "selected_action": {"name": "known_tool", "arguments": {"x": "y"}},
    }
    action = normalize_action(controller, state)
    assert action == {"name": "known_tool", "arguments": {"x": "y", "user_id": "user_123"}}


def test_normalize_action_filters_unknown_and_placeholder_args():
    state = _state_with_tools("known_tool")
    update_known_entities(state, '{"user_id":"user_321"}')
    controller = {
        "mode": "act",
        "policy_status": "allowed",
        "selected_action": {
            "name": "known_tool",
            "arguments": {
                "x": "ok",
                "user_id": "unknown",
                "reservation_id": "not provided",
                "bad_field": "drop",
            },
        },
    }
    action = normalize_action(controller, state)
    assert action == {"name": "known_tool", "arguments": {"x": "ok", "user_id": "user_321"}}


def test_update_known_entities_extracts_fuzzy_user_and_reservation_ids():
    state = _state_with_tools("known_tool")
    update_known_entities(
        state,
        "The relevant order is reservation ID EHGLP3 under my account, user ID emma_kim_9957.",
    )
    assert state.known_user_ids[-1] == "emma_kim_9957"
    assert state.known_reservation_ids[-1] == "EHGLP3"


def test_update_known_entities_extracts_confirmation_number():
    state = _state_with_tools("known_tool")
    update_known_entities(
        state,
        "Please cancel my reservation with confirmation number EHGLP3. User ID is emma_kim_9957.",
    )
    assert state.known_user_ids[-1] == "emma_kim_9957"
    assert state.known_reservation_ids[-1] == "EHGLP3"


def test_choose_anti_loop_action_calls_reservation_lookup():
    state = _state_with_tools("get_reservation_details")
    state.turn_count = 3
    state.transcript = [
        {
            "role": "assistant",
            "content": '{"name":"respond","arguments":{"content":"Please confirm the reservation id is correct."}}',
        },
        {
            "role": "assistant",
            "content": '{"name":"respond","arguments":{"content":"I need one specific detail before I can continue safely."}}',
        },
    ]
    update_known_entities(state, "Reservation ID EHGLP3")

    action = choose_anti_loop_action(state, "Yes, reservation ID is EHGLP3")
    assert action == {
        "name": "get_reservation_details",
        "arguments": {"reservation_id": "EHGLP3"},
    }


def test_parse_controller_output_handles_none_as_empty():
    try:
        parse_controller_output(None)  # type: ignore[arg-type]
        raise AssertionError("Expected ValueError")
    except ValueError as exc:
        assert "empty" in str(exc).lower()


def test_extract_first_json_value_non_string_is_json_error():
    try:
        extract_first_json_value(None)  # type: ignore[arg-type]
        raise AssertionError("Expected JSONDecodeError")
    except Exception as exc:  # noqa: BLE001
        assert type(exc).__name__ == "JSONDecodeError"


def test_normalize_action_handles_non_list_tool_specs():
    state = _state_with_tools("known_tool")
    state.contract.tool_specs["known_tool"] = {
        "allowed_keys": None,
        "required_keys": None,
    }
    controller = {
        "mode": "act",
        "policy_status": "allowed",
        "selected_action": {"name": "known_tool", "arguments": {"x": "y"}},
    }
    action = normalize_action(controller, state)
    assert action == {"name": "known_tool", "arguments": {"x": "y"}}


def test_normalize_action_autofills_plural_required_ids():
    state = _state_with_tools("batch_tool")
    state.contract.tool_specs["batch_tool"] = {
        "allowed_keys": ["reservation_ids", "x"],
        "required_keys": ["reservation_ids"],
    }
    update_known_entities(state, "Reservation ID EHGLP3")
    controller = {
        "mode": "act",
        "policy_status": "allowed",
        "selected_action": {"name": "batch_tool", "arguments": {"x": "y"}},
    }
    action = normalize_action(controller, state)
    assert action == {"name": "batch_tool", "arguments": {"x": "y", "reservation_ids": ["EHGLP3"]}}


def test_choose_anti_loop_action_triggers_after_single_clarification():
    state = _state_with_tools("get_reservation_details")
    state.turn_count = 2
    state.transcript = [
        {
            "role": "assistant",
            "content": '{"name":"respond","arguments":{"content":"Please provide reservation id to continue."}}',
        },
    ]
    update_known_entities(state, "Reservation ID EHGLP3")

    action = choose_anti_loop_action(state, "id: EHGLP3")
    assert action == {
        "name": "get_reservation_details",
        "arguments": {"reservation_id": "EHGLP3"},
    }
