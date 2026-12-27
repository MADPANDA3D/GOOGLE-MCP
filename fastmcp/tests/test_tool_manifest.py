import asyncio
import copy
import hashlib
import json

import google_mcp_server as gm
from tool_manifest import CATALOG_VERSION, STANDARD_NAVIGATION_TOOLS


def _canonical_hash(value):
    payload = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def test_provider_manifest_is_complete_deterministic_and_lossless():
    gm._current_tool_manifest.cache_clear()
    manifest = gm._current_tool_manifest()

    assert manifest["schemaVersion"] == "1.0.0"
    assert manifest["serviceId"] == "google"
    assert manifest["catalogVersion"] == CATALOG_VERSION
    assert CATALOG_VERSION == "google-2026.12.27.2"
    assert manifest["counts"] == {
        "raw": 154,
        "agentReady": 147,
        "legacy": 5,
        "hidden": 2,
    }
    assert len(manifest["tools"]) == 154
    assert manifest["descriptorHash"] == _canonical_hash(manifest["tools"])
    assert STANDARD_NAVIGATION_TOOLS <= {item["nativeToolName"] for item in manifest["tools"]}

    identity_projection = [
        {key: descriptor[key] for key in ("nativeToolName", "canonicalName", "aliases")}
        for descriptor in manifest["tools"]
    ]
    compatibility_projection = [
        {
            key: descriptor[key]
            for key in (
                "nativeToolName",
                "aliases",
                "inputSchema",
                "outputSchema",
                "annotations",
                "confirmation",
            )
        }
        for descriptor in manifest["tools"]
    ]
    prior_identity_projection = [
        item
        for item in identity_projection
        if item["nativeToolName"] != "gmail_save_attachment_to_drive"
    ]
    assert _canonical_hash(prior_identity_projection) == (
        "4e16f5f58f09417bf8a446fb235ece5dcef8d1044bd97824db170d229afb5ac8"
    )
    assert len(compatibility_projection) == 154

    identities = set()
    risks = {"read": 0, "write": 0, "destructive": 0}
    confirmed_tools = set()
    for descriptor in manifest["tools"]:
        assert descriptor["serviceId"] == "google"
        assert descriptor["canonicalName"] == (f"google.{descriptor['nativeToolName']}")
        assert descriptor["title"]
        assert descriptor["description"]
        assert descriptor["category"]
        assert descriptor["documentationUrl"].startswith("https://")
        assert descriptor["tier"] in {"agent_ready", "legacy", "hidden"}
        assert descriptor["inputSchema"]["type"] == "object"
        assert descriptor["outputSchema"]["type"] == "object"
        assert set(descriptor["annotations"]) == {
            "readOnlyHint",
            "destructiveHint",
            "openWorldHint",
            "idempotentHint",
        }
        if descriptor["annotations"]["destructiveHint"]:
            risks["destructive"] += 1
        elif descriptor["annotations"]["readOnlyHint"]:
            risks["read"] += 1
        else:
            risks["write"] += 1

        confirmation_required = "confirm" in descriptor["inputSchema"].get("properties", {})
        if confirmation_required:
            confirmed_tools.add(descriptor["nativeToolName"])
            assert descriptor["confirmation"]["required"] is True
            assert descriptor["confirmation"]["parameter"] == "confirm"
            assert descriptor["confirmation"]["exactPhrase"].startswith("CONFIRM GOOGLE ")
            assert "confirm=true" in descriptor["confirmation"]["when"]
            assert "portal.call_destructive_tool" in descriptor["confirmation"]["when"]
        else:
            assert descriptor["confirmation"]["required"] is False
            assert descriptor["confirmation"]["parameter"] is None

        unhashed = copy.deepcopy(descriptor)
        supplied_hash = unhashed.pop("descriptorHash")
        assert supplied_hash == _canonical_hash(unhashed)

        for identity in (
            descriptor["nativeToolName"],
            descriptor["canonicalName"],
            *descriptor["aliases"],
        ):
            normalized = identity.lower()
            assert normalized not in identities
            identities.add(normalized)

    assert risks == {"read": 85, "write": 19, "destructive": 50}
    assert len(confirmed_tools) == 55
    assert {
        descriptor["nativeToolName"]
        for descriptor in manifest["tools"]
        if descriptor["confirmation"]["required"]
        and not descriptor["annotations"]["destructiveHint"]
    } == {
        "calendar_update_calendar",
        "calendar_update_calendar_list_entry",
        "drive_create_comment",
        "gmail_modify_thread_labels",
        "gmail_untrash_message",
    }


def test_drive_copy_is_a_non_confirmed_write_for_portal_routing():
    descriptor = next(
        item
        for item in gm._current_tool_manifest()["tools"]
        if item["nativeToolName"] == "drive_copy_file"
    )

    assert descriptor["annotations"]["readOnlyHint"] is False
    assert descriptor["annotations"]["destructiveHint"] is False
    assert "confirm" not in descriptor["inputSchema"]["properties"]
    assert descriptor["confirmation"] == {
        "required": False,
        "parameter": None,
        "exactPhrase": None,
        "when": None,
    }


def test_gmail_unsubscribe_descriptors_split_safe_preview_from_confirmed_execution():
    by_name = {item["nativeToolName"]: item for item in gm._current_tool_manifest()["tools"]}
    preview = by_name["gmail_preview_one_click_unsubscribe"]
    execution = by_name["gmail_one_click_unsubscribe"]

    assert preview["tier"] == "agent_ready"
    assert preview["annotations"]["readOnlyHint"] is True
    assert preview["annotations"]["destructiveHint"] is False
    assert preview["confirmation"]["required"] is False
    assert execution["tier"] == "agent_ready"
    assert execution["annotations"]["destructiveHint"] is True
    assert execution["confirmation"]["required"] is True
    assert execution["confirmation"]["exactPhrase"] == (
        "CONFIRM GOOGLE GMAIL ONE CLICK UNSUBSCRIBE"
    )
    for descriptor in (preview, execution):
        properties = descriptor["inputSchema"]["properties"]
        assert properties["message_id"]["description"]
        assert properties["expected_mailbox"]["description"]


def test_gmail_drive_attachment_transfer_is_agent_ready_bounded_write():
    by_name = {item["nativeToolName"]: item for item in gm._current_tool_manifest()["tools"]}
    descriptor = by_name["gmail_save_attachment_to_drive"]

    assert descriptor["tier"] == "agent_ready"
    assert descriptor["category"] == "gmail"
    assert descriptor["annotations"]["readOnlyHint"] is False
    assert descriptor["annotations"]["destructiveHint"] is False
    assert descriptor["confirmation"]["required"] is False
    properties = descriptor["inputSchema"]["properties"]
    assert properties["drive_file_name"]["description"]
    assert properties["drive_parent_id"]["description"]
    assert properties["max_bytes"]["default"] == gm.MCP_GMAIL_ATTACHMENT_TRANSFER_MAX_BYTES


def test_gmail_update_draft_is_destructive_and_fails_closed_without_confirmation():
    descriptor = next(
        item
        for item in gm._current_tool_manifest()["tools"]
        if item["nativeToolName"] == "gmail_update_draft"
    )
    assert descriptor["annotations"]["destructiveHint"] is True
    assert descriptor["confirmation"]["required"] is True

    result = json.loads(
        asyncio.run(
            gm.gmail_update_draft(
                draft_id="synthetic-draft",
                to="nobody@example.invalid",
                subject="Synthetic subject",
                body="Synthetic body",
            )
        )
    )
    assert result["ok"] is False
    assert "confirm=true" in result["error"]["message"]


def test_gmail_attachment_descriptor_advertises_content_pagination():
    descriptor = next(
        item
        for item in gm._current_tool_manifest()["tools"]
        if item["nativeToolName"] == "gmail_get_attachment"
    )
    properties = descriptor["inputSchema"]["properties"]

    assert properties["offset"]["default"] == 0
    assert "decoded byte offset" in properties["offset"]["description"]
    assert properties["chunk_bytes"]["default"] == gm.DEFAULT_ATTACHMENT_CHUNK_BYTES
    assert "decoded attachment bytes" in properties["chunk_bytes"]["description"]


def test_calendar_create_event_descriptor_advertises_conference_and_update_options():
    descriptor = next(
        item
        for item in gm._current_tool_manifest()["tools"]
        if item["nativeToolName"] == "calendar_create_event"
    )
    properties = descriptor["inputSchema"]["properties"]

    assert properties["conference_data"]["default"] is None
    assert properties["conference_data_version"]["default"] == 0
    assert properties["send_updates"]["default"] == ""


def test_manifest_preserves_legacy_and_advanced_contract_tiers():
    manifest = gm._current_tool_manifest()
    by_name = {item["nativeToolName"]: item for item in manifest["tools"]}

    assert by_name["google_raw_request"]["tier"] == "hidden"
    assert by_name["gmail_signature_preflight"]["tier"] == "hidden"
    assert by_name["gmail_signature_preflight"]["annotations"] == {
        "readOnlyHint": True,
        "destructiveHint": False,
        "openWorldHint": True,
        "idempotentHint": True,
    }
    assert "configured runtime mode" in by_name["find_tools"]["description"]
    assert "Portal grant" not in by_name["find_tools"]["description"]
    for tool_name in gm.BILLABLE_MAPS_TOOLS:
        descriptor = by_name[tool_name]
        assert "billable, confirmed Google Maps read" in descriptor["description"]
        assert "does not mutate or delete Google data" in descriptor["description"]
        assert "overwrite, send, move, remove" not in descriptor["description"]
    assert by_name["drive_purge_trash"]["tier"] == "legacy"
    assert by_name["drive_purge_trash"]["deprecation"]["replacement"] == ("drive_empty_trash")
    assert by_name["google_mcp_list_capabilities"]["tier"] == "legacy"
    assert by_name["list_capabilities"]["tier"] == "agent_ready"


def test_list_capabilities_returns_counts_or_complete_descriptors():
    counts_only = json.loads(asyncio.run(gm.list_capabilities(False)))
    assert counts_only["counts"]["raw"] == 154
    assert counts_only["tools"] == []

    complete = json.loads(asyncio.run(gm.list_capabilities(True)))
    assert len(complete["tools"]) == 154
    assert complete["descriptorHash"] == _canonical_hash(complete["tools"])


def test_search_is_punctuation_normalized_multi_token_and_ranked():
    result = json.loads(
        asyncio.run(
            gm.find_tools(
                query="Drive: search files!",
                category="drive",
                risk="read",
            )
        )
    )
    assert result["ok"] is True
    names = [item["toolName"] for item in result["data"]["matches"]]
    assert names[0] == "drive_search_files"
    assert "google_raw_request" not in names


def test_tool_reference_resolves_canonical_name_and_is_lossless():
    result = json.loads(asyncio.run(gm.get_tool_usage("google.drive_upload_file")))
    assert result["ok"] is True
    descriptor = result["data"]["descriptor"]
    expected = next(
        item
        for item in gm._current_tool_manifest()["tools"]
        if item["nativeToolName"] == "drive_upload_file"
    )
    assert descriptor == expected
    assert descriptor["inputSchema"]["properties"]["upload_mode"]["description"]


def test_mime_type_enum_is_scoped_to_slides_thumbnail_tool():
    by_name = {item["nativeToolName"]: item for item in gm._current_tool_manifest()["tools"]}

    drive_mime = by_name["drive_upload_file"]["inputSchema"]["properties"]["mime_type"]
    slides_mime = by_name["slides_get_page_thumbnail"]["inputSchema"]["properties"]["mime_type"]

    assert drive_mime["type"] == "string"
    assert drive_mime["default"] == "text/plain"
    assert "enum" not in drive_mime
    assert slides_mime["enum"] == ["PNG", "JPEG"]


def test_health_reports_catalog_build_and_contract_counts():
    from starlette.testclient import TestClient

    async def _unused_app(scope, receive, send):
        raise AssertionError("health must not reach the MCP transport")

    client = TestClient(gm.build_hosted_mcp_http_wrapper(_unused_app))
    try:
        response = client.get("/health")
    finally:
        client.close()
    payload = response.json()

    assert response.status_code == 200
    assert payload["ok"] is True
    assert payload["status"] == "healthy"
    assert payload["tool_count"] == 154
    assert payload["raw_tool_count"] == 154
    assert payload["exposed_tool_count"] == 154
    assert payload["agent_ready_tool_count"] == 147
    assert payload["documented_tool_count"] == 154
    assert payload["catalog_version"] == CATALOG_VERSION
    assert len(payload["descriptor_hash"]) == 64
    assert payload["configuration"]["ready"] is True
