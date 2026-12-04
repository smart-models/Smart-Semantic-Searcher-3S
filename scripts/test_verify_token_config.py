"""Tests for the cross-service token preflight."""

import pytest

from scripts.stack_test_support import (
    bash_executable,
    powershell_executable,
    run_bash_launcher,
    run_powershell_launcher,
    write_docker_stub,
)
from scripts.verify_token_config import check_token_config

BASE = {
    "MIDDLEWARE_API_TOKENS": "mw1:alice",
    "SMART_EMBEDDER_API_TOKENS": "emb1:ops",
    "MCP_API_TOKENS": "mcp1:agent",
    "MIDDLEWARE_CLIENT_TOKEN": "mw-service",
    "SMART_EMBEDDER_CLIENT_TOKEN": "emb-service",
    "MCP_SERVER_ENABLED": "true",
    "EMBEDDER_ONLY": "false",
    "MCP_BIND_HOST": "127.0.0.1",
}


def _values(**overrides):
    """Build a resolved-environment mapping from the valid baseline."""
    values = dict(BASE)
    values.update(overrides)
    return values


def test_a_valid_configuration_produces_no_errors():
    assert check_token_config(_values()) == []


def test_the_same_token_in_two_inbound_lists_is_an_overlap():
    errors = check_token_config(_values(MCP_API_TOKENS="mw1:agent"))
    assert any("overlap" in error for error in errors)


def test_a_client_token_colliding_with_another_services_list_is_an_overlap():
    errors = check_token_config(_values(MCP_API_TOKENS="emb-service:agent"))
    assert any("overlap" in error for error in errors)


def test_a_qdrant_key_shared_with_a_service_token_is_an_overlap():
    errors = check_token_config(_values(QDRANT_API_KEY="mw-service"))
    assert any("overlap" in error and "qdrant" in error for error in errors)


def test_a_distinct_qdrant_key_is_accepted_and_never_required():
    assert check_token_config(_values(QDRANT_API_KEY="qdrant-only")) == []
    assert check_token_config(_values(QDRANT_API_KEY="")) == []


def test_missing_middleware_client_token_is_an_error_when_mcp_is_enabled():
    errors = check_token_config(_values(MIDDLEWARE_CLIENT_TOKEN=""))
    assert any("MIDDLEWARE_CLIENT_TOKEN" in error for error in errors)


def test_missing_middleware_client_token_is_ignored_when_mcp_is_disabled():
    assert (
        check_token_config(
            _values(MIDDLEWARE_CLIENT_TOKEN="", MCP_SERVER_ENABLED="false")
        )
        == []
    )


def test_missing_embedder_client_token_is_ignored_in_embedder_only_mode():
    assert (
        check_token_config(
            _values(
                SMART_EMBEDDER_CLIENT_TOKEN="",
                EMBEDDER_ONLY="true",
                MIDDLEWARE_CLIENT_TOKEN="",
                MCP_SERVER_ENABLED="false",
            )
        )
        == []
    )


def test_unauthenticated_mcp_on_a_public_bind_host_is_an_error():
    errors = check_token_config(
        _values(
            MCP_API_TOKENS="",
            MCP_ALLOW_UNAUTHENTICATED_LOCAL="true",
            MCP_BIND_HOST="192.168.1.10",
        )
    )
    assert any("MCP_BIND_HOST" in error for error in errors)


def test_unauthenticated_mcp_on_loopback_is_accepted():
    assert (
        check_token_config(
            _values(MCP_API_TOKENS="", MCP_ALLOW_UNAUTHENTICATED_LOCAL="true")
        )
        == []
    )


def test_unauthenticated_middleware_on_a_private_bind_host_is_an_error():
    errors = check_token_config(
        _values(
            MIDDLEWARE_API_TOKENS="",
            MIDDLEWARE_CLIENT_TOKEN="",
            MCP_SERVER_ENABLED="false",
            MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL="true",
            MIDDLEWARE_BIND_HOST="10.10.141.10",
        )
    )
    assert any("MIDDLEWARE_BIND_HOST" in error for error in errors)


def test_authenticated_middleware_on_a_private_bind_host_is_accepted():
    assert check_token_config(_values(MIDDLEWARE_BIND_HOST="10.10.141.10")) == []


def test_a_token_makes_the_opt_out_irrelevant_on_a_private_bind_host():
    """The services judge the effective ACL, not the switch; so does the preflight."""
    assert (
        check_token_config(
            _values(
                MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL="true",
                MIDDLEWARE_BIND_HOST="10.10.141.10",
                MCP_ALLOW_UNAUTHENTICATED_LOCAL="true",
                MCP_BIND_HOST="10.10.141.10",
            )
        )
        == []
    )


def test_a_private_bind_host_of_a_service_that_does_not_run_is_ignored():
    assert (
        check_token_config(
            _values(
                EMBEDDER_ONLY="true",
                MCP_SERVER_ENABLED="false",
                MIDDLEWARE_API_TOKENS="",
                MIDDLEWARE_CLIENT_TOKEN="",
                MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL="true",
                MIDDLEWARE_BIND_HOST="10.10.141.10",
            )
        )
        == []
    )


def test_every_loopback_address_and_only_those_count_as_loopback():
    unauthenticated = {
        "MIDDLEWARE_API_TOKENS": "",
        "MIDDLEWARE_CLIENT_TOKEN": "",
        "MCP_SERVER_ENABLED": "false",
        "MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL": "true",
    }
    assert (
        check_token_config(_values(**unauthenticated, MIDDLEWARE_BIND_HOST="127.0.0.2"))
        == []
    )
    errors = check_token_config(
        _values(**unauthenticated, MIDDLEWARE_BIND_HOST="127.0.0.1.example.com")
    )
    assert any("MIDDLEWARE_BIND_HOST" in error for error in errors)


def test_empty_middleware_tokens_without_opt_out_is_an_error():
    errors = check_token_config(
        _values(MIDDLEWARE_API_TOKENS="", MIDDLEWARE_CLIENT_TOKEN="")
    )
    assert any(
        "MIDDLEWARE_API_TOKENS" in error
        and "MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL" in error
        for error in errors
    )


def test_empty_middleware_tokens_with_opt_out_is_accepted():
    assert (
        check_token_config(
            _values(
                MIDDLEWARE_API_TOKENS="",
                MIDDLEWARE_CLIENT_TOKEN="",
                MIDDLEWARE_ALLOW_UNAUTHENTICATED_LOCAL="true",
            )
        )
        == []
    )


def test_empty_middleware_tokens_is_ignored_in_embedder_only_mode():
    assert (
        check_token_config(
            _values(
                MIDDLEWARE_API_TOKENS="",
                MIDDLEWARE_CLIENT_TOKEN="",
                SMART_EMBEDDER_CLIENT_TOKEN="",
                EMBEDDER_ONLY="true",
                MCP_SERVER_ENABLED="false",
            )
        )
        == []
    )


def test_a_middleware_client_token_alone_satisfies_the_boot_check():
    # The middleware auto-accepts MIDDLEWARE_CLIENT_TOKEN under a reserved
    # label, so an empty MIDDLEWARE_API_TOKENS with a client token present is
    # a valid caller-only lockdown that boots without the opt-out flag.
    assert (
        check_token_config(
            _values(MIDDLEWARE_API_TOKENS="", MIDDLEWARE_CLIENT_TOKEN="mw-service")
        )
        == []
    )


def test_an_embedder_client_token_alone_satisfies_the_boot_check():
    # The embedder auto-accepts SMART_EMBEDDER_CLIENT_TOKEN, so an empty
    # SMART_EMBEDDER_API_TOKENS with a client token present boots fine.
    assert (
        check_token_config(
            _values(
                SMART_EMBEDDER_API_TOKENS="",
                SMART_EMBEDDER_CLIENT_TOKEN="emb-service",
            )
        )
        == []
    )


def test_empty_embedder_tokens_without_opt_out_is_an_error():
    errors = check_token_config(
        _values(SMART_EMBEDDER_API_TOKENS="", SMART_EMBEDDER_CLIENT_TOKEN="")
    )
    assert any(
        "SMART_EMBEDDER_API_TOKENS" in error
        and "SMART_EMBEDDER_ALLOW_UNAUTHENTICATED_LOCAL" in error
        for error in errors
    )


def test_empty_embedder_tokens_applies_even_in_embedder_only_mode():
    errors = check_token_config(
        _values(
            SMART_EMBEDDER_API_TOKENS="",
            MIDDLEWARE_CLIENT_TOKEN="",
            SMART_EMBEDDER_CLIENT_TOKEN="",
            EMBEDDER_ONLY="true",
            MCP_SERVER_ENABLED="false",
        )
    )
    assert any("SMART_EMBEDDER_API_TOKENS" in error for error in errors)


def test_empty_mcp_tokens_without_opt_out_is_an_error():
    errors = check_token_config(_values(MCP_API_TOKENS=""))
    assert any(
        "MCP_API_TOKENS" in error and "MCP_ALLOW_UNAUTHENTICATED_LOCAL" in error
        for error in errors
    )


def test_empty_mcp_tokens_is_ignored_when_mcp_is_disabled():
    errors = check_token_config(_values(MCP_API_TOKENS="", MCP_SERVER_ENABLED="false"))
    assert all("MCP_API_TOKENS" not in error for error in errors)


def test_empty_mcp_tokens_is_ignored_under_oauth_mode():
    assert check_token_config(_values(MCP_API_TOKENS="", MCP_AUTH_MODE="oauth")) == []


def test_uppercase_oauth_mode_does_not_skip_the_empty_list_check():
    # MCP_AUTH_MODE is a case-sensitive Literal["static", "oauth"] in the
    # service; "OAUTH" is not the valid oauth mode, so the empty-list rule still
    # applies and the preflight must flag it rather than silently passing.
    errors = check_token_config(_values(MCP_API_TOKENS="", MCP_AUTH_MODE="OAUTH"))
    assert any("MCP_API_TOKENS" in error for error in errors)


def test_a_removed_variable_name_is_an_error():
    errors = check_token_config(_values(MIDDLEWARE_API_TOKEN="stale"))
    assert any("MIDDLEWARE_API_TOKEN" in error for error in errors)


def test_a_malformed_entry_is_reported_without_echoing_the_token():
    errors = check_token_config(_values(MCP_API_TOKENS="s3cret"))
    assert errors
    assert all("s3cret" not in error for error in errors)


def test_an_overlap_message_never_reports_the_shared_value():
    errors = check_token_config(_values(MCP_API_TOKENS="mw1:agent"))
    assert all("mw1" not in error for error in errors)


def test_cli_rejects_a_line_without_a_separator(monkeypatch, capsys):
    import io

    from scripts.verify_token_config import main

    monkeypatch.setattr("sys.stdin", io.StringIO("MIDDLEWARE_API_TOKENS\n"))
    assert main() == 2
    assert "NAME=VALUE" in capsys.readouterr().err


# --- the mini model profile ------------------------------------------------
#
# Under SMART_EMBEDDER_PROFILE=mini no Smart Embedder runs: the middleware
# embeds in-process. Its ACL therefore joins no check, and tokens left in .env
# for it earn a warning that never quotes them.

MINI_WARNING = "SMART_EMBEDDER_* tokens are ignored under the mini profile"


def test_mini_profile_excludes_the_smart_embedder_acl():
    # An overlap with the middleware, a missing client token and an empty list
    # without the opt-out would each be an error with a running embedder.
    for overrides in (
        {"SMART_EMBEDDER_API_TOKENS": "mw1:ops"},
        {"SMART_EMBEDDER_CLIENT_TOKEN": "mw-service"},
        {"SMART_EMBEDDER_CLIENT_TOKEN": ""},
        {"SMART_EMBEDDER_API_TOKENS": "", "SMART_EMBEDDER_CLIENT_TOKEN": ""},
        {"SMART_EMBEDDER_API_TOKENS": "not-a-pair"},
    ):
        values = _values(SMART_EMBEDDER_PROFILE="mini", **overrides)
        assert check_token_config(values) == [], overrides
        assert check_token_config(_values(**overrides)) != [], overrides


def test_mini_profile_keeps_checking_the_services_that_run():
    errors = check_token_config(
        _values(SMART_EMBEDDER_PROFILE="mini", MCP_API_TOKENS="mw1:agent")
    )
    assert any("overlap" in error for error in errors)
    errors = check_token_config(
        _values(
            SMART_EMBEDDER_PROFILE="mini",
            MIDDLEWARE_API_TOKENS="",
            MIDDLEWARE_CLIENT_TOKEN="",
        )
    )
    assert any("MIDDLEWARE_API_TOKENS" in error for error in errors)


def test_mini_profile_warns_on_unused_embedder_tokens():
    from scripts.verify_token_config import token_config_warnings

    assert token_config_warnings(_values(SMART_EMBEDDER_PROFILE="mini")) == [
        MINI_WARNING
    ]
    assert token_config_warnings(
        _values(SMART_EMBEDDER_PROFILE=" MINI ", SMART_EMBEDDER_API_TOKENS="")
    ) == [MINI_WARNING]
    assert (
        token_config_warnings(
            _values(
                SMART_EMBEDDER_PROFILE="mini",
                SMART_EMBEDDER_API_TOKENS="",
                SMART_EMBEDDER_CLIENT_TOKEN=" ",
            )
        )
        == []
    )
    assert token_config_warnings(_values()) == []
    assert token_config_warnings(_values(SMART_EMBEDDER_PROFILE="advanced")) == []


def test_mini_warning_reaches_stderr_without_the_token_values(monkeypatch, capsys):
    import io

    from scripts.verify_token_config import main

    payload = "\n".join(
        f"{name}={value}"
        for name, value in _values(SMART_EMBEDDER_PROFILE="mini").items()
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(payload + "\n"))
    assert main() == 0
    captured = capsys.readouterr()
    assert f"[WARN] {MINI_WARNING}" in captured.err
    for secret in ("emb1", "emb-service"):
        assert secret not in captured.err + captured.out


@pytest.mark.parametrize("shell", ["bash", "powershell"])
def test_launchers_forward_the_resolved_profile_to_the_preflight(tmp_path, shell):
    """`verify` hands the planner's model profile to the token preflight.

    An env file with mini and no Smart Embedder tokens at all must not trip the
    embedder's boot check, and the leftover client token must earn the
    warning: both only happen when SMART_EMBEDDER_PROFILE reaches the script.
    """
    executable, runner = {
        "bash": (bash_executable, run_bash_launcher),
        "powershell": (powershell_executable, run_powershell_launcher),
    }[shell]
    if executable() is None:
        pytest.skip(f"{shell} is not available on this runner")
    environment_file = tmp_path / "mini.env"
    environment_file.write_text(
        "STACK_PROFILE=cpu\n"
        "SMART_EMBEDDER_PROFILE=mini\n"
        "MIDDLEWARE_API_TOKENS=mw1:alice\n"
        "MIDDLEWARE_CLIENT_TOKEN=mw-service\n"
        "MCP_API_TOKENS=mcp1:agent\n"
        "SMART_EMBEDDER_CLIENT_TOKEN=left-over-secret\n",
        encoding="utf-8",
    )
    stub_dir = write_docker_stub(tmp_path / "stub-bin")
    result = runner(
        ["verify"],
        stub_dir=stub_dir,
        log_path=tmp_path / "docker.log",
        env={"STACK_STUB_ENVIRONMENT_FILE": str(environment_file)},
    )
    assert f"[WARN] {MINI_WARNING}" in result.stderr
    assert "SMART_EMBEDDER_API_TOKENS is empty" not in result.stderr
    assert "left-over-secret" not in result.stderr + result.stdout
