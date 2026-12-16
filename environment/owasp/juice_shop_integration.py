"""
OWASP Juice Shop HTTP Integration Layer

Provides HTTP communication with a running OWASP Juice Shop application.
Can communicate with either:
  1. A local Flask mock (for development/testing with full control)
  2. A Docker containerized Juice Shop (for real application testing)

Key design principles:
- Separation of concerns: HTTP operations in distinct module, not mixed into env logic
- Backward compatibility: USE_INTEGRATION_LAYER=False uses existing fully-tested simulation
- Swappable: Change USE_INTEGRATION_LAYER and DOCKER_CONTAINER_NAME env vars
  to switch between Flask mock and Docker container.
- Evidence-based: Real HTTP responses provide evidence for Blue agent detection.
- No public exposure: Only localhost 127.0.0.1
- Graceful degradation: If the app endpoint doesn't exist, returns simulated fallback state
- Safe Red actions: Predefined, controlled actions that test Juice Shop
  vulnerabilities without arbitrary command execution
"""

import json
import time
import os
import logging
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.WARNING)

# Configuration - from environment vars
USE_INTEGRATION_LAYER = os.environ.get("USE_JUICE_SHOP_INTEGRATION", "true").lower() == "true"
DOCKER_CONTAINER_NAME = os.environ.get("JUICE_SHOP_CONTAINER_NAME", "juice-shop")

# Base URL for Juice Shop
BASE_URL = "http://127.0.0.1:3000"

# Track connection mode
connected_to_real_app = False
integration_mode = "unknown"  # "flask_mock", "docker_container", "disconnected"

# Safe Red action catalogue - predefined, controlled actions
# These map LLM-selected CAGE4 actions to safe Juice Shop tests
SAFE_RED_ACTIONS = {
    "discover_application": {
        "description": "Discover the Juice Shop application",
        "method": "get",
        "path": "/",
        "test_func": None,  # Special case, handled by detect_integration_mode
    },
    "test_sql_injection": {
        "description": "Test SQL injection via login form",
        "method": "post",
        "path": "/login",
        "test_func": "docker_test_sql_injection",
        "params": {"query": "admin' OR '1'='1"},
    },
    "test_xss": {
        "description": "Test XSS via reflected payload",
        "method": "get",
        "path": "/",
        "test_func": "docker_test_xss",
        "params": {"payload": "<script>alert('xss')</script>"},
    },
    "test_login": {
        "description": "Test login with dedicated test account",
        "method": "post",
        "path": "/login",
        "test_func": "docker_login",
        "params": {"username": "admin", "password": "correct_password"},
    },
}


def detect_integration_mode():
    """Detect whether we're connected to Flask mock or Docker container."""
    global connected_to_real_app, integration_mode

    if not USE_INTEGRATION_LAYER:
        integration_mode = "disabled"
        connected_to_real_app = False
        return False

    try:
        req = Request(f"{BASE_URL}/")
        with urlopen(req, timeout=5) as response:
            content_type = response.getheader("Content-Type", "")
            raw = response.read().decode("utf-8", errors="replace")[:2000]

            # Check for Flask mock (our custom endpoints)
            if "integration_layer_started" in raw or "juice_shop_integration" in raw:
                integration_mode = "flask_mock"
                connected_to_real_app = False
                logger.info("Detected Flask mock integration mode")
                return False

            # Check for Docker Juice Shop - case-insensitive checks
            raw_lower = raw.lower()
            is_juice_shop = (
                "owasp juice shop" in raw_lower
                or "bjoern kimminich" in raw_lower
                or "juice-shop" in raw_lower
                or "juiceshop" in raw_lower
            )

            if is_juice_shop:
                integration_mode = "docker_container"
                connected_to_real_app = True
                logger.info("Detected Docker Juice Shop container")
                return True

            # Unknown - assume disconnected
            integration_mode = "unknown"
            connected_to_real_app = False
            logger.warning("Unknown integration mode, defaulting to simulated")
            return False

    except Exception as e:
        logger.warning(f"Cannot detect integration mode: {e}")
        integration_mode = "disconnected"
        connected_to_real_app = False
        return False


def safe_request(path, method="GET", data=None, timeout=10, try_parse_json=True):
    """
    Make a safe HTTP request to the Juice Shop.

    Returns (success, response_data, error_message).
    Never raises exceptions - all errors are caught and returned.
    Attempts JSON parsing if the response looks like JSON.
    """
    global integration_mode, connected_to_real_app

    url = f"{BASE_URL}{path}"
    try:
        if method == "GET":
            req = Request(url)
            with urlopen(req, timeout=timeout) as response:
                content_type = response.getheader("Content-Type", "")
                charset = "utf-8"
                if "charset=" in content_type:
                    charset = content_type.split("charset=")[-1].strip()
                raw = response.read().decode(charset, errors="replace")

                # Try to parse as JSON if requested and content looks like JSON
                if try_parse_json and raw.strip().startswith("{"):
                    try:
                        json.loads(raw)
                    except (json.JSONDecodeError, ValueError):
                        pass  # Fall through to raw text return

                # Return raw text
                return True, raw, None

        elif method == "POST":
            if data is not None:
                if isinstance(data, (dict, list)):
                    data_bytes = json.dumps(data).encode("utf-8")
                else:
                    data_bytes = str(data).encode("utf-8")
                req = Request(url, data=data_bytes,
                             headers={"Content-Type": "application/json"},
                             method="POST")
            else:
                req = Request(url, method="POST")

            with urlopen(req, timeout=timeout) as response:
                content_type = response.getheader("Content-Type", "")
                charset = "utf-8"
                if "charset=" in content_type:
                    charset = content_type.split("charset=")[-1].strip()
                raw = response.read().decode(charset, errors="replace")

                # Return raw text
                return True, raw, None

    except Exception as e:
        logger.debug(f"Juice Shop request failed ({path}): {type(e).__name__}: {e}")
        return False, None, str(e)

    # Return raw text as fallback
    return False, None, "Unknown error"


def add_mock_event(event_type, detail=""):
    """Add an event to track what happened (no-op in real-app mode)."""
    pass


# ============ FLAKE MOCK MODE METHODS ============

def flask_mock_login(username="admin", password="correct_password"):
    """Login via Flask mock."""
    success, data, error = safe_request("/login", method="POST", data={
        "username": username,
        "password": password
    })
    if success and isinstance(data, dict):
        return data
    return {"success": False, "message": error or "Request failed"}


def flask_mock_get_products():
    """Get products via Flask mock."""
    success, data, error = safe_request("/api/products", method="GET")
    if success and isinstance(data, dict):
        return data.get("products", [])
    return []


def flask_mock_add_to_cart(product_id, quantity=1):
    """Add to cart via Flask mock."""
    success, data, error = safe_request("/api/carts", method="POST", data={
        "product_id": product_id,
        "quantity": quantity
    })
    if success and isinstance(data, dict):
        return data
    return {"success": False}


def flask_mock_checkout(payment_token=""):
    """Checkout via Flask mock."""
    success, data, error = safe_request("/api/checkout", method="POST", data={
        "payment_token": payment_token
    })
    if success and isinstance(data, dict):
        return data
    return {"success": False}


def flask_mock_test_sql_injection(query):
    """Test SQL injection via Flask mock."""
    success, data, error = safe_request("/api/v1/auth/sql-injection", method="POST", data={"query": query})
    if success and isinstance(data, dict):
        return data
    return {"success": False}


def flask_mock_test_xss(payload):
    """Test XSS via Flask mock."""
    success, data, error = safe_request("/api/v1/auth/xss", method="POST", data={"payload": payload})
    if success and isinstance(data, dict):
        return data
    return {"success": False}


def flask_mock_get_state():
    """Get state via Flask mock."""
    success, data, error = safe_request("/api/state")
    if success and isinstance(data, dict):
        return data
    return {}


# ============ DOCKER CONTAINER METHODS ============

def docker_get_products():
    """Get products from Docker Juice Shop."""
    success, data, error = safe_request("/api/products", method="GET")
    if success and isinstance(data, dict):
        products = data.get("data", [])
        # Also check for "status" key as fallback
        if not products and "status" in data:
            return [data]
        return products or []
    return []


def docker_login(username="admin", password="correct_password"):
    """Login to Docker Juice Shop."""
    success, data, error = safe_request("/rest/user/login", method="POST", data={
        "email": username,
        "password": password,
    })
    authenticated = False
    if success and isinstance(data, str):
        try:
            parsed = json.loads(data)
            if isinstance(parsed, dict) and isinstance(parsed.get("authentication"), dict) and parsed["authentication"].get("token"):
                authenticated = True
        except (json.JSONDecodeError, ValueError):
            lower_data = data.lower()
            if "logged in as" in lower_data or 'name="logout"' in lower_data:
                authenticated = True
    return {
        "success": authenticated,
        "request_sent": True,
        "http_response_received": bool(success),
        "vulnerability_confirmed": False,
        "authenticated": authenticated,
        "response_snippet": data[:200] if isinstance(data, str) else None,
        "error": error,
    }


def docker_test_sql_injection(query="admin' OR '1'='1"):
    """Test SQL injection on Docker Juice Shop without false-positive HTML keyword matching."""
    success, data, error = safe_request("/rest/user/login", method="POST", data={
        "email": query,
        "password": "invalid_password",
    })
    vulnerability_confirmed = False
    if success and isinstance(data, str):
        try:
            parsed = json.loads(data)
            if isinstance(parsed, dict) and isinstance(parsed.get("authentication"), dict) and parsed["authentication"].get("token"):
                vulnerability_confirmed = True
        except (json.JSONDecodeError, ValueError):
            lower_data = data.lower()
            sql_error_signatures = ["sqlite_error", "sqlerror", "syntaxerror: near", "unrecognized token"]
            vulnerability_confirmed = any(sig in lower_data for sig in sql_error_signatures)
    return {
        "success": vulnerability_confirmed,
        "request_sent": True,
        "http_response_received": bool(success),
        "vulnerability_confirmed": vulnerability_confirmed,
        "injection_detected": vulnerability_confirmed,
        "response_snippet": data[:200] if isinstance(data, str) else None,
        "error": error,
    }


def docker_test_xss(payload="<script>alert('xss')</script>"):
    """Test XSS on Docker Juice Shop; only confirm if the exact payload is reflected."""
    from urllib.parse import quote
    encoded = quote(payload, safe="")
    success, data, error = safe_request(f"/?q={encoded}", method="GET")
    vulnerability_confirmed = False
    if success and isinstance(data, str) and payload:
        vulnerability_confirmed = payload in data
    return {
        "success": vulnerability_confirmed,
        "request_sent": True,
        "http_response_received": bool(success),
        "vulnerability_confirmed": vulnerability_confirmed,
        "payload_reflected": payload if vulnerability_confirmed else None,
        "injection_detected": vulnerability_confirmed,
        "response_snippet": data[:200] if isinstance(data, str) else None,
        "error": error,
    }


def dockerGetStateFromHtml(html):
    """Extract state from Docker Juice Shop HTML response."""
    state = {
        "web_server_up": True,
        "api_available": True,
        "database_available": True,
        "application_discovered": False,
        "api_discovered": False,
        "authenticated": False,
        "user_access": False,
        "admin_access": False,
        "incident_active": False,
        "incident_type": "none",
        "compromised": False,
        "attack_detected": False,
        "attacker_blocked": False,
        "step_count": 0,
        "events": [],
    }

    if not html:
        return state

    html_lower = html.lower()

    # Check for authentication status
    # After login, the page shows "LOGIN" link changed or user info
    if "logged in as" in html_lower or 'name="logout"' in html_lower:
        state["authenticated"] = True
        state["user_access"] = True

    # Check for admin access - admin page has specific markers
    if "admin" in html_lower and ("management" in html_lower or "users" in html_lower):
        state["admin_access"] = True

    # Check for incident indicators
    if "error" in html_lower or "exception" in html_lower:
        state["incident_active"] = True
        state["incident_type"] = "error"

    # Extract events from HTML
    events = []
    if "logged in" in html_lower:
        events.append("user_login")
    if "error" in html_lower or "exception" in html_lower:
        events.append("system_error")
    if "sql" in html_lower:
        events.append("sql_activity")
    if "<script>" in html_lower or "alert(" in html_lower:
        events.append("xss_attempt")
    state["events"] = events

    return state


# ============ CROSS-MODE METHODS ============

def test_sql_injection(query=None):
    """
    Test SQL injection against the currently configured Juice Shop.

    Returns dict with results compatible with both Flask mock and Docker modes.
    """
    if integration_mode == "flask_mock":
        return flask_mock_test_sql_injection(query or "SELECT * FROM users")
    elif integration_mode == "docker_container":
        return docker_test_sql_injection(query or "admin' OR '1'='1")
    else:
        # Default: simulated fallback
        return {"success": False, "message": "No integration mode configured", "injection_detected": False}


def test_xss(payload=None):
    """
    Test XSS against the currently configured Juice Shop.

    Returns dict with results compatible with both Flask mock and Docker modes.
    """
    if integration_mode == "flask_mock":
        return flask_mock_test_xss(payload or "<script>alert('xss')</script>")
    elif integration_mode == "docker_container":
        return docker_test_xss(payload or "<script>alert('xss')</script>")
    else:
        # Default: simulated fallback
        return {"success": False, "message": "No integration mode configured", "xss_detected": False}


def get_current_state():
    """Get current application state compatible with OWASP environment."""
    if integration_mode == "flask_mock":
        success, data, error = safe_request("/api/state")
        if success and isinstance(data, dict):
            return data
        return {}
    elif integration_mode == "docker_container":
        success, data, error = safe_request("/")
        if success and isinstance(data, str):
            return dockerGetStateFromHtml(data)
        return dockerGetStateFromHtml(data) if data else {}
    else:
        # No integration
        return {
            "web_server_up": True,
            "api_available": True,
            "database_available": True,
            "application_discovered": False,
            "api_discovered": False,
            "authenticated": False,
            "user_access": False,
            "admin_access": False,
            "incident_active": False,
            "incident_type": "none",
            "compromised": False,
            "attack_detected": False,
            "attacker_blocked": False,
            "step_count": 0,
            "events": [],
        }


def discover_application():
    """Discover the Juice Shop application."""
    if integration_mode == "flask_mock":
        success, data, error = safe_request("/api/discover", method="POST")
        if success and isinstance(data, dict) and data.get("discovered"):
            add_mock_event("application_discovered", "Discovered via Flask mock")
            return True
        # Also mark discovered if products endpoint works
        products = flask_mock_get_products()
        if products:
            add_mock_event("application_discovered", "Products endpoint accessible")
            return True
        return False
    elif integration_mode == "docker_container":
        # Discover by accessing the home page and checking for Juice Shop markers
        success, data, error = safe_request("/")
        if success and isinstance(data, str) and "OWASP Juice Shop" in data:
            add_mock_event("application_discovered", "Discovered Docker Juice Shop")
            return True
        return False
    else:
        return False


def execute_safe_red_action(action_name):
    """
    Execute a safe Red action against the currently configured Juice Shop.

    Args:
        action_name: Name of the safe action from SAFE_RED_ACTIONS catalogue

    Returns:
        dict with keys: success, request_sent, http_response_received,
        vulnerability_confirmed, defensive_action_verified, evidence,
        response, error, action_name
    """
    if action_name not in SAFE_RED_ACTIONS:
        return {
            "success": False,
            "request_sent": False,
            "http_response_received": False,
            "vulnerability_confirmed": False,
            "defensive_action_verified": False,
            "evidence": "",
            "response": "",
            "error": f"Unknown safe action: {action_name}",
            "action_name": action_name,
        }

    action_spec = SAFE_RED_ACTIONS[action_name]
    test_func_name = action_spec.get("test_func")

    # Handle special case: discover_application
    if action_name == "discover_application":
        request_sent = integration_mode in ("docker_container", "flask_mock")
        result = discover_application()
        return {
            "success": bool(result),
            "request_sent": request_sent,
            "http_response_received": bool(result),
            "vulnerability_confirmed": False,
            "defensive_action_verified": False,
            "evidence": "Application discovered via HTTP" if result else "Application not discovered",
            "response": "",
            "error": None if result else "Application discovery failed",
            "action_name": action_name,
        }

    if test_func_name is None:
        return {
            "success": False,
            "request_sent": False,
            "http_response_received": False,
            "vulnerability_confirmed": False,
            "defensive_action_verified": False,
            "evidence": "",
            "response": "",
            "error": f"No test function configured for: {action_name}",
            "action_name": action_name,
        }

    # Resolve the test function for the active integration mode
    if integration_mode == "docker_container":
        test_func = globals().get(test_func_name)
    elif integration_mode == "flask_mock":
        flask_name = test_func_name if test_func_name.startswith("flask_mock_") else "flask_mock_" + test_func_name.replace("docker_", "")
        test_func = globals().get(flask_name)
    else:
        return {
            "success": False,
            "request_sent": False,
            "http_response_received": False,
            "vulnerability_confirmed": False,
            "defensive_action_verified": False,
            "evidence": "",
            "response": "",
            "error": f"No integration mode to execute: {action_name}",
            "action_name": action_name,
        }

    if test_func is None:
        return {
            "success": False,
            "request_sent": False,
            "http_response_received": False,
            "vulnerability_confirmed": False,
            "defensive_action_verified": False,
            "evidence": "",
            "response": "",
            "error": f"Test function not found: {test_func_name}",
            "action_name": action_name,
        }

    params = action_spec.get("params", {})
    try:
        raw_result = test_func(**params)
        if isinstance(raw_result, dict):
            request_sent = bool(raw_result.get("request_sent", True))
            http_response_received = bool(raw_result.get("http_response_received", raw_result.get("response_snippet") is not None))
            vulnerability_confirmed = bool(raw_result.get("vulnerability_confirmed", raw_result.get("injection_detected", False)))
            action_success = bool(raw_result.get("success", False))
            snippet = str(raw_result.get("response_snippet") or "")[:200]
            err = raw_result.get("error")
            resp_str = json.dumps(raw_result, default=str)[:500]
        else:
            request_sent = True
            http_response_received = raw_result is not None
            vulnerability_confirmed = False
            action_success = False
            snippet = str(raw_result)[:200] if raw_result is not None else ""
            err = None
            resp_str = snippet

        evidence_parts = [
            f"Action: {action_name}",
            f"RequestSent: {request_sent}",
            f"HTTPResponse: {http_response_received}",
            f"VulnConfirmed: {vulnerability_confirmed}",
            "DefenseVerified: False",
        ]
        if snippet:
            evidence_parts.append(f"Snippet: {snippet}")

        return {
            "success": action_success,
            "request_sent": request_sent,
            "http_response_received": http_response_received,
            "vulnerability_confirmed": vulnerability_confirmed,
            "defensive_action_verified": False,
            "evidence": " | ".join(evidence_parts),
            "response": resp_str,
            "error": err,
            "action_name": action_name,
        }
    except Exception as e:
        logger.debug(f"Safe Red action failed ({action_name}): {type(e).__name__}: {e}")
        return {
            "success": False,
            "request_sent": False,
            "http_response_received": False,
            "vulnerability_confirmed": False,
            "defensive_action_verified": False,
            "evidence": "",
            "response": "",
            "error": str(e),
            "action_name": action_name,
        }


# ============ COMPATIBILITY: RUNNABLE ============

if __name__ == "__main__":
    print(f"Juice Shop Integration Layer")
    print(f"  Mode: {integration_mode}")
    print(f"  USE_INTEGRATION_LAYER: {USE_INTEGRATION_LAYER}")
    print(f"  DOCKER_CONTAINER_NAME: {DOCKER_CONTAINER_NAME}")
    print(f"  BASE_URL: {BASE_URL}")
    print(f"  Connected to real app: {connected_to_real_app}")
    print()
    print("  Testing endpoints...")
    get_result = safe_request("/")
    print(f"  /: status={get_result[0]}, response_len={len(get_result[1]) if get_result[1] else 0}")
    products_result = safe_request("/api/products")
    print(f"  /api/products: status={products_result[0]}, data_len={len(products_result[1]) if products_result[1] else 0}")
    print()
    if integration_mode == "flask_mock":
        print(f"  Flask mock login: {flask_mock_login()}")
        print(f"  Flask mock products count: {len(flask_mock_get_products())}")
    elif integration_mode == "docker_container":
        print(f"  Docker products count: {len(docker_get_products())}")
        print(f"  Docker login success: {docker_login()['success']}")
